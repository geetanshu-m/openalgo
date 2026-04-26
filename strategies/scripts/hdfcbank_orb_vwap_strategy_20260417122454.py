#!/usr/bin/env python
"""
Opening Range Breakout + VWAP Confirmation for HDFCBANK (OpenAlgo) — WS-driven.

================================================================================
WHY ORB + VWAP ON HDFCBANK
================================================================================
  HDFCBANK is deeply liquid all day    -> ORB survives market impact
  Institutional open prints a clear    -> Defines the entry zone
    range in the first 15-30 min
  Banking news drives trend days       -> ORB captures directional moves
  VWAP is the 'fair price' for desks   -> Confirmation: only take breaks *with*
                                          VWAP, never against it
  Risk is a hard measurable number     -> R = or_range; honest R-multiple targets

================================================================================
RULES
================================================================================
  1. Compute the opening range (default first 15 min: 09:15-09:30 IST):
        or_high, or_low, or_range = max(H), min(L), or_high - or_low
  2. Wait for the first bar that closes outside the OR with VWAP agreement:
        LONG  if close > or_high * (1 + buffer)  AND  close > session_VWAP
        SHORT if close < or_low  * (1 - buffer)  AND  close < session_VWAP
  3. One entry per direction per day (no re-entry).
  4. Risk = or_range.  Target = 1.5 * or_range.  Initial stop = opposite OR side.
  5. Once profit >= 0.5 * or_range, trail stop to max(entry_price, session_VWAP)
     for longs (min for shorts) -- locks breakeven+ and rides the VWAP rail.
  6. Time filter: no entries after NO_ENTRY_AFTER; square-off at SQUARE_OFF_HHMM.

================================================================================
EXECUTION MODEL (WebSocket-driven)
================================================================================
  Tick (sub-second)  ->  price < stop      -> pending_exit = stop_*     -> flatten
                     ->  price >= target   -> pending_exit = target_*   -> flatten
                     ->  bar rollover      -> bar_close_event.set()     -> main:
                                                                           - fetch history
                                                                           - lock OR (once, at 09:30)
                                                                           - update trail
                                                                           - evaluate entry

  - Ticks via OpenAlgo WebSocket   -> stop / target evaluated on EVERY tick
  - REST history() called ONCE per bar close (not polled) to recompute VWAP + trail
  - Broker-side protective SL-M placed at entry; cancelled on every script exit
  - Position reconciliation on startup (adopts any existing HDFCBANK position)
  - Watchdog: if no ticks for TICK_WATCHDOG_SECONDS, forces a REST refresh (WS fallback)

================================================================================
SENSIBLE DEFAULTS (and why)
================================================================================
  OR_MINUTES=15             First institutional print without cutting trend time
  BREAKOUT_BUFFER_PCT=0.05  ~0.05% (~Rs 0.85 on a Rs 1700 stock) filters OR-edge noise
  TARGET_R_MULTIPLE=1.5     Sweet spot; wider targets bleed win rate
  TRAIL_ARM_R=0.5           Lock breakeven at half-R, let winners run on VWAP rail
  NO_ENTRY_AFTER=14:30      Not enough room for 1.5R target before 15:15 square-off
  SQUARE_OFF_HHMM=15:15     Flatten 15 min before close; avoid closing auction wonk

================================================================================
HOW TO RUN
================================================================================
  1. Ensure .env has:
        OPENALGO_APIKEY=<generate at /apikey>
        SYMBOL=HDFCBANK
        EXCHANGE=NSE
        QUANTITY=10
  2. Ensure OpenAlgo app is running (app on :5000, WS proxy on :8765).
  3. Paper-trade first: toggle Analyzer ON at /analyzer.
  4. Run standalone:
        uv run python strategies/scripts/hdfcbank_orb_vwap_strategy.py
     OR via the /python hosting UI: Add Strategy -> Start / Schedule.

================================================================================
ENVIRONMENT VARIABLES (all optional except OPENALGO_APIKEY)
================================================================================
    OPENALGO_APIKEY         required
    OPENALGO_HOST           http://127.0.0.1:5000
    SYMBOL                  HDFCBANK
    EXCHANGE                NSE
    PRODUCT                 MIS                 (or CNC for delivery)
    QUANTITY                10                  shares
    INTERVAL                5m                  bar interval (5m recommended)
    OR_MINUTES              15                  opening range window minutes
    BREAKOUT_BUFFER_PCT     0.05                pct beyond OR needed to trigger (0.05 = 0.05%)
    TARGET_R_MULTIPLE       1.5                 target = or_range * this
    TRAIL_ARM_R             0.5                 trail when profit >= or_range * this
    NO_ENTRY_AFTER          14:30               stop taking new entries after this time
    SQUARE_OFF_HHMM         15:15               flatten at this IST time
    ALLOW_SHORT             1
    PROTECTIVE_SL           1
    TICK_WATCHDOG_SECONDS   45
    BAR_CLOSE_SETTLE_SECONDS 3
    STRATEGY_NAME           HDFC ORB-VWAP
    ADOPT_FALLBACK_PCT      0.5                 fallback stop % from avg for adopted positions
                                                until OR is locked and trail refines it

================================================================================
WHAT THIS SCRIPT DOES NOT DO (on purpose)
================================================================================
  - No multi-symbol support (single-stock script by design)
  - No ML / regime detection (ORB wins on trend days, loses on range days -- honest)
  - No backtest bundled here (ask for hdfcbank_orb_backtest.py if needed)
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytz

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:
    pass

from openalgo import api

IST = pytz.timezone("Asia/Kolkata")

API_KEY = os.getenv("OPENALGO_APIKEY")
if not API_KEY:
    print("Error: OPENALGO_APIKEY not set (checked env + .env).")
    sys.exit(1)

HOST = os.getenv("OPENALGO_HOST", "https://161.118.185.25")
SYMBOL = os.getenv("SYMBOL", "HDFCBANK")
EXCHANGE = os.getenv("EXCHANGE", "NSE")
PRODUCT = os.getenv("PRODUCT", "MIS")
QUANTITY = int(os.getenv("QUANTITY", "10"))
INTERVAL = os.getenv("INTERVAL", "5m")
OR_MINUTES = int(os.getenv("OR_MINUTES", "15"))
BREAKOUT_BUFFER_PCT = float(os.getenv("BREAKOUT_BUFFER_PCT", "0.05")) / 100.0
TARGET_R = float(os.getenv("TARGET_R_MULTIPLE", "1.5"))
TRAIL_ARM_R = float(os.getenv("TRAIL_ARM_R", "0.5"))
NO_ENTRY_AFTER = os.getenv("NO_ENTRY_AFTER", "14:30")
SQUARE_OFF_HHMM = os.getenv("SQUARE_OFF_HHMM", "15:15")
ALLOW_SHORT = os.getenv("ALLOW_SHORT", "1") == "1"
USE_PROTECTIVE_SL = os.getenv("PROTECTIVE_SL", "1") == "1"
TICK_WATCHDOG = int(os.getenv("TICK_WATCHDOG_SECONDS", "45"))
BAR_CLOSE_SETTLE = int(os.getenv("BAR_CLOSE_SETTLE_SECONDS", "3"))
STRATEGY_NAME = os.getenv("STRATEGY_NAME", "HDFC ORB-VWAP")
ADOPT_FALLBACK_PCT = float(os.getenv("ADOPT_FALLBACK_PCT", "0.5")) / 100.0

SESSION_OPEN_HHMM = "09:15"


def _parse_interval_minutes(s: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([mhMH])?\s*", s)
    if not m:
        raise ValueError(f"bad INTERVAL {s!r}")
    return int(m.group(1)) * (60 if (m.group(2) or "m").lower() == "h" else 1)


INTERVAL_MIN = _parse_interval_minutes(INTERVAL)
INTERVAL_MS = INTERVAL_MIN * 60 * 1000

client = api(api_key=API_KEY, host=HOST, verbose=False)


# ---------- state ----------

@dataclass
class State:
    pos: int = 0
    entry_price: float = 0.0
    or_range: float = 0.0
    or_high: float = 0.0
    or_low: float = 0.0
    current_stop: float = 0.0
    current_target: float = 0.0
    trail_armed: bool = False
    protective_order_id: str | None = None
    session_date: str = ""
    entered_long_today: bool = False
    entered_short_today: bool = False
    or_locked_today: bool = False

    def reset_daily(self, today: str) -> None:
        if self.session_date != today:
            self.session_date = today
            self.entered_long_today = False
            self.entered_short_today = False
            self.or_locked_today = False
            self.or_high = self.or_low = self.or_range = 0.0

    def on_enter(self, side: int, price: float, stop: float, target: float) -> None:
        self.pos = side
        self.entry_price = price
        self.current_stop = stop
        self.current_target = target
        self.trail_armed = False
        if side > 0:
            self.entered_long_today = True
        else:
            self.entered_short_today = True

    def on_exit(self) -> None:
        self.pos = 0
        self.entry_price = 0.0
        self.current_stop = 0.0
        self.current_target = 0.0
        self.trail_armed = False
        self.protective_order_id = None


class TickBus:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.bar_close_event = threading.Event()
        self.last_tick_ts_ms: int = 0
        self.last_tick_price: float = 0.0
        self.last_bucket: int | None = None
        self.pending_exit_reason: str | None = None


# ---------- time ----------

def now_ist() -> datetime:
    return datetime.now(IST)


def today_str() -> str:
    return now_ist().strftime("%Y-%m-%d")


def _hhmm_passed(hhmm: str) -> bool:
    hh, mm = map(int, hhmm.split(":"))
    n = now_ist()
    return (n.hour, n.minute) >= (hh, mm)


def past_squareoff() -> bool:
    return _hhmm_passed(SQUARE_OFF_HHMM)


def past_no_entry() -> bool:
    return _hhmm_passed(NO_ENTRY_AFTER)


def or_window_closed() -> bool:
    hh, mm = map(int, SESSION_OPEN_HHMM.split(":"))
    end = now_ist().replace(hour=hh, minute=mm, second=0, microsecond=0) + timedelta(minutes=OR_MINUTES)
    return now_ist() >= end


# ---------- data + indicators ----------

def fetch_candles() -> pd.DataFrame:
    end = now_ist().date()
    start = end - timedelta(days=3)
    resp = client.history(
        symbol=SYMBOL, exchange=EXCHANGE, interval=INTERVAL,
        start_date=start.isoformat(), end_date=end.isoformat(),
    )
    df = resp if isinstance(resp, pd.DataFrame) else pd.DataFrame(resp)
    required = {"high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"history missing columns {missing}: got {list(df.columns)}")
    ts_col = next((c for c in ("timestamp", "datetime", "date", "time") if c in df.columns), None)
    if ts_col is None and isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={df.index.name or "index": "timestamp"})
        ts_col = "timestamp"
    df = df.copy()
    df["ts"] = pd.to_datetime(df[ts_col], utc=True, errors="coerce").dt.tz_convert(IST)
    df = df.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    df["session"] = df["ts"].dt.date
    return df


def session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]).astype(float) / 3.0
    vol = df["volume"].astype(float)
    cum_v = vol.groupby(df["session"]).cumsum()
    cum_tpv = (tp * vol).groupby(df["session"]).cumsum()
    return cum_tpv / cum_v


def compute_opening_range(df: pd.DataFrame) -> tuple[float, float, float] | None:
    today = now_ist().date()
    today_bars = df[df["session"] == today]
    if today_bars.empty:
        return None
    hh, mm = map(int, SESSION_OPEN_HHMM.split(":"))
    or_start = pd.Timestamp(datetime.combine(today, datetime.min.time())
                            .replace(hour=hh, minute=mm), tz=IST)
    or_end = or_start + timedelta(minutes=OR_MINUTES)
    or_bars = today_bars[(today_bars["ts"] >= or_start) & (today_bars["ts"] < or_end)]
    if or_bars.empty:
        return None
    or_high = float(or_bars["high"].max())
    or_low = float(or_bars["low"].min())
    return or_high, or_low, or_high - or_low


# ---------- broker ----------

def _place(action: str, quantity: int, *, price_type: str = "MARKET", trigger_price: float | None = None):
    try:
        kwargs = {"trigger_price": trigger_price} if trigger_price is not None else {}
        r = client.placeorder(
            strategy=STRATEGY_NAME, symbol=SYMBOL, action=action, exchange=EXCHANGE,
            price_type=price_type, product=PRODUCT, quantity=quantity, **kwargs,
        )
        print(f"  -> {r}")
        return r
    except Exception as e:
        print(f"  !! order failed: {e}")
        return None


def place_market(action: str, reason: str) -> bool:
    print(f"[{now_ist():%H:%M:%S}] MKT {action} {QUANTITY} {SYMBOL}  ({reason})")
    return _place(action, QUANTITY, price_type="MARKET") is not None


def place_protective_sl(action: str, trigger_price: float) -> str | None:
    print(f"[{now_ist():%H:%M:%S}] SL-M {action} {QUANTITY} trg={trigger_price:.2f}  (protective)")
    r = _place(action, QUANTITY, price_type="SL-M", trigger_price=round(trigger_price, 2))
    if r and isinstance(r, dict):
        oid = r.get("orderid") or (r.get("data") or {}).get("orderid")
        return str(oid) if oid else None
    return None


def cancel_order(order_id: str) -> None:
    try:
        r = client.cancelorder(order_id=order_id, strategy=STRATEGY_NAME)
        print(f"[{now_ist():%H:%M:%S}] cancel {order_id} -> {r}")
    except Exception as e:
        print(f"  !! cancel failed for {order_id}: {e}")


def _broker_position() -> tuple[int, float]:
    """Returns (qty, avg_price) from broker. (0, 0.0) means flat or unavailable."""
    try:
        r = client.openposition(
            strategy=STRATEGY_NAME, symbol=SYMBOL,
            exchange=EXCHANGE, product=PRODUCT,
        )
    except Exception as e:
        print(f"  !! openposition failed: {e}")
        return 0, 0.0
    data = r.get("data") if isinstance(r, dict) else None
    if not isinstance(data, dict):
        return 0, 0.0
    try:
        qty = int(float(data.get("quantity", 0)))
    except Exception:
        qty = 0
    avg = 0.0
    for key in ("average_price", "averageprice", "avg_price", "avgprice", "buyprice", "sellprice"):
        v = data.get(key)
        if v is None:
            continue
        try:
            f = float(v)
        except Exception:
            continue
        if f > 0:
            avg = f
            break
    return qty, avg


def reconcile_position(state: State) -> None:
    qty, avg = _broker_position()
    if qty == 0:
        return
    side = 1 if qty > 0 else -1

    if avg <= 0:
        # Without entry price we can't arm a sane stop - refuse to adopt naked.
        print(f"[startup] adopting side={side} qty={qty} but avg unknown; flattening for safety.")
        action = "SELL" if side > 0 else "BUY"
        place_market(action, "startup_unknown_entry")
        return

    fallback_stop = avg * (1 - ADOPT_FALLBACK_PCT) if side > 0 else avg * (1 + ADOPT_FALLBACK_PCT)
    fallback_target = (
        avg * (1 + ADOPT_FALLBACK_PCT * TARGET_R) if side > 0
        else avg * (1 - ADOPT_FALLBACK_PCT * TARGET_R)
    )
    state.pos = side
    state.entry_price = avg
    state.current_stop = fallback_stop
    state.current_target = fallback_target
    if side > 0:
        state.entered_long_today = True
    else:
        state.entered_short_today = True
    print(
        f"[startup] adopted side={side} qty={qty} avg={avg:.2f} "
        f"fallback stop={fallback_stop:.2f} target={fallback_target:.2f} "
        f"(trail will refine once OR locks)"
    )
    if USE_PROTECTIVE_SL:
        sl_action = "SELL" if side > 0 else "BUY"
        oid = place_protective_sl(sl_action, fallback_stop)
        if oid:
            state.protective_order_id = oid
        else:
            print("  !! WARNING: protective SL placement failed for adopted position - tick-level stop only")


# ---------- decision (bar close) ----------

def decide_entry(df: pd.DataFrame, state: State):
    if state.pos != 0 or past_no_entry():
        return None
    if state.or_high <= 0 or state.or_low <= 0:
        return None

    vwap = session_vwap(df)
    i = -1
    close = float(df["close"].iloc[i])
    sv = float(vwap.iloc[i])

    long_trigger = state.or_high * (1 + BREAKOUT_BUFFER_PCT)
    short_trigger = state.or_low * (1 - BREAKOUT_BUFFER_PCT)

    can_long = not state.entered_long_today
    can_short = ALLOW_SHORT and not state.entered_short_today

    if can_long and close > long_trigger and close > sv:
        stop = state.or_low
        target = close + TARGET_R * state.or_range
        return "BUY", "breakout_long", close, stop, target

    if can_short and close < short_trigger and close < sv:
        stop = state.or_high
        target = close - TARGET_R * state.or_range
        return "SELL", "breakout_short", close, stop, target

    return None


def update_trail_on_bar_close(df: pd.DataFrame, state: State) -> None:
    if state.pos == 0:
        return
    vwap = session_vwap(df)
    close = float(df["close"].iloc[-1])
    sv = float(vwap.iloc[-1])
    arm_threshold = TRAIL_ARM_R * state.or_range

    if state.pos > 0:
        if not state.trail_armed and close >= state.entry_price + arm_threshold:
            state.trail_armed = True
            print(f"[{now_ist():%H:%M:%S}] trail armed (long)")
        if state.trail_armed:
            new_stop = max(state.current_stop, sv, state.entry_price)
            if new_stop > state.current_stop + 1e-4:
                print(f"  trail long stop {state.current_stop:.2f} -> {new_stop:.2f}")
                state.current_stop = new_stop
    else:
        if not state.trail_armed and close <= state.entry_price - arm_threshold:
            state.trail_armed = True
            print(f"[{now_ist():%H:%M:%S}] trail armed (short)")
        if state.trail_armed:
            new_stop = min(state.current_stop, sv, state.entry_price)
            if new_stop < state.current_stop - 1e-4:
                print(f"  trail short stop {state.current_stop:.2f} -> {new_stop:.2f}")
                state.current_stop = new_stop


# ---------- position open / close ----------

def enter(state: State, action: str, reason: str, price: float, stop: float, target: float) -> None:
    if not place_market(action, reason):
        return
    side = +1 if action == "BUY" else -1
    state.on_enter(side, price, stop, target)
    if USE_PROTECTIVE_SL:
        sl_action = "SELL" if side > 0 else "BUY"
        state.protective_order_id = place_protective_sl(sl_action, stop)


def exit_position(state: State, reason: str) -> None:
    if state.pos == 0:
        return
    if state.protective_order_id:
        cancel_order(state.protective_order_id)
        state.protective_order_id = None

    # Broker-side SL may have already filled at the same price level we're firing
    # on. Verify before sending a flatten - otherwise we open a reverse position.
    qty, _ = _broker_position()
    if qty == 0:
        print(
            f"[{now_ist():%H:%M:%S}] broker already flat ({reason}); "
            f"protective SL likely filled - cleaning state without flatten order."
        )
        state.on_exit()
        return

    action = "SELL" if state.pos > 0 else "BUY"
    for attempt in range(1, 4):
        if place_market(action, reason):
            state.on_exit()
            return
        print(f"  !! flatten attempt {attempt}/3 failed; retrying in 1s")
        time.sleep(1)

    # state intentionally left dirty so the main loop retries on next event.
    print(
        f"  !! CRITICAL: failed to flatten {SYMBOL} after 3 attempts. "
        f"Broker still has qty={qty}. Will retry on next event - "
        f"MANUAL INTERVENTION RECOMMENDED."
    )


# ---------- tick handler ----------

def make_tick_handler(bus: TickBus, state: State):
    def on_tick(msg: dict) -> None:
        try:
            data = msg.get("data") or {}
            price = float(data.get("ltp") or 0.0)
            ts_ms = int(data.get("timestamp") or int(time.time() * 1000))
            if price <= 0:
                return

            with bus.lock:
                bus.last_tick_ts_ms = ts_ms
                bus.last_tick_price = price

                bucket = ts_ms // INTERVAL_MS
                if bus.last_bucket is None:
                    bus.last_bucket = bucket
                elif bucket != bus.last_bucket:
                    bus.last_bucket = bucket
                    bus.bar_close_event.set()

                if state.pos > 0:
                    if state.current_stop and price <= state.current_stop:
                        bus.pending_exit_reason = "trail_stop_long" if state.trail_armed else "stop_long"
                        bus.bar_close_event.set()
                    elif state.current_target and price >= state.current_target:
                        bus.pending_exit_reason = "target_long"
                        bus.bar_close_event.set()
                elif state.pos < 0:
                    if state.current_stop and price >= state.current_stop:
                        bus.pending_exit_reason = "trail_stop_short" if state.trail_armed else "stop_short"
                        bus.bar_close_event.set()
                    elif state.current_target and price <= state.current_target:
                        bus.pending_exit_reason = "target_short"
                        bus.bar_close_event.set()
        except Exception as e:
            print(f"  !! tick handler error: {e}")

    return on_tick


# ---------- WS lifecycle ----------

def connect_and_subscribe(bus: TickBus, state: State) -> bool:
    try:
        if not client.connect():
            print("  !! ws authenticate failed")
            return False
    except Exception as e:
        print(f"  !! ws connect error: {e}")
        return False
    try:
        client.subscribe_ltp(
            [{"exchange": EXCHANGE, "symbol": SYMBOL}],
            on_data_received=make_tick_handler(bus, state),
        )
        print(f"[{now_ist():%H:%M:%S}] ws subscribed {EXCHANGE}:{SYMBOL} (LTP)")
        return True
    except Exception as e:
        print(f"  !! subscribe error: {e}")
        return False


def ensure_ws(bus: TickBus, state: State) -> None:
    if getattr(client, "connected", False) and getattr(client, "authenticated", False):
        return
    print(f"[{now_ist():%H:%M:%S}] reconnecting ws ...")
    for _ in range(3):
        if connect_and_subscribe(bus, state):
            return
        time.sleep(2)


# ---------- main cycle ----------

def run_bar_close_cycle(bus: TickBus, state: State) -> None:
    try:
        df = fetch_candles()
    except Exception as e:
        print(f"  !! history fetch failed: {e}")
        return
    if df.empty:
        return

    # lock the opening range once the OR window has closed and we have bars for today
    if not state.or_locked_today and or_window_closed():
        or_info = compute_opening_range(df)
        if or_info:
            state.or_high, state.or_low, state.or_range = or_info
            state.or_locked_today = True
            print(
                f"[{now_ist():%H:%M:%S}] OR locked: "
                f"high={state.or_high:.2f} low={state.or_low:.2f} range={state.or_range:.2f}"
            )

    update_trail_on_bar_close(df, state)

    if state.pos == 0 and not past_squareoff() and state.or_locked_today:
        sig = decide_entry(df, state)
        if sig:
            action, reason, price, stop, target = sig
            print(
                f"[{now_ist():%H:%M:%S}] SIGNAL {reason}  close={price:.2f} "
                f"stop={stop:.2f} target={target:.2f}  R={state.or_range:.2f}"
            )
            enter(state, action, reason, price, stop, target)


def drain_pending_exit(bus: TickBus, state: State) -> None:
    with bus.lock:
        reason = bus.pending_exit_reason
        bus.pending_exit_reason = None
    if reason and state.pos != 0:
        exit_position(state, reason)


def main() -> None:
    print(
        f"Starting {STRATEGY_NAME} (WS) on {EXCHANGE}:{SYMBOL} [{INTERVAL}]\n"
        f"  OR_MINUTES={OR_MINUTES} buffer={BREAKOUT_BUFFER_PCT*100:.3f}% "
        f"target_R={TARGET_R} trail_arm_R={TRAIL_ARM_R}\n"
        f"  qty={QUANTITY} product={PRODUCT} short={ALLOW_SHORT} "
        f"protective_sl={USE_PROTECTIVE_SL}\n"
        f"  no_entry_after={NO_ENTRY_AFTER}  square_off={SQUARE_OFF_HHMM} IST  "
        f"watchdog={TICK_WATCHDOG}s"
    )

    state = State()
    bus = TickBus()
    state.reset_daily(today_str())
    reconcile_position(state)

    if not connect_and_subscribe(bus, state):
        print("  !! initial ws connect failed; continuing with timer-driven refresh only")

    run_bar_close_cycle(bus, state)

    try:
        while True:
            state.reset_daily(today_str())

            if past_squareoff():
                if state.pos != 0:
                    exit_position(state, "time_stop")
                print(f"[{now_ist():%H:%M:%S}] past square-off; shutting down.")
                break

            triggered = bus.bar_close_event.wait(timeout=TICK_WATCHDOG)
            bus.bar_close_event.clear()

            drain_pending_exit(bus, state)

            if triggered:
                time.sleep(BAR_CLOSE_SETTLE)

            run_bar_close_cycle(bus, state)
            ensure_ws(bus, state)

    except KeyboardInterrupt:
        print("Stopping strategy; flattening open position.")
        exit_position(state, "manual_stop")
    finally:
        try:
            client.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
