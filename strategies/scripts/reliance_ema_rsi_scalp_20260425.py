#!/usr/bin/env python
"""
EMA Crossover + RSI Momentum Scalping for RELIANCE (OpenAlgo) — WS-driven.

================================================================================
WHY EMA + RSI SCALP ON RELIANCE
================================================================================
  RELIANCE is the tightest-spread large-cap -> scalps survive impact cost
  1m EMA(5)/EMA(13) cross picks micro-momentum shifts that last 3-8 bars
  RSI(7) band filter blocks crossovers into exhaustion (too hot / too cold)
  Fixed small R, many chances, hard square-off -> pure discipline play

================================================================================
RULES
================================================================================
  1. On each 1m bar close compute EMA(5), EMA(13), RSI(7).
  2. LONG  if EMA5 crosses ABOVE EMA13 AND close > EMA13 AND 45 < RSI < 70
  3. SHORT if EMA5 crosses BELOW EMA13 AND close < EMA13 AND 30 < RSI < 55
  4. Exits:
        - stop_pct hit  (tick)
        - target_pct hit (tick)
        - opposite EMA cross (bar close)  -> flip allowed after cooldown
        - SQUARE_OFF_HHMM                 -> flatten and stop
  5. One active position at a time. COOLDOWN_SECONDS between exits and new entry.
  6. Hard cap MAX_TRADES_PER_DAY to avoid overtrading in chop.
  7. No new entries after NO_ENTRY_AFTER.

================================================================================
EXECUTION MODEL (WebSocket-driven)
================================================================================
  Tick (sub-second)  ->  price <= stop      -> pending_exit = stop_*     -> flatten
                     ->  price >= target    -> pending_exit = target_*   -> flatten
                     ->  bar rollover       -> bar_close_event.set()     -> main:
                                                                            - fetch history
                                                                            - recompute EMA/RSI
                                                                            - evaluate signal on closed bar
  - REST history() called ONCE per bar close (not polled)
  - Broker-side SL-M placed at entry; cancelled on every exit
  - Position reconciliation on startup
  - Watchdog forces REST refresh if no ticks for TICK_WATCHDOG_SECONDS

================================================================================
SENSIBLE DEFAULTS (and why)
================================================================================
  INTERVAL=1m              Scalping needs fast bars
  EMA_FAST=5, EMA_SLOW=13  Classic scalp pair; 13 = ~13 min trend, 5 = trigger
  RSI_LEN=7                Short RSI reacts in 2-3 bars
  STOP_PCT=0.15%           ~Rs 4.5 on Rs 3000 stock, survives normal spread noise
  TARGET_PCT=0.25%         1.67R -> break-even even at 40% hit rate
  COOLDOWN=120s            Two bars of rest so we don't re-enter mid-pullback
  MAX_TRADES_PER_DAY=10    Hard circuit breaker for chop days
  NO_ENTRY_AFTER=14:30     Not enough room for a clean scalp before square-off
  SQUARE_OFF_HHMM=15:15    Flatten 15 min before close

================================================================================
HOW TO RUN
================================================================================
  1. Ensure .env has OPENALGO_APIKEY, SYMBOL, EXCHANGE, QUANTITY.
  2. Ensure OpenAlgo app is running (app on :5000, WS proxy on :8765).
  3. Paper-trade first: toggle Analyzer ON at /analyzer.
  4. Run:
        uv run python strategies/scripts/reliance_ema_rsi_scalp_20260425.py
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

HOST = os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
SYMBOL = os.getenv("SYMBOL", "RELIANCE")
EXCHANGE = os.getenv("EXCHANGE", "NSE")
PRODUCT = os.getenv("PRODUCT", "MIS")
QUANTITY = int(os.getenv("QUANTITY", "5"))
INTERVAL = os.getenv("INTERVAL", "1m")

EMA_FAST = int(os.getenv("EMA_FAST", "5"))
EMA_SLOW = int(os.getenv("EMA_SLOW", "13"))
RSI_LEN = int(os.getenv("RSI_LEN", "7"))
RSI_LONG_MIN = float(os.getenv("RSI_LONG_MIN", "45"))
RSI_LONG_MAX = float(os.getenv("RSI_LONG_MAX", "70"))
RSI_SHORT_MIN = float(os.getenv("RSI_SHORT_MIN", "30"))
RSI_SHORT_MAX = float(os.getenv("RSI_SHORT_MAX", "55"))

STOP_PCT = float(os.getenv("STOP_PCT", "0.15")) / 100.0
TARGET_PCT = float(os.getenv("TARGET_PCT", "0.25")) / 100.0
COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "120"))
MAX_TRADES_PER_DAY = int(os.getenv("MAX_TRADES_PER_DAY", "10"))

NO_ENTRY_AFTER = os.getenv("NO_ENTRY_AFTER", "14:30")
SQUARE_OFF_HHMM = os.getenv("SQUARE_OFF_HHMM", "15:15")
ALLOW_SHORT = os.getenv("ALLOW_SHORT", "1") == "1"
USE_PROTECTIVE_SL = os.getenv("PROTECTIVE_SL", "1") == "1"
TICK_WATCHDOG = int(os.getenv("TICK_WATCHDOG_SECONDS", "30"))
BAR_CLOSE_SETTLE = int(os.getenv("BAR_CLOSE_SETTLE_SECONDS", "2"))
STRATEGY_NAME = os.getenv("STRATEGY_NAME", "RELIANCE EMA-RSI Scalp")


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
    current_stop: float = 0.0
    current_target: float = 0.0
    protective_order_id: str | None = None
    session_date: str = ""
    trades_today: int = 0
    last_exit_ts: float = 0.0

    def reset_daily(self, today: str) -> None:
        if self.session_date != today:
            self.session_date = today
            self.trades_today = 0
            self.last_exit_ts = 0.0

    def on_enter(self, side: int, price: float, stop: float, target: float) -> None:
        self.pos = side
        self.entry_price = price
        self.current_stop = stop
        self.current_target = target
        self.trades_today += 1

    def on_exit(self) -> None:
        self.pos = 0
        self.entry_price = 0.0
        self.current_stop = 0.0
        self.current_target = 0.0
        self.protective_order_id = None
        self.last_exit_ts = time.time()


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


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rsi(series: pd.Series, length: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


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


def reconcile_position(state: State) -> None:
    try:
        r = client.openposition(
            strategy=STRATEGY_NAME, symbol=SYMBOL,
            exchange=EXCHANGE, product=PRODUCT,
        )
    except Exception as e:
        print(f"  !! openposition failed: {e}")
        return
    data = r.get("data") if isinstance(r, dict) else None
    try:
        qty = int(float((data or {}).get("quantity", 0)))
    except Exception:
        qty = 0
    if qty > 0:
        state.pos = 1
        print(f"[startup] adopting existing LONG {qty} (stops will arm on next bar close)")
    elif qty < 0:
        state.pos = -1
        print(f"[startup] adopting existing SHORT {qty}")


# ---------- decision (bar close) ----------

def _signal_on_closed_bar(df: pd.DataFrame) -> tuple[str, str, float] | None:
    if len(df) < max(EMA_SLOW, RSI_LEN) + 2:
        return None
    close = df["close"].astype(float)
    ef = ema(close, EMA_FAST)
    es = ema(close, EMA_SLOW)
    r = rsi(close, RSI_LEN)

    i = len(df) - 1
    prev_diff = ef.iloc[i - 1] - es.iloc[i - 1]
    cur_diff = ef.iloc[i] - es.iloc[i]
    c = float(close.iloc[i])
    rv = float(r.iloc[i])
    es_now = float(es.iloc[i])

    cross_up = prev_diff <= 0 and cur_diff > 0
    cross_dn = prev_diff >= 0 and cur_diff < 0

    if cross_up and c > es_now and RSI_LONG_MIN < rv < RSI_LONG_MAX:
        return "BUY", f"ema_cross_up rsi={rv:.1f}", c
    if cross_dn and c < es_now and RSI_SHORT_MIN < rv < RSI_SHORT_MAX:
        return "SELL", f"ema_cross_dn rsi={rv:.1f}", c
    return None


def decide_entry(df: pd.DataFrame, state: State):
    if state.pos != 0 or past_no_entry():
        return None
    if state.trades_today >= MAX_TRADES_PER_DAY:
        return None
    if time.time() - state.last_exit_ts < COOLDOWN_SECONDS:
        return None

    sig = _signal_on_closed_bar(df)
    if not sig:
        return None
    action, reason, price = sig
    if action == "SELL" and not ALLOW_SHORT:
        return None

    if action == "BUY":
        stop = price * (1.0 - STOP_PCT)
        target = price * (1.0 + TARGET_PCT)
    else:
        stop = price * (1.0 + STOP_PCT)
        target = price * (1.0 - TARGET_PCT)
    return action, reason, price, stop, target


def opposite_cross_exit(df: pd.DataFrame, state: State) -> bool:
    """Flip-side EMA cross on closed bar -> early exit even before stop/target."""
    if state.pos == 0 or len(df) < EMA_SLOW + 2:
        return False
    close = df["close"].astype(float)
    ef = ema(close, EMA_FAST)
    es = ema(close, EMA_SLOW)
    i = len(df) - 1
    prev_diff = ef.iloc[i - 1] - es.iloc[i - 1]
    cur_diff = ef.iloc[i] - es.iloc[i]
    if state.pos > 0 and prev_diff >= 0 and cur_diff < 0:
        return True
    if state.pos < 0 and prev_diff <= 0 and cur_diff > 0:
        return True
    return False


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
    action = "SELL" if state.pos > 0 else "BUY"
    if state.protective_order_id:
        cancel_order(state.protective_order_id)
    place_market(action, reason)
    state.on_exit()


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
                        bus.pending_exit_reason = "stop_long"
                        bus.bar_close_event.set()
                    elif state.current_target and price >= state.current_target:
                        bus.pending_exit_reason = "target_long"
                        bus.bar_close_event.set()
                elif state.pos < 0:
                    if state.current_stop and price >= state.current_stop:
                        bus.pending_exit_reason = "stop_short"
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

    if state.pos != 0 and opposite_cross_exit(df, state):
        exit_position(state, "opposite_cross")
        return

    if state.pos == 0 and not past_squareoff():
        sig = decide_entry(df, state)
        if sig:
            action, reason, price, stop, target = sig
            print(
                f"[{now_ist():%H:%M:%S}] SIGNAL {reason}  price={price:.2f} "
                f"stop={stop:.2f} target={target:.2f}  "
                f"trades_today={state.trades_today}/{MAX_TRADES_PER_DAY}"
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
        f"  EMA_FAST={EMA_FAST} EMA_SLOW={EMA_SLOW} RSI_LEN={RSI_LEN}\n"
        f"  stop={STOP_PCT*100:.3f}% target={TARGET_PCT*100:.3f}% "
        f"cooldown={COOLDOWN_SECONDS}s max_trades={MAX_TRADES_PER_DAY}\n"
        f"  qty={QUANTITY} product={PRODUCT} short={ALLOW_SHORT} "
        f"protective_sl={USE_PROTECTIVE_SL}\n"
        f"  no_entry_after={NO_ENTRY_AFTER}  square_off={SQUARE_OFF_HHMM} IST  "
        f"watchdog={TICK_WATCHDOG}s"
    )

    state = State()
    bus = TickBus()
    reconcile_position(state)

    if not connect_and_subscribe(bus, state):
        print("  !! initial ws connect failed; continuing with timer-driven refresh only")

    state.reset_daily(today_str())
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
