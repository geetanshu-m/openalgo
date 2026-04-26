#!/usr/bin/env python
"""
BANKNIFTY ATM Options Scalper — VWAP + EMA(9/21) + OI Confirmation (OpenAlgo) — WS-driven.

================================================================================
WHY THIS SETUP
================================================================================
  BANKNIFTY moves fast and respects VWAP intraday      -> VWAP gives directional bias
  EMA(9)/EMA(21) cross prints a clean momentum trigger -> entry timing
  Option OI rising on the trade side confirms          -> writers being added on the
                                                          OPPOSITE side / buyers
                                                          stepping in on OUR side
  ATM premium with 25% SL / 50% target is the classic  -> 1:2 R/R, survives sub-50%
   index-options scalp                                    win-rate
  Hard 15:15 square-off                                 -> never carry naked options
                                                          into the close

================================================================================
PHASE -> CODE MAP
================================================================================
  Phase 1 (Setup)          -> lock_atm() + subscribe_options()
  Phase 2 (Warm-up wait)   -> past_warmup() gate (default 09:45)
  Phase 3 (Signal loop)    -> run_bar_close_cycle() + decide_entry()
  Phase 4 (Position mgmt)  -> enter()  (computes lots, SL=25%, target=50%)
  Phase 5 (Exit logic)     -> tick handler + 15:15 force-flatten
  Phase 6 (Daily wrap)     -> trade_count log + 15:30 shutdown

================================================================================
RULES
================================================================================
  1. At startup, fetch BANKNIFTY spot, compute ATM strike (round to STRIKE_STEP).
     Build CE_SYMBOL = BANKNIFTY{EXPIRY}{ATM}CE  and PE_SYMBOL = ...PE.
     Subscribe to all three: index + ATM CE + ATM PE.
  2. Do nothing until WARMUP_UNTIL (default 09:45 IST).
  3. On every closed 5m bar of the BANKNIFTY index:
        Compute VWAP, EMA(9), EMA(21).
        Quote both ATM CE and ATM PE -> capture OI.
        ce_oi_rising = oi_now > oi_prev_bar
        pe_oi_rising = mirror.
  4. CE entry  if  cross(EMA9 above EMA21)  AND  close > VWAP*(1+buffer)  AND  ce_oi_rising
     PE entry  if  cross(EMA9 below EMA21)  AND  close < VWAP*(1-buffer)  AND  pe_oi_rising
  5. Sizing:
        risk_per_lot = premium * SL_PCT * LOT_SIZE
        lots         = floor(CAPITAL_RISK_PER_TRADE / risk_per_lot)
        qty          = lots * LOT_SIZE
        SL           = premium * (1 - SL_PCT)       (e.g. 25% -> SL at 0.75 * premium)
        TARGET       = premium * (1 + TARGET_PCT)   (e.g. 50% -> target at 1.50 * premium)
  6. Exits (first to fire wins):
        - tick: option LTP <= SL or >= TARGET
        - hard time stop: SQUARE_OFF_HHMM (default 15:15)
  7. One position at a time. COOLDOWN_SECONDS between exits and the next entry.
     Hard cap MAX_TRADES_PER_DAY. Stop entirely at SHUTDOWN_HHMM (default 15:30).

================================================================================
EXECUTION MODEL (WebSocket-driven)
================================================================================
  Index ticks       -> bar bucket clock; on rollover -> bar_close_event
  Option ticks      -> live SL/target check on the ACTIVE option only -> flatten
  Bar close (main)  -> fetch index history (REST), refresh OI (REST quotes),
                       evaluate signal, place buy + protective SL-M
  Watchdog          -> if no ticks for TICK_WATCHDOG_SECONDS, force REST refresh
  Reconcile         -> at startup, warns about any existing CE/PE position;
                       script does NOT auto-adopt option positions (safer for
                       weeklies — clear them manually before starting)

================================================================================
ENVIRONMENT VARIABLES (all optional except OPENALGO_APIKEY)
================================================================================
    OPENALGO_APIKEY            required
    OPENALGO_HOST              http://127.0.0.1:5000
    INDEX_SYMBOL               BANKNIFTY
    INDEX_EXCHANGE             NSE_INDEX
    OPTION_ROOT                BANKNIFTY              symbol prefix for options
    OPTION_EXCHANGE            NFO
    STRIKE_STEP                100                    BANKNIFTY=100, NIFTY=50
    LOT_SIZE                   15                     BANKNIFTY lot size
    PRODUCT                    MIS                    intraday only
    INTERVAL                   5m
    EMA_FAST                   9
    EMA_SLOW                   21
    BREAKOUT_BUFFER_PCT        0.05                   pct above/below VWAP (0.05%)
    SL_PCT                     25                     % of premium for stop
    TARGET_PCT                 50                     % of premium for target
    CAPITAL_RISK_PER_TRADE     5000                   Rs per trade
    COOLDOWN_SECONDS           180
    MAX_TRADES_PER_DAY         5
    WARMUP_UNTIL               09:45
    SQUARE_OFF_HHMM            15:15
    SHUTDOWN_HHMM              15:30
    ALLOW_CE                   1
    ALLOW_PE                   1
    PROTECTIVE_SL              1
    TICK_WATCHDOG_SECONDS      45
    BAR_CLOSE_SETTLE_SECONDS   3
    STRATEGY_NAME              BN ATM Scalp

================================================================================
HOW TO RUN
================================================================================
  1. Ensure .env has OPENALGO_APIKEY. The next weekly expiry (Thursday) is
     auto-derived in OpenAlgo's canonical format ([Symbol][DDMMMYY][Strike][CE/PE]).
  2. Ensure OpenAlgo app is running (app on :5000, WS proxy on :8765).
  3. Paper-trade first: toggle Analyzer ON at /analyzer.
  4. Manually flatten any existing BANKNIFTY option positions BEFORE starting.
  5. Run:
        uv run python strategies/scripts/banknifty_vwap_ema_oi_options_20260425.py

================================================================================
WHAT THIS SCRIPT DOES NOT DO (on purpose)
================================================================================
  - No multi-strike / strike-switching mid-day (ATM locked at startup; deterministic
    for OI comparison across bars)
  - No straddle/strangle multi-leg (single-leg directional only)
  - No auto-adoption of existing option positions (safer for weeklies)
"""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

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
INDEX_SYMBOL = os.getenv("INDEX_SYMBOL", "BANKNIFTY")
INDEX_EXCHANGE = os.getenv("INDEX_EXCHANGE", "NSE_INDEX")
OPTION_ROOT = os.getenv("OPTION_ROOT", "BANKNIFTY")
OPTION_EXCHANGE = os.getenv("OPTION_EXCHANGE", "NFO")
STRIKE_STEP = int(os.getenv("STRIKE_STEP", "100"))
LOT_SIZE = int(os.getenv("LOT_SIZE", "15"))
PRODUCT = os.getenv("PRODUCT", "MIS")
INTERVAL = os.getenv("INTERVAL", "5m")

EMA_FAST = int(os.getenv("EMA_FAST", "9"))
EMA_SLOW = int(os.getenv("EMA_SLOW", "21"))
BREAKOUT_BUFFER_PCT = float(os.getenv("BREAKOUT_BUFFER_PCT", "0.05")) / 100.0
SL_PCT = float(os.getenv("SL_PCT", "25")) / 100.0
TARGET_PCT = float(os.getenv("TARGET_PCT", "50")) / 100.0
CAPITAL_RISK_PER_TRADE = float(os.getenv("CAPITAL_RISK_PER_TRADE", "5000"))
COOLDOWN_SECONDS = int(os.getenv("COOLDOWN_SECONDS", "180"))
MAX_TRADES_PER_DAY = int(os.getenv("MAX_TRADES_PER_DAY", "5"))

WARMUP_UNTIL = os.getenv("WARMUP_UNTIL", "09:45")
SQUARE_OFF_HHMM = os.getenv("SQUARE_OFF_HHMM", "15:15")
SHUTDOWN_HHMM = os.getenv("SHUTDOWN_HHMM", "15:30")
ALLOW_CE = os.getenv("ALLOW_CE", "1") == "1"
ALLOW_PE = os.getenv("ALLOW_PE", "1") == "1"
USE_PROTECTIVE_SL = os.getenv("PROTECTIVE_SL", "1") == "1"
TICK_WATCHDOG = int(os.getenv("TICK_WATCHDOG_SECONDS", "45"))
BAR_CLOSE_SETTLE = int(os.getenv("BAR_CLOSE_SETTLE_SECONDS", "3"))
STRATEGY_NAME = os.getenv("STRATEGY_NAME", "BN ATM Scalp")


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
    side: str | None = None       # "CE" | "PE" | None
    option_symbol: str | None = None
    qty: int = 0
    entry_price: float = 0.0
    current_stop: float = 0.0
    current_target: float = 0.0
    protective_order_id: str | None = None
    atm_strike: int = 0
    ce_symbol: str = ""
    pe_symbol: str = ""
    expiry: str = ""
    atm_locked: bool = False
    last_ce_oi: float = 0.0
    last_pe_oi: float = 0.0
    session_date: str = ""
    trade_count: int = 0
    last_exit_ts: float = 0.0
    subscribed_options: set[str] = field(default_factory=set)

    def reset_daily(self, today: str) -> None:
        if self.session_date != today:
            self.session_date = today
            self.trade_count = 0
            self.last_exit_ts = 0.0
            self.last_ce_oi = 0.0
            self.last_pe_oi = 0.0

    def on_enter(self, side: str, sym: str, qty: int,
                 price: float, stop: float, target: float) -> None:
        self.side = side
        self.option_symbol = sym
        self.qty = qty
        self.entry_price = price
        self.current_stop = stop
        self.current_target = target
        self.trade_count += 1

    def on_exit(self) -> None:
        self.side = None
        self.option_symbol = None
        self.qty = 0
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
        self.last_index_price: float = 0.0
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


def past_warmup() -> bool:
    return _hhmm_passed(WARMUP_UNTIL)


def past_squareoff() -> bool:
    return _hhmm_passed(SQUARE_OFF_HHMM)


def past_shutdown() -> bool:
    return _hhmm_passed(SHUTDOWN_HHMM)


# ---------- symbol helpers ----------

def _next_expiry_code() -> str:
    """Returns DDMMMYY (e.g. '30APR26') for the nearest unexpired contract.

    Asks the broker via client.expiry() first - that's the source of truth for
    weekday (Wed vs Thu), weekly vs monthly, and holiday-shifted expiries.
    Falls back to a local 'next Thursday' derivation if the API is unavailable
    or returns nothing usable.

    Symbol format: OpenAlgo canonical [Symbol][DDMMMYY][Strike][CE/PE]
    (see database/token_db_enhanced.py for the regex).
    """
    today = now_ist().date()
    try:
        r = client.expiry(symbol=OPTION_ROOT, exchange=OPTION_EXCHANGE, instrumenttype="options")
    except Exception as e:
        print(f"  !! client.expiry() error: {e}")
        r = None

    if isinstance(r, dict):
        raw = r.get("data") or r.get("expiry_dates") or r.get("expiries") or []
        # Some brokers nest under symbol/instrument keys
        if isinstance(raw, dict):
            for v in raw.values():
                if isinstance(v, list):
                    raw = v
                    break
        if isinstance(raw, list):
            parsed: list[date] = []
            for s in raw:
                if not isinstance(s, str):
                    continue
                token = s.strip().upper()
                for fmt in ("%d%b%y", "%d-%b-%y", "%d-%b-%Y", "%Y-%m-%d"):
                    try:
                        parsed.append(datetime.strptime(token, fmt).date())
                        break
                    except ValueError:
                        continue
            for d in sorted(parsed):
                if d >= today:
                    return d.strftime("%d%b%y").upper()
            print("  !! client.expiry() returned no future dates; falling back to local Thursday")
        else:
            print("  !! client.expiry() response shape unrecognised; falling back to local Thursday")
    else:
        print("  !! client.expiry() unavailable; falling back to local Thursday derivation")

    THURSDAY = 3
    return (today + timedelta(days=(THURSDAY - today.weekday()) % 7)).strftime("%d%b%y").upper()


def build_option_symbol(strike: int, side: str, expiry: str) -> str:
    """OpenAlgo canonical: [Symbol][DDMMMYY][Strike][CE/PE].

    Used only as a fallback when optionchain() doesn't echo back the symbol.
    """
    return f"{OPTION_ROOT}{expiry}{strike}{side}"


@dataclass
class OptionSnapshot:
    """Single-call ATM option snapshot from client.optionchain()."""
    spot: float
    atm_strike: int
    ce_symbol: str
    pe_symbol: str
    ce_ltp: float
    pe_ltp: float
    ce_oi: float
    pe_oi: float


def fetch_option_snapshot(expiry_code: str, locked_strike: int = 0) -> OptionSnapshot | None:
    """One call to client.optionchain() returning ATM CE/PE LTP + OI.

    If locked_strike > 0, returns data for that exact strike (regardless of where
    spot has drifted) so OI comparisons stay consistent across bars. Otherwise
    returns the chain's reported ATM strike.
    """
    try:
        r = client.optionchain(
            underlying=OPTION_ROOT,
            exchange=INDEX_EXCHANGE,
            expiry_date=expiry_code,
            strike_count=5,
        )
    except Exception as e:
        print(f"  !! optionchain() failed: {e}")
        return None

    data = r.get("data", r) if isinstance(r, dict) else None
    if not isinstance(data, dict):
        return None

    try:
        spot = float(data.get("underlying_ltp", 0) or 0)
    except Exception:
        spot = 0.0
    try:
        chain_atm = int(float(data.get("atm_strike", 0) or 0))
    except Exception:
        chain_atm = 0
    chain = data.get("chain") or []
    if not isinstance(chain, list):
        return None

    target = locked_strike if locked_strike > 0 else chain_atm
    if target <= 0:
        return None

    for row in chain:
        if not isinstance(row, dict):
            continue
        try:
            s = int(float(row.get("strike", 0)))
        except Exception:
            continue
        if s != target:
            continue
        ce = row.get("ce") or {}
        pe = row.get("pe") or {}
        return OptionSnapshot(
            spot=spot,
            atm_strike=target,
            ce_symbol=str(ce.get("symbol", "") or ""),
            pe_symbol=str(pe.get("symbol", "") or ""),
            ce_ltp=float(ce.get("ltp") or 0),
            pe_ltp=float(pe.get("ltp") or 0),
            ce_oi=float(ce.get("oi") or 0),
            pe_oi=float(pe.get("oi") or 0),
        )
    return None


# ---------- data + indicators ----------

def fetch_index_candles() -> pd.DataFrame:
    end = now_ist().date()
    # 4 calendar days covers any 3-day weekend + cushion holiday so EMA(21)
    # always has a full prior session for warm-up. See review notes.
    start = end - timedelta(days=4)
    resp = client.history(
        symbol=INDEX_SYMBOL, exchange=INDEX_EXCHANGE, interval=INTERVAL,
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
    vol = df["volume"].astype(float).replace(0.0, 1e-9)
    cum_v = vol.groupby(df["session"]).cumsum()
    cum_tpv = (tp * vol).groupby(df["session"]).cumsum()
    return cum_tpv / cum_v


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.astype(float).ewm(span=length, adjust=False).mean()


def _quote_value(symbol: str, exchange: str, keys: tuple[str, ...]) -> float:
    try:
        r = client.quotes(symbol=symbol, exchange=exchange)
    except Exception as e:
        print(f"  !! quote failed for {symbol}: {e}")
        return 0.0
    data = r.get("data", r) if isinstance(r, dict) else None
    if not isinstance(data, dict):
        return 0.0
    for k in keys:
        v = data.get(k)
        if v is None:
            continue
        try:
            f = float(v)
        except Exception:
            continue
        if f > 0:
            return f
    return 0.0


def get_index_ltp() -> float:
    return _quote_value(INDEX_SYMBOL, INDEX_EXCHANGE, ("ltp", "last_price", "lastprice"))


def get_option_ltp(symbol: str) -> float:
    return _quote_value(symbol, OPTION_EXCHANGE, ("ltp", "last_price", "lastprice"))


def get_option_oi(symbol: str) -> float:
    return _quote_value(symbol, OPTION_EXCHANGE, ("oi", "openinterest", "open_interest"))


# ---------- broker ----------

def _place(action: str, symbol: str, exchange: str, quantity: int, *,
           price_type: str = "MARKET", trigger_price: float | None = None):
    try:
        kwargs = {"trigger_price": trigger_price} if trigger_price is not None else {}
        r = client.placeorder(
            strategy=STRATEGY_NAME, symbol=symbol, action=action, exchange=exchange,
            price_type=price_type, product=PRODUCT, quantity=quantity, **kwargs,
        )
        print(f"  -> {r}")
        return r
    except Exception as e:
        print(f"  !! order failed: {e}")
        return None


def place_buy(symbol: str, qty: int, reason: str) -> bool:
    print(f"[{now_ist():%H:%M:%S}] BUY  {qty} {symbol}  ({reason})")
    return _place("BUY", symbol, OPTION_EXCHANGE, qty, price_type="MARKET") is not None


def place_sell(symbol: str, qty: int, reason: str) -> bool:
    print(f"[{now_ist():%H:%M:%S}] SELL {qty} {symbol}  ({reason})")
    return _place("SELL", symbol, OPTION_EXCHANGE, qty, price_type="MARKET") is not None


def place_protective_sl(symbol: str, qty: int, trigger_price: float) -> str | None:
    print(f"[{now_ist():%H:%M:%S}] SL-M SELL {qty} {symbol} trg={trigger_price:.2f}  (protective)")
    r = _place("SELL", symbol, OPTION_EXCHANGE, qty,
               price_type="SL-M", trigger_price=round(trigger_price, 2))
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


def _broker_position(symbol: str) -> tuple[int, float]:
    """Returns (qty, avg_price) for a specific option symbol. (0, 0.0) if flat."""
    try:
        r = client.openposition(
            strategy=STRATEGY_NAME, symbol=symbol,
            exchange=OPTION_EXCHANGE, product=PRODUCT,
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
    for key in ("average_price", "averageprice", "avg_price", "avgprice", "buyprice"):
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


def warn_existing_positions(state: State) -> None:
    for sym in (state.ce_symbol, state.pe_symbol):
        if not sym:
            continue
        qty, avg = _broker_position(sym)
        if qty != 0:
            print(
                f"  !! WARNING: existing position in {sym}: qty={qty} avg={avg:.2f}.\n"
                f"     This script does NOT auto-manage pre-existing option positions.\n"
                f"     Flatten manually before relying on this script's exits."
            )


# ---------- sizing + signal ----------

def compute_lots(premium: float) -> int:
    if premium <= 0 or LOT_SIZE <= 0 or SL_PCT <= 0:
        return 0
    risk_per_lot = premium * SL_PCT * LOT_SIZE
    if risk_per_lot <= 0:
        return 0
    return max(0, int(math.floor(CAPITAL_RISK_PER_TRADE / risk_per_lot)))


def decide_entry(df: pd.DataFrame, state: State,
                 ce_oi_rising: bool, pe_oi_rising: bool):
    if state.side is not None:
        return None
    if not past_warmup() or past_squareoff():
        return None
    if state.trade_count >= MAX_TRADES_PER_DAY:
        return None
    if time.time() - state.last_exit_ts < COOLDOWN_SECONDS:
        return None
    if len(df) < max(EMA_SLOW, 2) + 1:
        return None

    close = df["close"].astype(float)
    vw = session_vwap(df)
    ef = ema(close, EMA_FAST)
    es = ema(close, EMA_SLOW)
    i = len(df) - 1
    prev_diff = ef.iloc[i - 1] - es.iloc[i - 1]
    cur_diff = ef.iloc[i] - es.iloc[i]
    cross_up = prev_diff <= 0 and cur_diff > 0
    cross_dn = prev_diff >= 0 and cur_diff < 0

    c = float(close.iloc[i])
    v = float(vw.iloc[i])

    if (ALLOW_CE and cross_up
            and c > v * (1 + BREAKOUT_BUFFER_PCT)
            and ce_oi_rising):
        return "CE", state.ce_symbol, f"ema_up vwap_ok ce_oi_rising"
    if (ALLOW_PE and cross_dn
            and c < v * (1 - BREAKOUT_BUFFER_PCT)
            and pe_oi_rising):
        return "PE", state.pe_symbol, f"ema_dn vwap_ok pe_oi_rising"
    return None


# ---------- position open / close ----------

def enter(state: State, side: str, symbol: str, reason: str,
          premium_hint: float = 0.0) -> None:
    premium = premium_hint if premium_hint > 0 else get_option_ltp(symbol)
    if premium <= 0:
        print(f"  !! no premium for {symbol}; skip entry")
        return
    lots = compute_lots(premium)
    if lots <= 0:
        print(
            f"  !! lots=0 for {symbol} premium={premium:.2f} "
            f"(risk_per_lot={premium*SL_PCT*LOT_SIZE:.2f} > capital_risk={CAPITAL_RISK_PER_TRADE})"
        )
        return
    qty = lots * LOT_SIZE
    stop = premium * (1 - SL_PCT)
    target = premium * (1 + TARGET_PCT)
    print(
        f"[{now_ist():%H:%M:%S}] SIGNAL {side} {symbol} ({reason})  "
        f"premium={premium:.2f} lots={lots} qty={qty} "
        f"stop={stop:.2f} target={target:.2f}"
    )
    if not place_buy(symbol, qty, reason):
        return
    state.on_enter(side, symbol, qty, premium, stop, target)
    if USE_PROTECTIVE_SL:
        oid = place_protective_sl(symbol, qty, stop)
        if oid:
            state.protective_order_id = oid
        else:
            print("  !! WARNING: protective SL placement failed - tick-level stop only")


def exit_position(state: State, reason: str) -> None:
    if state.side is None or state.option_symbol is None:
        return
    sym = state.option_symbol
    if state.protective_order_id:
        cancel_order(state.protective_order_id)
        state.protective_order_id = None

    # Broker SL may have already filled at the same level the tick is firing on.
    qty, _ = _broker_position(sym)
    if qty == 0:
        print(
            f"[{now_ist():%H:%M:%S}] broker already flat on {sym} ({reason}); "
            f"protective SL likely filled - cleaning state."
        )
        state.on_exit()
        return

    for attempt in range(1, 4):
        if place_sell(sym, state.qty, reason):
            state.on_exit()
            return
        print(f"  !! flatten attempt {attempt}/3 failed; retrying in 1s")
        time.sleep(1)

    print(
        f"  !! CRITICAL: failed to flatten {sym} after 3 attempts. "
        f"Broker still has qty={qty}. Will retry on next event - "
        f"MANUAL INTERVENTION RECOMMENDED."
    )


# ---------- tick handler ----------

def make_tick_handler(bus: TickBus, state: State):
    def on_tick(msg: dict) -> None:
        try:
            data = msg.get("data") or {}
            symbol = (msg.get("symbol")
                      or data.get("symbol")
                      or "")
            ts_ms = int(data.get("timestamp") or int(time.time() * 1000))
            price = float(data.get("ltp") or 0.0)
            if price <= 0:
                return

            with bus.lock:
                bus.last_tick_ts_ms = ts_ms

                # Index ticks drive the bar-close clock.
                is_index = (symbol == INDEX_SYMBOL) or (not symbol)
                if is_index:
                    bus.last_index_price = price
                    bucket = ts_ms // INTERVAL_MS
                    if bus.last_bucket is None:
                        bus.last_bucket = bucket
                    elif bucket != bus.last_bucket:
                        bus.last_bucket = bucket
                        bus.bar_close_event.set()

                # Option ticks drive SL/target only on the ACTIVE position's option.
                if (state.side is not None
                        and state.option_symbol
                        and symbol == state.option_symbol):
                    if state.current_stop and price <= state.current_stop:
                        bus.pending_exit_reason = "stop_premium"
                        bus.bar_close_event.set()
                    elif state.current_target and price >= state.current_target:
                        bus.pending_exit_reason = "target_premium"
                        bus.bar_close_event.set()
        except Exception as e:
            print(f"  !! tick handler error: {e}")

    return on_tick


# ---------- WS lifecycle ----------

def _connect(bus: TickBus, state: State) -> bool:
    try:
        if not client.connect():
            print("  !! ws authenticate failed")
            return False
    except Exception as e:
        print(f"  !! ws connect error: {e}")
        return False
    return True


def subscribe_index(bus: TickBus, state: State) -> bool:
    try:
        client.subscribe_ltp(
            [{"exchange": INDEX_EXCHANGE, "symbol": INDEX_SYMBOL}],
            on_data_received=make_tick_handler(bus, state),
        )
        print(f"[{now_ist():%H:%M:%S}] ws subscribed {INDEX_EXCHANGE}:{INDEX_SYMBOL} (LTP)")
        return True
    except Exception as e:
        print(f"  !! subscribe index error: {e}")
        return False


def subscribe_options(bus: TickBus, state: State) -> None:
    syms = [s for s in (state.ce_symbol, state.pe_symbol)
            if s and s not in state.subscribed_options]
    if not syms:
        return
    try:
        client.subscribe_ltp(
            [{"exchange": OPTION_EXCHANGE, "symbol": s} for s in syms],
            on_data_received=make_tick_handler(bus, state),
        )
        for s in syms:
            state.subscribed_options.add(s)
        print(f"[{now_ist():%H:%M:%S}] ws subscribed options: {syms}")
    except Exception as e:
        print(f"  !! subscribe options error: {e}")


def ensure_ws(bus: TickBus, state: State) -> None:
    if getattr(client, "connected", False) and getattr(client, "authenticated", False):
        return
    print(f"[{now_ist():%H:%M:%S}] reconnecting ws ...")
    for _ in range(3):
        if _connect(bus, state):
            subscribe_index(bus, state)
            # Re-subscribe to known options after reconnect.
            previously = list(state.subscribed_options)
            state.subscribed_options.clear()
            state.ce_symbol_was = state.ce_symbol  # noqa
            for s in previously:
                state.subscribed_options.discard(s)
            if previously:
                try:
                    client.subscribe_ltp(
                        [{"exchange": OPTION_EXCHANGE, "symbol": s} for s in previously],
                        on_data_received=make_tick_handler(bus, state),
                    )
                    state.subscribed_options.update(previously)
                except Exception as e:
                    print(f"  !! re-subscribe options failed: {e}")
            return
        time.sleep(2)


# ---------- setup (Phase 1) ----------

def lock_atm(state: State) -> bool:
    if not state.expiry:
        state.expiry = _next_expiry_code()

    snap = fetch_option_snapshot(state.expiry)
    if snap is None or snap.atm_strike <= 0:
        print("  !! optionchain() unavailable; ATM not locked")
        return False

    state.atm_strike = snap.atm_strike
    # Prefer broker-echoed symbols; fall back to canonical builder if missing.
    state.ce_symbol = snap.ce_symbol or build_option_symbol(snap.atm_strike, "CE", state.expiry)
    state.pe_symbol = snap.pe_symbol or build_option_symbol(snap.atm_strike, "PE", state.expiry)
    state.last_ce_oi = snap.ce_oi
    state.last_pe_oi = snap.pe_oi
    state.atm_locked = True
    print(
        f"[startup] spot={snap.spot:.2f}  ATM={state.atm_strike}  expiry={state.expiry}\n"
        f"          CE={state.ce_symbol}  LTP={snap.ce_ltp:.2f}  OI={snap.ce_oi:.0f}\n"
        f"          PE={state.pe_symbol}  LTP={snap.pe_ltp:.2f}  OI={snap.pe_oi:.0f}"
    )
    return True


# ---------- main cycle (Phase 3 + Phase 5) ----------

def refresh_oi_flags(state: State) -> tuple[bool, bool, OptionSnapshot | None]:
    """Pulls one optionchain snapshot, computes OI-rising flags, returns the
    snapshot so callers can reuse LTP for entry premium without another quote.
    """
    if not state.atm_locked:
        return False, False, None
    snap = fetch_option_snapshot(state.expiry, locked_strike=state.atm_strike)
    if snap is None:
        return False, False, None
    ce_rising = bool(state.last_ce_oi > 0 and snap.ce_oi > state.last_ce_oi)
    pe_rising = bool(state.last_pe_oi > 0 and snap.pe_oi > state.last_pe_oi)
    print(
        f"[{now_ist():%H:%M:%S}] "
        f"ce LTP={snap.ce_ltp:.2f} OI={snap.ce_oi:.0f} (prev={state.last_ce_oi:.0f}, rising={ce_rising})  "
        f"pe LTP={snap.pe_ltp:.2f} OI={snap.pe_oi:.0f} (prev={state.last_pe_oi:.0f}, rising={pe_rising})"
    )
    state.last_ce_oi = snap.ce_oi
    state.last_pe_oi = snap.pe_oi
    return ce_rising, pe_rising, snap


def run_bar_close_cycle(bus: TickBus, state: State) -> None:
    try:
        df = fetch_index_candles()
    except Exception as e:
        print(f"  !! history fetch failed: {e}")
        return
    if df.empty:
        return

    ce_rising, pe_rising, snap = refresh_oi_flags(state)

    if state.side is None and snap is not None:
        sig = decide_entry(df, state, ce_rising, pe_rising)
        if sig:
            side, symbol, reason = sig
            premium_hint = snap.ce_ltp if side == "CE" else snap.pe_ltp
            enter(state, side, symbol, reason, premium_hint=premium_hint)


def drain_pending_exit(bus: TickBus, state: State) -> None:
    with bus.lock:
        reason = bus.pending_exit_reason
        bus.pending_exit_reason = None
    if reason and state.side is not None:
        exit_position(state, reason)


# ---------- main ----------

def main() -> None:
    state = State()
    bus = TickBus()
    state.expiry = _next_expiry_code()
    state.reset_daily(today_str())

    print(
        f"Starting {STRATEGY_NAME} (WS) on {INDEX_EXCHANGE}:{INDEX_SYMBOL} [{INTERVAL}]\n"
        f"  expiry={state.expiry} (broker-derived) option_root={OPTION_ROOT} "
        f"option_exch={OPTION_EXCHANGE} strike_step={STRIKE_STEP} lot_size={LOT_SIZE}\n"
        f"  EMA={EMA_FAST}/{EMA_SLOW}  vwap_buffer={BREAKOUT_BUFFER_PCT*100:.3f}%\n"
        f"  SL={SL_PCT*100:.0f}% target={TARGET_PCT*100:.0f}% capital_risk=Rs{CAPITAL_RISK_PER_TRADE:.0f}\n"
        f"  warmup_until={WARMUP_UNTIL}  square_off={SQUARE_OFF_HHMM}  shutdown={SHUTDOWN_HHMM}  IST\n"
        f"  cooldown={COOLDOWN_SECONDS}s  max_trades={MAX_TRADES_PER_DAY}  "
        f"protective_sl={USE_PROTECTIVE_SL}  watchdog={TICK_WATCHDOG}s"
    )

    if not _connect(bus, state):
        print("  !! initial ws connect failed; continuing with timer-driven refresh only")
    subscribe_index(bus, state)

    # Phase 1: lock ATM (one optionchain call seeds strike + symbols + OI baseline).
    if lock_atm(state):
        subscribe_options(bus, state)
        warn_existing_positions(state)
    else:
        print("  !! ATM lock failed; will retry on first bar close")

    try:
        while True:
            state.reset_daily(today_str())

            # Phase 5 (hard time stop) + Phase 6 (shutdown)
            if past_squareoff() and state.side is not None:
                exit_position(state, "time_stop")
            if past_shutdown():
                if state.side is not None:
                    exit_position(state, "shutdown")
                trades_msg = f"trades_today={state.trade_count}"
                print(f"[{now_ist():%H:%M:%S}] past shutdown; {trades_msg}; stopping.")
                break

            triggered = bus.bar_close_event.wait(timeout=TICK_WATCHDOG)
            bus.bar_close_event.clear()

            drain_pending_exit(bus, state)

            if triggered:
                time.sleep(BAR_CLOSE_SETTLE)

            # If ATM still not locked (e.g. optionchain was unavailable), retry now.
            if not state.atm_locked and lock_atm(state):
                subscribe_options(bus, state)
                warn_existing_positions(state)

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
