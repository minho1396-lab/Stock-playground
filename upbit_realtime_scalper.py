"""24/7 Hybrid Real-Time WebSocket Crypto Scalper for Upbit KRW markets.

Architecture:
  - Fast Exit Track (1s loop): monitors live Upbit WebSocket ticker/orderbook prices
    for instant stop-loss, take-profit, 4-stage trailing ratchet, and time-stop exits.
  - Hybrid Entry Track (2s loop): combines closed 1-minute candles (EMA9/21, VWAP,
    RSI7, StochF, ADX, 15m MTF bias) with live WebSocket orderbook imbalance and
    30-second aggressive trade strength (체결강도).
  - GPT Astra makes every entry and discretionary exit decision. Gemini/local regime
    analysis is advisory; hard stop-losses execute immediately to contain risk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
import pandas as pd

from ai_decider import (
    AIDecision,
    DEFAULT_REGIME_CACHE_PATH,
    SCALP_AI_MODE_PER_TRADE,
    SCALP_AI_MODE_REGIME_CACHE,
    evaluate_crypto_regime,
    evaluate_gpt_exit_candidate_sync,
    evaluate_trade_candidate,
    evaluate_trade_candidate_sync,
    load_cached_crypto_regime,
    resolve_regime_cache_minutes,
    resolve_scalp_ai_mode,
)
from paper_trader import MAX_HOLDINGS
from trade_logging import record_trade_event
from upbit_paper_trader import (
    BUY_FEE_RATE,
    DEFAULT_DATA_PATH,
    INITIAL_CAPITAL,
    KRW_BTC,
    KST,
    SCALP_MAX_SPREAD_PCT,
    SELL_FEE_RATE,
    STABLECOIN_TICKERS,
    UpbitPublicAPI,
    _account_lock,
    _account_start_date,
    _add_scalp_indicators,
    _close_position,
    _save_account,
    _scalp_btc_regime_ok,
    _scalp_circuit_breaker_active,
    closed_minute_candles,
    load_account,
)

LOGGER = logging.getLogger(__name__)

UPBIT_WS_URL = "wss://api.upbit.com/websocket/v1"
DEFAULT_REALTIME_STATUS_PATH = Path(__file__).resolve().parent / "data" / "upbit_realtime_status.json"

HYBRID_ENTRY_BAR_MINUTES = 1
HYBRID_MIN_1M_ATR_PCT = 0.24  # Must clearly clear Upbit 0.10% fee + spread friction
HYBRID_MAX_HOLD_MINUTES = 90
HYBRID_REENTRY_COOLDOWN_SECONDS = 900  # 15m per-ticker cooldown (prevents ping-pong churn)
HYBRID_GLOBAL_ENTRY_SPACING_SECONDS = 180  # Min 3m between ANY new buys (blocks correlated batch buys)
HYBRID_MAX_ENTRIES_PER_HOUR = 3  # Hard hourly cap to prevent fee-bleeding overtrading
HYBRID_MAX_HOLDINGS = 3  # Concentrated top-3 slots instead of 5 correlated coins
HYBRID_MAX_ENTRIES_PER_CYCLE = 1
HYBRID_TRADE_WINDOW_SECONDS = 30.0
HYBRID_MIN_ENTRY_SCORE = 74  # High-conviction setups only
HYBRID_MAX_SPREAD_PCT = 0.18  # Tighter spread ceiling for low-slippage execution
HYBRID_ROUND_TRIP_FEE_PCT = (BUY_FEE_RATE + SELL_FEE_RATE) * 100.0  # 0.10%
HYBRID_MIN_TARGET_FEE_MULTIPLE = 6.0  # Expected TP% must be >= 6x (fee + spread)
HYBRID_MIN_TARGET_PCT = 1.60  # Minimum +1.60% target so net profit easily beats fees


def _env_float(name: str, default: float, *, minimum: float = 0.1) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(float(raw)))
    except ValueError:
        return default


@dataclass(frozen=True)
class RealtimeScalpConfig:
    exit_tick_interval_sec: float = 1.0
    entry_eval_interval_sec: float = 2.0
    candle_refresh_interval_sec: float = 60.0
    universe_refresh_interval_sec: float = 300.0
    heartbeat_interval_sec: float = 5.0
    regime_cache_minutes: int = 20
    ai_mode: str = SCALP_AI_MODE_REGIME_CACHE
    top_market_limit: int = 20
    entry_bar_minutes: int = HYBRID_ENTRY_BAR_MINUTES
    max_hold_minutes: int = HYBRID_MAX_HOLD_MINUTES
    reentry_cooldown_seconds: int = HYBRID_REENTRY_COOLDOWN_SECONDS
    global_entry_spacing_seconds: int = HYBRID_GLOBAL_ENTRY_SPACING_SECONDS
    max_entries_per_hour: int = HYBRID_MAX_ENTRIES_PER_HOUR
    max_holdings: int = HYBRID_MAX_HOLDINGS
    max_entries_per_cycle: int = HYBRID_MAX_ENTRIES_PER_CYCLE
    min_entry_score: int = HYBRID_MIN_ENTRY_SCORE
    max_spread_pct: float = HYBRID_MAX_SPREAD_PCT
    min_1m_atr_pct: float = HYBRID_MIN_1M_ATR_PCT
    data_path: Path = DEFAULT_DATA_PATH
    status_path: Path = DEFAULT_REALTIME_STATUS_PATH
    regime_cache_path: Path = DEFAULT_REGIME_CACHE_PATH

    @classmethod
    def from_environment(
        cls,
        *,
        data_path: str | Path = DEFAULT_DATA_PATH,
        status_path: str | Path = DEFAULT_REALTIME_STATUS_PATH,
        regime_cache_path: str | Path = DEFAULT_REGIME_CACHE_PATH,
        ai_mode_override: str | None = None,
    ) -> "RealtimeScalpConfig":
        return cls(
            exit_tick_interval_sec=_env_float("UPBIT_SCALP_EXIT_INTERVAL_SEC", 1.0, minimum=0.5),
            entry_eval_interval_sec=_env_float("UPBIT_SCALP_ENTRY_INTERVAL_SEC", 2.0, minimum=1.0),
            candle_refresh_interval_sec=_env_float("UPBIT_SCALP_CANDLE_REFRESH_SEC", 60.0, minimum=15.0),
            universe_refresh_interval_sec=_env_float("UPBIT_SCALP_UNIVERSE_REFRESH_SEC", 300.0, minimum=60.0),
            heartbeat_interval_sec=_env_float("UPBIT_SCALP_HEARTBEAT_SEC", 5.0, minimum=2.0),
            regime_cache_minutes=resolve_regime_cache_minutes(),
            ai_mode=resolve_scalp_ai_mode(ai_mode_override),
            top_market_limit=_env_int("UPBIT_SCALP_TOP_MARKETS", 20, minimum=5),
            entry_bar_minutes=_env_int("UPBIT_SCALP_BAR_MINUTES", HYBRID_ENTRY_BAR_MINUTES, minimum=1),
            max_hold_minutes=_env_int("UPBIT_SCALP_MAX_HOLD_MINUTES", HYBRID_MAX_HOLD_MINUTES, minimum=10),
            reentry_cooldown_seconds=_env_int("UPBIT_SCALP_COOLDOWN_SECONDS", HYBRID_REENTRY_COOLDOWN_SECONDS, minimum=60),
            global_entry_spacing_seconds=_env_int("UPBIT_SCALP_GLOBAL_SPACING_SECONDS", HYBRID_GLOBAL_ENTRY_SPACING_SECONDS, minimum=30),
            max_entries_per_hour=_env_int("UPBIT_SCALP_MAX_ENTRIES_PER_HOUR", HYBRID_MAX_ENTRIES_PER_HOUR, minimum=1),
            max_holdings=_env_int("UPBIT_SCALP_MAX_HOLDINGS", HYBRID_MAX_HOLDINGS, minimum=1),
            max_entries_per_cycle=_env_int("UPBIT_SCALP_MAX_ENTRIES_PER_CYCLE", HYBRID_MAX_ENTRIES_PER_CYCLE, minimum=1),
            min_entry_score=_env_int("UPBIT_SCALP_MIN_SCORE", HYBRID_MIN_ENTRY_SCORE, minimum=50),
            max_spread_pct=_env_float("UPBIT_SCALP_MAX_SPREAD_PCT", HYBRID_MAX_SPREAD_PCT, minimum=0.05),
            min_1m_atr_pct=_env_float("UPBIT_SCALP_MIN_1M_ATR_PCT", HYBRID_MIN_1M_ATR_PCT, minimum=0.10),
            data_path=Path(data_path),
            status_path=Path(status_path),
            regime_cache_path=Path(regime_cache_path),
        )


@dataclass
class TickerLiveState:
    ticker: str
    trade_price: float = 0.0
    best_bid: float = 0.0
    best_ask: float = 0.0
    spread_pct: float | None = None
    bid_depth_5: float = 0.0
    ask_depth_5: float = 0.0
    orderbook_imbalance: float | None = None
    turnover_24h: float = 0.0
    signed_change_pct: float = 0.0
    last_tick_ts: float = 0.0
    recent_trades: deque[tuple[float, float, bool]] = field(default_factory=deque)

    def prune_trades(self, now_epoch: float, window_sec: float = HYBRID_TRADE_WINDOW_SECONDS) -> None:
        cutoff = now_epoch - window_sec
        while self.recent_trades and self.recent_trades[0][0] < cutoff:
            self.recent_trades.popleft()

    def buy_pressure_stats(
        self,
        now_epoch: float | None = None,
        window_sec: float = HYBRID_TRADE_WINDOW_SECONDS,
    ) -> tuple[float | None, float | None, int, float]:
        """Return (buy_ratio_0_1, trade_strength_pct, count, total_krw) over rolling 30s window."""
        now_t = time.time() if now_epoch is None else float(now_epoch)
        self.prune_trades(now_t, window_sec=window_sec)
        if not self.recent_trades:
            return None, None, 0, 0.0
        buy_krw = sum(v for _, v, is_buy in self.recent_trades if is_buy)
        sell_krw = sum(v for _, v, is_buy in self.recent_trades if not is_buy)
        total_krw = buy_krw + sell_krw
        if total_krw <= 0:
            return None, None, len(self.recent_trades), 0.0
        buy_ratio = buy_krw / total_krw
        if sell_krw <= 0:
            strength_pct = 500.0 if buy_krw > 0 else 100.0
        else:
            strength_pct = min(500.0, (buy_krw / sell_krw) * 100.0)
        return round(buy_ratio, 4), round(strength_pct, 1), len(self.recent_trades), round(total_krw, 2)

    @property
    def executable_sell_price(self) -> float:
        """Conservative market-sell reference price (best_bid when fresh, else trade_price)."""
        if self.best_bid > 0:
            return self.best_bid
        return self.trade_price

    @property
    def executable_buy_price(self) -> float:
        """Conservative market-buy reference price (best_ask when fresh, else trade_price)."""
        if self.best_ask > 0:
            return self.best_ask
        return self.trade_price


class LiveMarketStore:
    """In-memory live ticker, orderbook, and rolling trade store fed by Upbit WebSocket."""

    def __init__(self) -> None:
        self.states: dict[str, TickerLiveState] = {}
        self.ticks_received: int = 0
        self.last_message_ts: float = 0.0

    def get_or_create(self, ticker: str) -> TickerLiveState:
        key = str(ticker).upper()
        state = self.states.get(key)
        if state is None:
            state = TickerLiveState(ticker=key)
            self.states[key] = state
        return state

    def get(self, ticker: str) -> TickerLiveState | None:
        return self.states.get(str(ticker).upper())

    def ingest_ws_message(
        self,
        payload: dict[str, Any],
        *,
        now_epoch: float | None = None,
    ) -> TickerLiveState | None:
        """Parse one Upbit WebSocket message (ticker / orderbook / trade)."""
        if not isinstance(payload, dict):
            return None
        msg_type = str(payload.get("type") or payload.get("ty") or "").lower()
        code = str(payload.get("code") or payload.get("cd") or "").upper()
        if not code or not msg_type:
            return None

        now_t = time.time() if now_epoch is None else float(now_epoch)
        state = self.get_or_create(code)
        self.ticks_received += 1
        self.last_message_ts = now_t
        state.last_tick_ts = now_t

        if msg_type == "ticker":
            tp = float(payload.get("trade_price") or payload.get("tp") or 0.0)
            if tp > 0 and math.isfinite(tp):
                state.trade_price = tp
            atp24 = payload.get("acc_trade_price_24h", payload.get("atp24h"))
            if atp24 is not None:
                try:
                    val = float(atp24)
                    if math.isfinite(val) and val >= 0:
                        state.turnover_24h = val
                except (TypeError, ValueError):
                    pass
            scr = payload.get("signed_change_rate", payload.get("scr"))
            if scr is not None:
                try:
                    state.signed_change_pct = round(float(scr) * 100.0, 4)
                except (TypeError, ValueError):
                    pass

        elif msg_type == "orderbook":
            units = payload.get("orderbook_units") or payload.get("obu") or []
            if isinstance(units, list) and units:
                top = units[0] if isinstance(units[0], dict) else {}
                ask0 = float(top.get("ask_price") or top.get("ap") or 0.0)
                bid0 = float(top.get("bid_price") or top.get("bp") or 0.0)
                if ask0 > 0 and bid0 > 0 and ask0 >= bid0:
                    state.best_ask = ask0
                    state.best_bid = bid0
                    state.spread_pct = round((ask0 - bid0) / bid0 * 100.0, 4)
                    if state.trade_price <= 0:
                        state.trade_price = (ask0 + bid0) / 2.0
                bid_depth = 0.0
                ask_depth = 0.0
                for u in units[:5]:
                    if not isinstance(u, dict):
                        continue
                    ap = float(u.get("ask_price") or u.get("ap") or 0.0)
                    bp = float(u.get("bid_price") or u.get("bp") or 0.0)
                    asize = float(u.get("ask_size") or u.get("as") or 0.0)
                    bsize = float(u.get("bid_size") or u.get("bs") or 0.0)
                    if ap > 0 and asize > 0:
                        ask_depth += ap * asize
                    if bp > 0 and bsize > 0:
                        bid_depth += bp * bsize
                state.bid_depth_5 = round(bid_depth, 2)
                state.ask_depth_5 = round(ask_depth, 2)
                if ask_depth > 0 and bid_depth > 0:
                    state.orderbook_imbalance = round(bid_depth / ask_depth, 3)

        elif msg_type == "trade":
            tp = float(payload.get("trade_price") or payload.get("tp") or 0.0)
            tv = float(payload.get("trade_volume") or payload.get("tv") or 0.0)
            ab = str(payload.get("ask_bid") or payload.get("ab") or "").upper()
            if tp > 0 and math.isfinite(tp):
                state.trade_price = tp
            if tp > 0 and tv > 0 and ab in {"BID", "ASK"}:
                state.recent_trades.append((now_t, tp * tv, ab == "BID"))
                state.prune_trades(now_t)

        return state


# ---------------------------------------------------------------------------
# Persisted AI Mode & Daemon Heartbeat Helpers (shared with app.py)
# ---------------------------------------------------------------------------
def get_effective_scalp_ai_mode(
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    env_override: str | None = None,
) -> str:
    """Astra must approve each entry; cached market regime is an advisory only."""
    return resolve_scalp_ai_mode()


def set_scalp_ai_mode(
    mode: str,
    data_path: str | Path = DEFAULT_DATA_PATH,
) -> str:
    """Compatibility setter; per-trade Astra approval is mandatory for every mode."""
    normalized = resolve_scalp_ai_mode(mode)
    path = Path(data_path)
    with _account_lock(path):
        account = load_account(path, persist_migration=False)
        account["scalp_ai_mode"] = normalized
        _save_account(account, path)
    return normalized


def save_realtime_status(
    payload: dict[str, Any],
    status_path: str | Path = DEFAULT_REALTIME_STATUS_PATH,
) -> None:
    path = Path(status_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            json.dump(payload, tf, ensure_ascii=False, indent=2)
            tf.write("\n")
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        LOGGER.debug("실시간 데몬 상태 저장 실패: %s", exc)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_realtime_status(
    status_path: str | Path = DEFAULT_REALTIME_STATUS_PATH,
    *,
    max_stale_seconds: float = 35.0,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Load real-time daemon heartbeat status and compute whether daemon is currently live."""
    path = Path(status_path)
    default_resp = {
        "is_live": False,
        "running": False,
        "ws_connected": False,
        "watched_count": 0,
        "ticks_received": 0,
        "last_tick_at": "",
        "heartbeat_at": "",
        "ai_mode": get_effective_scalp_ai_mode(),
        "regime": None,
        "stale_seconds": None,
    }
    if not path.exists():
        return default_resp
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_resp
    except (OSError, json.JSONDecodeError):
        return default_resp
    now_epoch = time.time() if now_ts is None else float(now_ts)
    hb_epoch = float(data.get("heartbeat_epoch") or 0.0)
    stale_sec = max(0.0, now_epoch - hb_epoch) if hb_epoch > 0 else 9999.0
    is_live = bool(data.get("running") and stale_sec <= max_stale_seconds)
    merged = {**default_resp, **data}
    merged["is_live"] = is_live
    merged["stale_seconds"] = round(stale_sec, 1)
    return merged


# ---------------------------------------------------------------------------
# Hybrid 1m + Orderbook/Trade-Strength Entry & 1s Real-Time Exit Evaluators
# ---------------------------------------------------------------------------
def compute_15m_mtf_bias(frame_1m: pd.DataFrame) -> tuple[bool, str]:
    """Derive 15-minute higher-timeframe trend bias directly from 1m candles (0 extra HTTP calls)."""
    if not isinstance(frame_1m.index, pd.DatetimeIndex) or len(frame_1m) < 60:
        return True, "15m 중립"
    try:
        c15 = pd.to_numeric(frame_1m["close"], errors="coerce").resample("15min").last().dropna()
        if len(c15) < 6:
            return True, "15m 중립"
        ema5 = float(c15.ewm(span=5, adjust=False).mean().iloc[-1])
        ema12 = float(c15.ewm(span=12, adjust=False).mean().iloc[-1])
        last_c = float(c15.iloc[-1])
        if last_c >= ema12 and ema5 >= ema12 * 0.998:
            return True, "15m 상승정렬"
        if last_c >= ema12 * 0.994:
            return True, "15m 지지권"
        return False, "15m 약세역행"
    except Exception:
        return True, "15m 중립"


def _hybrid_btc_regime_ok(btc_1m: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
    """Compute fast intraday BTC guard and summary metrics from 1-minute BTC candles."""
    metrics: dict[str, Any] = {
        "btc_price": 0.0,
        "btc_change_15m_pct": 0.0,
        "btc_rsi7": 50.0,
        "btc_above_ema20": True,
    }
    if btc_1m is None or len(btc_1m) < 25:
        return True, metrics
    closes = pd.to_numeric(btc_1m["close"], errors="coerce").dropna()
    if len(closes) < 25:
        return True, metrics
    last_c = float(closes.iloc[-1])
    prev_15 = float(closes.iloc[-16]) if len(closes) >= 16 else float(closes.iloc[0])
    change_15m = (last_c / max(prev_15, 1e-9) - 1.0) * 100.0
    ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
    delta = closes.diff()
    ag = delta.clip(lower=0.0).ewm(alpha=1 / 7, min_periods=7, adjust=False).mean()
    al = (-delta.clip(upper=0.0)).ewm(alpha=1 / 7, min_periods=7, adjust=False).mean()
    rs = float(ag.iloc[-1]) / max(float(al.iloc[-1]), 1e-9)
    rsi7 = 100.0 - 100.0 / (1.0 + rs)

    metrics.update(
        {
            "btc_price": last_c,
            "btc_change_15m_pct": round(change_15m, 3),
            "btc_rsi7": round(rsi7, 1),
            "btc_above_ema20": bool(last_c >= ema20),
        }
    )
    # Block new scalps during sharp intraday BTC selloffs (-1.5% in 15 minutes)
    if change_15m <= -1.5:
        return False, metrics
    ok = bool(last_c >= ema20 * 0.994 or rsi7 >= 35.0)
    return ok, metrics


def find_hybrid_scalp_candidate(
    ticker: str,
    name: str,
    frame_1m: pd.DataFrame,
    live_state: TickerLiveState | None,
    *,
    btc_regime_ok: bool,
    turnover_24h: float = 0.0,
    min_score: int = HYBRID_MIN_ENTRY_SCORE,
    max_spread_pct: float = HYBRID_MAX_SPREAD_PCT,
    min_atr_pct: float = HYBRID_MIN_1M_ATR_PCT,
    now_epoch: float | None = None,
) -> dict[str, Any] | None:
    """Evaluate a 1-minute candle + live orderbook/trade-strength hybrid scalping entry."""
    ticker_u = str(ticker).upper()
    if not btc_regime_ok or frame_1m is None or len(frame_1m) < 40 or ticker_u in STABLECOIN_TICKERS:
        return None

    spread_pct = live_state.spread_pct if live_state is not None else None
    if spread_pct is not None and spread_pct > max_spread_pct:
        return None

    df = _add_scalp_indicators(frame_1m)
    cur = df.iloc[-1]
    prev = df.iloc[-2]
    needed = [
        cur["ema9"],
        cur["ema21"],
        cur["vwap20"],
        cur["rsi7"],
        prev["rsi7"],
        cur["atr14"],
        cur["vol_ma20_prev"],
    ]
    if not np.isfinite(np.asarray(needed, dtype=float)).all():
        return None

    bar_close = float(cur["close"])
    open_p = float(cur["open"])
    high_p = float(cur["high"])
    low_p = float(cur["low"])
    atr = float(cur["atr14"])
    vol_ma = float(cur["vol_ma20_prev"])
    if bar_close <= 0 or atr <= 0 or vol_ma <= 0:
        return None

    # Low-volatility sleep filter: 1m ATR must clearly exceed fee + spread friction
    atr_pct = (atr / bar_close) * 100.0
    min_atr_needed = max(min_atr_pct, (spread_pct or 0.05) + 0.15)
    if atr_pct < min_atr_needed:
        return None

    live_buy_price = (
        live_state.executable_buy_price
        if (live_state is not None and live_state.executable_buy_price > 0)
        else bar_close
    )
    # Require live price to confirm strength (not dumping below last 1m close, nor chasing +1.2% vertical spike)
    if live_buy_price < bar_close * 0.9985 or live_buy_price > bar_close * 1.012:
        return None

    imbalance = live_state.orderbook_imbalance if live_state is not None else None
    buy_ratio, trade_strength, trade_cnt, trade_krw_30s = (
        live_state.buy_pressure_stats(now_epoch=now_epoch)
        if live_state is not None
        else (None, None, 0, 0.0)
    )
    # Hard live orderflow guard: never buy into a live dump wall
    if (imbalance is not None and imbalance < 0.70) and (buy_ratio is not None and buy_ratio < 0.42):
        return None

    bar_range = max(high_p - low_p, 1e-9)
    close_pos = (bar_close - low_p) / bar_range
    if bar_close <= open_p or close_pos < 0.48:
        return None

    rsi7 = float(cur["rsi7"])
    prev_rsi7 = float(prev["rsi7"])
    if rsi7 > 76.0:
        return None

    mtf_ok, mtf_label = compute_15m_mtf_bias(frame_1m)
    is_oversold_snap = bool(prev_rsi7 <= 35.0 and rsi7 > prev_rsi7 + 2.0)
    if not mtf_ok and not is_oversold_snap:
        return None

    rvol = float(cur["volume"]) / vol_ma
    ema9 = float(cur["ema9"])
    ema21 = float(cur["ema21"])
    vwap20 = float(cur["vwap20"])
    adx14 = float(cur["adx14"]) if np.isfinite(cur["adx14"]) else 20.0
    stoch_k = float(cur["stoch_k"]) if np.isfinite(cur["stoch_k"]) else 50.0
    stoch_d = float(cur["stoch_d"]) if np.isfinite(cur["stoch_d"]) else 50.0
    prev_k = float(prev["stoch_k"]) if np.isfinite(prev["stoch_k"]) else stoch_k
    prev_d = float(prev["stoch_d"]) if np.isfinite(prev["stoch_d"]) else stoch_d

    score = 0
    tags: list[str] = []

    # 1. 1m Micro-Trend & 15m MTF alignment (24 pts)
    if ema9 > ema21 and bar_close >= ema9:
        score += 12
        tags.append("1m EMA9>21")
    elif bar_close > ema9 and float(prev["close"]) <= float(prev["ema9"]):
        score += 10
        tags.append("1m EMA9전환")
    elif bar_close >= ema21:
        score += 6
    if bar_close >= vwap20 * 0.9985:
        score += 7
        tags.append("VWAP안착")
    if mtf_ok:
        score += 5

    # 2. Fast RSI(7) & StochFast momentum (22 pts)
    if is_oversold_snap:
        score += 15
        tags.append(f"과매도반등(RSI7 {rsi7:.0f})")
    elif 42.0 <= rsi7 <= 68.0 and rsi7 > prev_rsi7:
        score += 12
    elif rsi7 > prev_rsi7:
        score += 7
    if prev_k <= prev_d and stoch_k > stoch_d and stoch_k <= 82.0:
        score += 7
        tags.append("StochF골든")
    elif stoch_k > stoch_d and 25.0 <= stoch_k <= 82.0:
        score += 4

    # 3. 1m Volume RVOL & ADX trend energy (22 pts)
    if rvol >= 1.8:
        score += 14
        tags.append(f"거래량 {rvol:.1f}x")
    elif rvol >= 1.3:
        score += 10
    elif rvol >= 1.1:
        score += 6
    if adx14 >= 22.0:
        score += 8
    elif adx14 >= 16.0:
        score += 5
    elif adx14 < 12.0:
        score = max(0, score - 5)

    # 4. Real-Time Orderbook Imbalance & 30s Trade Strength (32 pts — Hybrid core)
    orderflow_confirmed = False
    if imbalance is not None:
        if imbalance >= 1.35:
            score += 12
            tags.append(f"호가매수우위 {imbalance:.2f}x")
            orderflow_confirmed = True
        elif imbalance >= 1.12:
            score += 8
            tags.append(f"호가강세 {imbalance:.2f}x")
            orderflow_confirmed = True
        elif imbalance >= 0.95:
            score += 4
    if buy_ratio is not None and trade_cnt >= 2:
        if buy_ratio >= 0.62:
            score += 12
            tags.append(f"체결강도 {trade_strength:.0f}%")
            orderflow_confirmed = True
        elif buy_ratio >= 0.54:
            score += 8
            tags.append(f"체결강도 {trade_strength:.0f}%")
            orderflow_confirmed = True
        elif buy_ratio >= 0.48:
            score += 4
    if live_buy_price > high_p * 0.9995:
        score += 5
        tags.append("실시간고점돌파")
    if spread_pct is not None and spread_pct <= 0.08:
        score += 3

    # Require either live orderflow confirmation or strong 1m RVOL surge
    if not orderflow_confirmed and rvol < 1.35:
        return None
    if score < min_score:
        return None

    # Fee-aware noise-resistant brackets: SL -1.0%..-2.0%, TP +1.8%..+4.2%, R:R >= 1.8:1
    raw_sl = max(atr * 2.5, live_buy_price * 0.010)
    sl_dist = min(raw_sl, live_buy_price * 0.020)
    raw_tp = max(atr * 4.5, sl_dist * 1.8, live_buy_price * 0.018)
    tp_dist = min(raw_tp, live_buy_price * 0.042)
    stop_price = live_buy_price - sl_dist
    target_price = live_buy_price + tp_dist
    if not (0 < stop_price < live_buy_price < target_price):
        return None

    # Hard Fee-to-Target guard: expected profit must clear round-trip fee+spread by >= 6x and >= +1.6%
    est_round_trip_cost_pct = HYBRID_ROUND_TRIP_FEE_PCT + max(float(spread_pct or 0.05), 0.05)
    tp_pct = (tp_dist / live_buy_price) * 100.0
    if tp_pct < max(HYBRID_MIN_TARGET_PCT, est_round_trip_cost_pct * HYBRID_MIN_TARGET_FEE_MULTIPLE):
        return None

    return {
        "ticker": ticker_u,
        "name": name,
        "current_price": live_buy_price,
        "bar_close": bar_close,
        "rsi14": rsi7,
        "change_pct": (live_buy_price / max(float(prev["close"]), 1e-9) - 1.0) * 100.0,
        "stop_price": stop_price,
        "target_price": target_price,
        "turnover_24h": float(live_state.turnover_24h if (live_state and live_state.turnover_24h > 0) else turnover_24h),
        "tv_score": int(min(100, score)),
        "tv_tags": ", ".join(tags[:4]) or "1m 하이브리드 스캘핑",
        "scalp_rvol": round(rvol, 2),
        "spread_pct": spread_pct,
        "est_round_trip_cost_pct": round(est_round_trip_cost_pct, 4),
        "fee_cover_multiple": round(tp_pct / max(est_round_trip_cost_pct, 1e-6), 2),
        "orderbook_imbalance": imbalance,
        "buy_pressure_ratio": buy_ratio,
        "trade_strength_pct": trade_strength,
        "trade_krw_30s": trade_krw_30s,
        "mtf_bias": mtf_label,
        "adx14": round(adx14, 1),
        "mode": "scalp_hybrid",
    }


def evaluate_realtime_tick_exit(
    position: dict[str, Any],
    live_price: float,
    *,
    now_ts: datetime,
    frame_1m: pd.DataFrame | None = None,
    max_hold_minutes: int = HYBRID_MAX_HOLD_MINUTES,
) -> tuple[bool, str, str, float | None, float]:
    """Evaluate 1-second real-time exit + 4-stage trailing ratchet on a live tick.

    Returns ``(should_exit, side_label, detail_reason, updated_stop_or_none, updated_peak_price)``.
    """
    buy_p = float(position["buy_price"])
    stop_p = float(position["stop_price"])
    target_p = float(position["target_price"])
    prev_peak = float(position.get("peak_price") or buy_p)
    peak_p = max(prev_peak, buy_p, float(live_price))

    if buy_p <= 0 or live_price <= 0 or not math.isfinite(live_price):
        return False, "", "", None, peak_p

    pnl_pct = (live_price / buy_p - 1.0) * 100.0
    best_pct = (peak_p / buy_p - 1.0) * 100.0

    # 4-stage fee-aware real-time trailing stop ratchet (locks net profit after 0.10% fee + spread!)
    effective_stop = stop_p
    if best_pct >= 4.0:
        effective_stop = max(effective_stop, buy_p * 1.030, peak_p * 0.994)
    elif best_pct >= 2.8:
        effective_stop = max(effective_stop, buy_p * 1.019, peak_p * 0.9935)
    elif best_pct >= 1.8:
        effective_stop = max(effective_stop, buy_p * 1.010, peak_p * 0.9935)
    elif best_pct >= 1.2:
        effective_stop = max(effective_stop, buy_p * 1.0045)
    updated_stop = round(effective_stop, 8) if effective_stop > stop_p * 1.0001 else None

    # 1. Instant Stop-Loss / Trailing Profit Stop
    if live_price <= effective_stop:
        is_profit_stop = live_price >= buy_p * 1.002
        side_lbl = "목표익절" if is_profit_stop else "손절"
        reason = (
            f"⚡ 실시간 1초 트레일링 익절 ({pnl_pct:+.2f}% · 고점 {best_pct:+.2f}%)"
            if is_profit_stop
            else f"⚡ 실시간 1초 칼손절 ({pnl_pct:+.2f}%)"
        )
        return True, side_lbl, reason, updated_stop, peak_p

    # 2. Instant Target Take-Profit
    if live_price >= target_p:
        return True, "목표익절", f"⚡ 실시간 1초 목표익절 ({pnl_pct:+.2f}%)", updated_stop, peak_p

    # 3. Real-time Time-Stop (90m for hybrid, 240m for legacy 15m positions)
    pos_mode = str(position.get("mode") or "")
    effective_hold_limit = max_hold_minutes if pos_mode == "scalp_hybrid" else max(max_hold_minutes, 240)
    entry_iso = str(position.get("entry_ts") or "")
    if entry_iso:
        try:
            entry_dt = datetime.fromisoformat(entry_iso)
            if entry_dt.tzinfo is None:
                entry_dt = entry_dt.replace(tzinfo=KST)
            held_min = (now_ts - entry_dt).total_seconds() / 60.0
            if held_min >= effective_hold_limit:
                return (
                    True,
                    "시그널 매도",
                    f"⚡ 실시간 시간청산 ({int(held_min)}분 경과 · {pnl_pct:+.2f}%)",
                    updated_stop,
                    peak_p,
                )
        except ValueError:
            pass

    # 4. High-conviction overbought take-profit ONLY when net gain comfortably beats fees (+1.6%+)
    # (Premature -0.40% EMA9/VWAP micro-dip dumping removed to prevent fee-bleeding stop-outs on noise)
    if frame_1m is not None and len(frame_1m) >= 25:
        try:
            df = _add_scalp_indicators(frame_1m)
            cur = df.iloc[-1]
            rsi7 = float(cur["rsi7"]) if np.isfinite(cur["rsi7"]) else 50.0
            if rsi7 >= 85.0 and pnl_pct >= 1.60:
                return (
                    True,
                    "목표익절",
                    f"⚡ 실시간 과열 익절 (1m RSI7 {rsi7:.0f} · {pnl_pct:+.2f}%)",
                    updated_stop,
                    peak_p,
                )
        except Exception:
            pass

    return False, "", "", updated_stop, peak_p


def _recently_exited_seconds(
    account: dict[str, Any],
    ticker: str,
    now_ts: datetime,
    cooldown_seconds: int = HYBRID_REENTRY_COOLDOWN_SECONDS,
) -> bool:
    for event in reversed(account.get("trade_logs", [])[-40:]):
        if event.get("ticker") != ticker:
            continue
        if event.get("side") not in {"손절", "목표익절", "시그널 매도"}:
            continue
        ts_raw = str(event.get("timestamp") or "")
        try:
            ev_dt = datetime.fromisoformat(ts_raw)
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=KST)
            if (now_ts - ev_dt).total_seconds() < cooldown_seconds:
                return True
        except ValueError:
            continue
        break
    return False


def process_realtime_exits(
    live_store: LiveMarketStore,
    frames_1m: dict[str, pd.DataFrame],
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    now_ts: datetime | None = None,
    broker_executor: Any | None = None,
    max_hold_minutes: int = HYBRID_MAX_HOLD_MINUTES,
    flush_mark_to_market: bool = False,
) -> list[dict[str, Any]]:
    """Run one fast (1-second) exit & trailing-stop sweep across all open Upbit holdings."""
    now = now_ts or datetime.now(KST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    else:
        now = now.astimezone(KST)

    path = Path(data_path)
    # Fast lock-free pre-check when nothing is held
    account_peek = load_account(path, persist_migration=False)
    if not account_peek.get("holdings"):
        return []

    date_key = now.strftime("%Y%m%d")
    tick_id = now.strftime("%Y%m%d_%H%M%S")
    closed_events: list[dict[str, Any]] = []

    with _account_lock(path):
        account = load_account(path, persist_migration=False)
        holdings = account.get("holdings", {})
        if not holdings:
            return []

        dirty = False
        for ticker, position in list(holdings.items()):
            state = live_store.get(ticker)
            if state is None or state.executable_sell_price <= 0:
                continue
            live_price = state.executable_sell_price
            should_exit, side_lbl, reason, new_stop, new_peak = evaluate_realtime_tick_exit(
                position,
                live_price,
                now_ts=now,
                frame_1m=frames_1m.get(ticker),
                max_hold_minutes=max_hold_minutes,
            )
            if new_peak > float(position.get("peak_price") or 0.0) * 1.0001:
                position["peak_price"] = round(new_peak, 8)
                dirty = True
            if new_stop is not None:
                position["stop_price"] = new_stop
                dirty = True

            hard_stop_exit = should_exit and side_lbl == "손절"
            if should_exit and not hard_stop_exit:
                now_epoch = now.timestamp()
                next_review = float(position.get("gpt_exit_review_after") or 0.0)
                if now_epoch < next_review:
                    should_exit = False
                else:
                    exit_check = evaluate_gpt_exit_candidate_sync(
                        market="UPBIT", symbol=ticker,
                        name=str(position.get("name", ticker)), price=live_price,
                        buy_price=float(position["buy_price"]), exit_signal=reason,
                        tv_score=position.get("tv_score"), ohlcv=frames_1m.get(ticker),
                        caller_source="UPBIT_REALTIME_EXIT",
                    )
                    position["gpt_exit_review_after"] = now_epoch + 120.0
                    account.setdefault("ai_decisions", []).append({
                        "timestamp": now.isoformat(timespec="seconds"),
                        "ticker": ticker, "name": str(position.get("name", ticker)),
                        "action": "SELL", "approved": exit_check.approved,
                        "score": exit_check.score, "reason": exit_check.reason,
                        "model": exit_check.model,
                        "gpt_shadow": (exit_check.details or {}).get("gpt_shadow"),
                        "exit_signal": reason,
                    })
                    account["ai_decisions"] = account["ai_decisions"][-100:]
                    dirty = True
                    should_exit = exit_check.approved
                    if not should_exit:
                        LOGGER.info("업비트 Astra가 재량 청산 보류(%s): %s", ticker, exit_check.reason)

            if should_exit:
                closed_info = _close_position(
                    account,
                    ticker,
                    position,
                    date_key,
                    live_price,
                    side_lbl,
                    detail_reason=reason,
                )
                closed_events.append(closed_info)
                dirty = True
                if broker_executor is not None:
                    b_rec = broker_executor(
                        market="UPBIT",
                        symbol=ticker,
                        name=closed_info["name"],
                        side="SELL",
                        price=closed_info["price"],
                        quantity=closed_info["shares"],
                        source="UPBIT_SCALP_BOT",
                        signal_reason=closed_info["reason"],
                        idempotency_key=f"UPBIT_RT:{tick_id}:{ticker}:SELL",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]
            elif flush_mark_to_market and abs(live_price - float(position.get("current_price") or 0.0)) > 0:
                position["current_price"] = live_price
                dirty = True

        if dirty:
            # Refresh circuit breaker state immediately if a loss exit just occurred
            if closed_events:
                _scalp_circuit_breaker_active(account, now)
            equity = float(account["cash"]) + sum(
                float(pos["current_price"]) * float(pos["shares"])
                for pos in account["holdings"].values()
            )
            snapshot = {
                "date": date_key,
                "equity": round(equity, 2),
                "return_pct": round((equity / float(account["initial_capital"]) - 1.0) * 100.0, 4),
            }
            if account["history"] and account["history"][-1].get("date") == date_key:
                account["history"][-1] = snapshot
            else:
                account["history"].append(snapshot)
            account["last_updated_date"] = date_key
            account["last_scalp_bar"] = now.isoformat(timespec="seconds")
            account["active_strategy_mode"] = "scalp"
            _save_account(account, path)

    return closed_events


def _recent_entry_pacing_blocked(
    account: dict[str, Any],
    now_ts: datetime,
    *,
    global_spacing_seconds: int = HYBRID_GLOBAL_ENTRY_SPACING_SECONDS,
    max_entries_per_hour: int = HYBRID_MAX_ENTRIES_PER_HOUR,
) -> tuple[bool, str]:
    """Block fee-bleeding overtrading via global buy spacing and rolling hourly cap."""
    hourly_buys = 0
    for event in reversed(account.get("trade_logs", [])[-80:]):
        if event.get("side") != "매수":
            continue
        ts_raw = str(event.get("timestamp") or "")
        if not ts_raw:
            continue
        try:
            ev_dt = datetime.fromisoformat(ts_raw)
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=KST)
            else:
                ev_dt = ev_dt.astimezone(KST)
        except ValueError:
            continue
        age_sec = (now_ts - ev_dt).total_seconds()
        if age_sec < 0:
            continue
        if global_spacing_seconds > 0 and age_sec < global_spacing_seconds:
            return True, f"전역 진입 간격 대기 ({int(global_spacing_seconds - age_sec)}초 남음)"
        if age_sec <= 3600.0:
            hourly_buys += 1
        else:
            break
    if max_entries_per_hour > 0 and hourly_buys >= max_entries_per_hour:
        return True, f"시간당 매수 상한 도달 ({hourly_buys}/{max_entries_per_hour}회)"
    return False, ""


def process_realtime_entries(
    candidates: list[dict[str, Any]],
    frames_1m: dict[str, pd.DataFrame],
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    now_ts: datetime | None = None,
    ai_mode: str | None = None,
    cached_regime: AIDecision | None = None,
    ai_evaluator: Callable[..., AIDecision] | None = None,
    broker_executor: Any | None = None,
    reentry_cooldown_seconds: int = HYBRID_REENTRY_COOLDOWN_SECONDS,
    global_entry_spacing_seconds: int = HYBRID_GLOBAL_ENTRY_SPACING_SECONDS,
    max_entries_per_hour: int = HYBRID_MAX_ENTRIES_PER_HOUR,
    max_holdings: int = HYBRID_MAX_HOLDINGS,
    max_entries_per_cycle: int = HYBRID_MAX_ENTRIES_PER_CYCLE,
) -> list[dict[str, Any]]:
    """Apply hybrid entries only after Astra's per-candidate final approval."""
    if not candidates:
        return []
    now = now_ts or datetime.now(KST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    else:
        now = now.astimezone(KST)

    path = Path(data_path)
    # Cached Gemini/local regime is evidence only; Astra owns each candidate's final entry ruling.

    date_key = now.strftime("%Y%m%d")
    tick_id = now.strftime("%Y%m%d_%H%M%S")
    entries: list[dict[str, Any]] = []
    effective_max_holdings = max(1, min(int(max_holdings), MAX_HOLDINGS))

    with _account_lock(path):
        account = load_account(path, persist_migration=False)
        if now.date() < _account_start_date(account):
            return []
        if len(account.get("holdings", {})) >= effective_max_holdings:
            return []

        circuit_on, circuit_msg = _scalp_circuit_breaker_active(account, now)
        if circuit_on:
            now_mono = time.monotonic()
            last_log = getattr(process_realtime_entries, "_last_circuit_log_at", 0.0)
            if now_mono - last_log >= 300.0:
                LOGGER.warning("업비트 하이브리드 %s", circuit_msg)
                setattr(process_realtime_entries, "_last_circuit_log_at", now_mono)
            return []
        setattr(process_realtime_entries, "_last_circuit_log_at", 0.0)
        account.pop("scalp_circuit_until", None)

        paced, pace_reason = _recent_entry_pacing_blocked(
            account,
            now,
            global_spacing_seconds=global_entry_spacing_seconds,
            max_entries_per_hour=max_entries_per_hour,
        )
        if paced:
            now_mono = time.monotonic()
            last_pace_log = getattr(process_realtime_entries, "_last_pace_log_at", 0.0)
            if now_mono - last_pace_log >= 180.0:
                LOGGER.info("업비트 하이브리드 과매매/수수료 방어 보류: %s", pace_reason)
                setattr(process_realtime_entries, "_last_pace_log_at", now_mono)
            return []

        dirty = False
        for candidate in candidates:
            if len(account["holdings"]) >= effective_max_holdings or len(entries) >= max_entries_per_cycle:
                break
            ticker = str(candidate["ticker"]).upper()
            if ticker in account["holdings"]:
                continue
            if _recently_exited_seconds(account, ticker, now, cooldown_seconds=reentry_cooldown_seconds):
                continue

            entry_price = float(candidate["current_price"])
            stop_price = float(candidate["stop_price"])
            target_price = float(candidate["target_price"])
            if not all(
                math.isfinite(v) and v > 0 for v in (entry_price, stop_price, target_price)
            ) or not (stop_price < entry_price < target_price):
                continue

            slots_left = effective_max_holdings - len(account["holdings"])
            per_slot_cap = INITIAL_CAPITAL * min(0.32, 1.0 / max(effective_max_holdings, 1))
            allocation = min(float(account["cash"]) / max(slots_left, 1), per_slot_cap)
            quantity = math.floor(allocation / (entry_price * (1 + BUY_FEE_RATE)) * 100_000_000) / 100_000_000
            if quantity <= 0:
                continue
            gross_cost = entry_price * quantity
            buy_fee = gross_cost * BUY_FEE_RATE
            if gross_cost + buy_fee > allocation + 1e-8:
                quantity = math.floor(
                    (allocation / (entry_price * (1 + BUY_FEE_RATE)) - 1e-8) * 100_000_000
                ) / 100_000_000
                gross_cost = entry_price * quantity
                buy_fee = gross_cost * BUY_FEE_RATE
            if quantity <= 0 or gross_cost < 5_000:
                continue

            name = str(candidate.get("name", ticker))
            tv_score = candidate.get("tv_score")
            tv_tags = str(candidate.get("tv_tags", "") or "").strip()

            ai_score_rec: int | None = None
            ai_reason_rec: str = ""
            gpt_shadow_rec: dict[str, Any] | None = None
            regime_context = (
                f"BTC/시장 Gemini·로컬 장세 자문: {cached_regime.reason} "
                f"(score={cached_regime.score}, model={cached_regime.model})"
                if cached_regime is not None and not cached_regime.skipped
                else "Gemini/로컬 장세 캐시 없음"
            )
            ai_kwargs: dict[str, Any] = {
                "market": "UPBIT",
                "action": "BUY",
                "symbol": ticker,
                "name": name,
                "price": entry_price,
                "stop_price": stop_price,
                "target_price": target_price,
                "tv_score": int(tv_score) if tv_score is not None else None,
                "extra_context": f"1m 하이브리드 실시간 스캘핑 · {tv_tags}; {regime_context}",
                "caller_source": "UPBIT_REALTIME_SCALPER",
                "deep_analysis": True,
            }
            if ai_evaluator is None:
                ai_kwargs["ohlcv"] = frames_1m.get(ticker)
                ai_kwargs["allow_local_fallback"] = True
            ai_check = (ai_evaluator or evaluate_trade_candidate_sync)(**ai_kwargs)
            if not ai_check.skipped:
                account.setdefault("ai_decisions", []).append(
                    {
                        "timestamp": now.isoformat(timespec="seconds"),
                        "ticker": ticker,
                        "name": name,
                        "action": "BUY",
                        "approved": ai_check.approved,
                        "score": ai_check.score,
                        "reason": f"[Astra 최종판정] {ai_check.reason}",
                        "model": ai_check.model,
                        "gpt_shadow": (ai_check.details or {}).get("gpt_shadow"),
                        "gemini_advisory": (ai_check.details or {}).get("gemini_advisory"),
                        "entry_price": entry_price,
                        "stop_price": stop_price,
                        "target_price": target_price,
                    }
                )
                account["ai_decisions"] = account["ai_decisions"][-100:]
                dirty = True
                if not ai_check.approved:
                    LOGGER.info("하이브리드 Astra 최종 거절(%s): %s", ticker, ai_check.reason)
                    continue
                ai_score_rec = ai_check.score
                ai_reason_rec = ai_check.reason
                gpt_shadow_rec = (ai_check.details or {}).get("gpt_shadow")
            else:
                LOGGER.warning("Astra 판정이 생략되어 실시간 코인 신규 진입을 보류합니다: %s", ticker)
                continue

            account["cash"] = round(float(account["cash"]) - gross_cost - buy_fee, 2)
            holding_record: dict[str, Any] = {
                "ticker": ticker,
                "name": name,
                "buy_date": date_key,
                "entry_ts": now.isoformat(timespec="seconds"),
                "buy_price": entry_price,
                "peak_price": entry_price,
                "shares": quantity,
                "buy_fee": round(buy_fee, 2),
                "stop_price": round(stop_price, 8),
                "target_price": round(target_price, 8),
                "current_price": entry_price,
                "mode": "scalp_hybrid",
            }
            if tv_score is not None:
                holding_record["tv_score"] = int(tv_score)
            if tv_tags:
                holding_record["tv_tags"] = tv_tags
            if ai_score_rec is not None:
                holding_record["ai_score"] = ai_score_rec
                holding_record["ai_reason"] = ai_reason_rec
            if gpt_shadow_rec is not None:
                holding_record["gpt_shadow"] = gpt_shadow_rec
                holding_record["learning_id"] = f"UPBIT:{ticker}:{date_key}:{entry_price:.8f}"
            account["holdings"][ticker] = holding_record
            dirty = True

            reason_parts = ["⚡ 하이브리드 1m+호가 진입"]
            if tv_score is not None and tv_tags:
                reason_parts.append(f"{int(tv_score)}점 ({tv_tags})")
            if ai_score_rec is not None:
                reason_parts.append(f"AI {ai_score_rec}점 ({ai_reason_rec})")
            entry_reason = " · ".join(reason_parts)

            record_trade_event(
                account,
                side="매수",
                ticker=ticker,
                name=name,
                price=entry_price,
                quantity=quantity,
                fee_tax=buy_fee,
                reason=entry_reason,
                event_time=now,
            )
            entry_summary = {
                "ticker": ticker,
                "name": name,
                "price": entry_price,
                "shares": quantity,
                "reason": entry_reason,
                "ai_mode": resolve_scalp_ai_mode(ai_mode),
            }
            entries.append(entry_summary)

            if broker_executor is not None:
                b_rec = broker_executor(
                    market="UPBIT",
                    symbol=ticker,
                    name=name,
                    side="BUY",
                    price=entry_price,
                    quantity=quantity,
                    krw_amount=gross_cost,
                    source="UPBIT_SCALP_BOT",
                    signal_reason=entry_reason,
                    idempotency_key=f"UPBIT_RT:{tick_id}:{ticker}:BUY",
                )
                account.setdefault("broker_orders", []).append(b_rec)
                account["broker_orders"] = account["broker_orders"][-100:]

        if dirty:
            equity = float(account["cash"]) + sum(
                float(pos["current_price"]) * float(pos["shares"])
                for pos in account["holdings"].values()
            )
            snapshot = {
                "date": date_key,
                "equity": round(equity, 2),
                "return_pct": round((equity / float(account["initial_capital"]) - 1.0) * 100.0, 4),
            }
            if account["history"] and account["history"][-1].get("date") == date_key:
                account["history"][-1] = snapshot
            else:
                account["history"].append(snapshot)
            account["last_updated_date"] = date_key
            account["last_scalp_bar"] = now.isoformat(timespec="seconds")
            account["active_strategy_mode"] = "scalp"
            _save_account(account, path)

    return entries


# ---------------------------------------------------------------------------
# 24/7 Async WebSocket Daemon
# ---------------------------------------------------------------------------
class UpbitRealtimeScalper:
    """24/7 WebSocket hybrid scalper with Astra final entry/exit review and immediate hard stops."""

    def __init__(
        self,
        config: RealtimeScalpConfig | None = None,
        *,
        api: UpbitPublicAPI | None = None,
        broker_executor: Any | None = None,
    ) -> None:
        self.config = config or RealtimeScalpConfig.from_environment()
        self.api = api or UpbitPublicAPI(delay_seconds=0.12)
        self.broker_executor = broker_executor
        self.store = LiveMarketStore()
        self.markets: list[dict[str, Any]] = []
        self.frames_1m: dict[str, pd.DataFrame] = {}
        self.btc_regime_ok: bool = True
        self.btc_metrics: dict[str, Any] = {}
        self.cached_regime: AIDecision | None = None
        self.ws_connected: bool = False
        self.exits_session: int = 0
        self.entries_session: int = 0
        self._stop_event = asyncio.Event()
        self._resubscribe_event = asyncio.Event()
        self._watched_codes: list[str] = []
        self._last_mtm_flush: float = 0.0

    def stop(self) -> None:
        self._stop_event.set()
        self._resubscribe_event.set()

    def _effective_ai_mode(self) -> str:
        return get_effective_scalp_ai_mode(self.config.data_path)

    def _collect_watched_codes(self) -> list[str]:
        codes: list[str] = [KRW_BTC]
        seen = {KRW_BTC}
        try:
            account = load_account(self.config.data_path, persist_migration=False)
            for held_t in account.get("holdings", {}):
                u = str(held_t).upper()
                if u not in seen:
                    codes.append(u)
                    seen.add(u)
        except Exception:
            pass
        for m in self.markets:
            u = str(m["ticker"]).upper()
            if u in STABLECOIN_TICKERS or u in seen:
                continue
            codes.append(u)
            seen.add(u)
        return codes

    def _refresh_universe_sync(self) -> list[dict[str, Any]]:
        raw = self.api.get_top_markets(limit=self.config.top_market_limit + 5)
        filtered = [m for m in raw if str(m["ticker"]).upper() not in STABLECOIN_TICKERS]
        return filtered[: self.config.top_market_limit]

    def _refresh_candles_sync(self, codes: list[str]) -> tuple[dict[str, pd.DataFrame], bool, dict[str, Any]]:
        now = datetime.now(KST)
        new_frames: dict[str, pd.DataFrame] = {}
        for code in codes:
            try:
                raw_df = self.api.get_minute_ohlcv(
                    code,
                    minutes=self.config.entry_bar_minutes,
                    count=180,
                )
                closed_df = closed_minute_candles(
                    raw_df,
                    minutes=self.config.entry_bar_minutes,
                    as_of=now,
                )
                if not closed_df.empty:
                    new_frames[code] = closed_df
            except Exception as exc:
                LOGGER.debug("1분봉 갱신 생략(%s): %s", code, exc)
        btc_ok, btc_metrics = _hybrid_btc_regime_ok(new_frames.get(KRW_BTC, pd.DataFrame()))
        return new_frames, btc_ok, btc_metrics

    async def refresh_market_data(self, *, refresh_universe: bool = False) -> None:
        if refresh_universe or not self.markets:
            try:
                self.markets = await asyncio.to_thread(self._refresh_universe_sync)
            except Exception as exc:
                LOGGER.warning("업비트 상위 마켓 목록 갱신 실패: %s", exc)
        codes = self._collect_watched_codes()
        if codes != self._watched_codes:
            self._watched_codes = codes
            self._resubscribe_event.set()
        try:
            frames, btc_ok, btc_metrics = await asyncio.to_thread(self._refresh_candles_sync, codes)
            if frames:
                self.frames_1m.update(frames)
                self.btc_regime_ok = btc_ok
                self.btc_metrics = btc_metrics
        except Exception as exc:
            LOGGER.warning("업비트 1분봉 갱신 실패: %s", exc)

    async def refresh_regime_cache(self, *, force: bool = False) -> AIDecision | None:
        """Refresh background Gemini crypto market regime cache (15-30m TTL)."""
        bullish_cnt = 0
        total_cnt = 0
        spreads: list[float] = []
        for code in self._watched_codes:
            if code == KRW_BTC:
                continue
            df = self.frames_1m.get(code)
            if df is not None and len(df) >= 20:
                total_cnt += 1
                closes = pd.to_numeric(df["close"], errors="coerce").dropna()
                if len(closes) >= 10:
                    ema9 = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
                    if float(closes.iloc[-1]) >= ema9:
                        bullish_cnt += 1
            st = self.store.get(code)
            if st is not None and st.spread_pct is not None:
                spreads.append(st.spread_pct)

        breadth_pct = (bullish_cnt / total_cnt * 100.0) if total_cnt else 50.0
        avg_spread = (sum(spreads) / len(spreads)) if spreads else 0.08
        btc_state = self.store.get(KRW_BTC)
        btc_price = (
            btc_state.trade_price
            if (btc_state and btc_state.trade_price > 0)
            else float(self.btc_metrics.get("btc_price") or 0.0)
        )
        decision = await evaluate_crypto_regime(
            btc_price=btc_price,
            btc_change_15m_pct=float(self.btc_metrics.get("btc_change_15m_pct") or 0.0),
            btc_rsi7=float(self.btc_metrics.get("btc_rsi7") or 50.0),
            btc_above_ema20=bool(self.btc_metrics.get("btc_above_ema20", True)),
            breadth_bullish_pct=breadth_pct,
            avg_spread_pct=avg_spread,
            btc_regime_ok=self.btc_regime_ok,
            ttl_minutes=self.config.regime_cache_minutes,
            force_refresh=force,
            cache_path=self.config.regime_cache_path,
        )
        self.cached_regime = decision
        return decision

    def _write_heartbeat(self, *, running: bool = True) -> None:
        now_epoch = time.time()
        now_iso = datetime.now(KST).isoformat(timespec="seconds")
        last_tick_iso = (
            datetime.fromtimestamp(self.store.last_message_ts, tz=KST).isoformat(timespec="seconds")
            if self.store.last_message_ts > 0
            else ""
        )
        regime_summary = None
        if self.cached_regime is not None:
            d = self.cached_regime.details or {}
            regime_summary = {
                "approved": self.cached_regime.approved,
                "regime": d.get("regime", "NEUTRAL"),
                "score": self.cached_regime.score,
                "reason": self.cached_regime.reason,
                "model": self.cached_regime.model,
                "updated_at": d.get("updated_at", ""),
                "ttl_minutes": d.get("ttl_minutes", self.config.regime_cache_minutes),
            }
        else:
            persisted = load_cached_crypto_regime(self.config.regime_cache_path, allow_expired=True)
            if persisted is not None:
                regime_summary = {
                    "approved": bool(persisted.get("approved", True)),
                    "regime": persisted.get("regime", "NEUTRAL"),
                    "score": persisted.get("score"),
                    "reason": persisted.get("reason", ""),
                    "model": persisted.get("model", ""),
                    "updated_at": persisted.get("updated_at", ""),
                    "ttl_minutes": persisted.get("ttl_minutes", self.config.regime_cache_minutes),
                }
        save_realtime_status(
            {
                "running": running,
                "ws_connected": self.ws_connected,
                "mode": "hybrid_1s_exit_1m_entry",
                "ai_mode": self._effective_ai_mode(),
                "exit_interval_sec": self.config.exit_tick_interval_sec,
                "entry_interval_sec": self.config.entry_eval_interval_sec,
                "watched_count": len(self._watched_codes),
                "watched_codes": self._watched_codes[:25],
                "ticks_received": self.store.ticks_received,
                "last_tick_at": last_tick_iso,
                "heartbeat_at": now_iso,
                "heartbeat_epoch": now_epoch,
                "btc_regime_ok": self.btc_regime_ok,
                "exits_session": self.exits_session,
                "entries_session": self.entries_session,
                "regime": regime_summary,
            },
            self.config.status_path,
        )

    async def _ws_reader_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop_event.is_set():
            codes = self._watched_codes or [KRW_BTC]
            self._resubscribe_event.clear()
            try:
                async with websockets.connect(
                    UPBIT_WS_URL,
                    ping_interval=30,
                    ping_timeout=15,
                    max_size=2**22,
                ) as ws:
                    subscribe_payload = [
                        {"ticket": f"minho-rt-{uuid.uuid4().hex[:8]}"},
                        {"type": "ticker", "codes": codes},
                        {"type": "orderbook", "codes": codes},
                        {"type": "trade", "codes": codes},
                        {"format": "DEFAULT"},
                    ]
                    await ws.send(json.dumps(subscribe_payload))
                    self.ws_connected = True
                    backoff = 1.0
                    LOGGER.info("업비트 WebSocket 연결 완료 (%d종목 실시간 구독)", len(codes))

                    while not self._stop_event.is_set():
                        if self._resubscribe_event.is_set():
                            break
                        try:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue
                        if isinstance(raw_msg, bytes):
                            raw_msg = raw_msg.decode("utf-8", errors="ignore")
                        try:
                            payload = json.loads(raw_msg)
                        except json.JSONDecodeError:
                            continue
                        self.store.ingest_ws_message(payload)
            except Exception as exc:
                self.ws_connected = False
                if self._stop_event.is_set():
                    break
                LOGGER.warning("업비트 WebSocket 재연결 대기(%.1fs): %s", backoff, exc)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(30.0, backoff * 2.0)
            finally:
                self.ws_connected = False

    async def _fast_exit_loop(self) -> None:
        from live_executor import execute_signal_order

        executor = self.broker_executor if self.broker_executor is not None else execute_signal_order
        while not self._stop_event.is_set():
            try:
                now_t = time.time()
                flush_mtm = (now_t - self._last_mtm_flush) >= 15.0
                closed = await asyncio.to_thread(
                    process_realtime_exits,
                    self.store,
                    self.frames_1m,
                    self.config.data_path,
                    now_ts=datetime.now(KST),
                    broker_executor=executor,
                    max_hold_minutes=self.config.max_hold_minutes,
                    flush_mark_to_market=flush_mtm,
                )
                if flush_mtm:
                    self._last_mtm_flush = now_t
                if closed:
                    self.exits_session += len(closed)
                    for item in closed:
                        LOGGER.info(
                            "⚡ 실시간 청산 완료: %s @ %.2f (%s)",
                            item["ticker"],
                            item["price"],
                            item["reason"],
                        )
            except Exception:
                LOGGER.exception("실시간 1초 청산 루프 오류")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.exit_tick_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def _entry_loop(self) -> None:
        from live_executor import execute_signal_order

        executor = self.broker_executor if self.broker_executor is not None else execute_signal_order
        while not self._stop_event.is_set():
            try:
                if self.markets and self.frames_1m and self.btc_regime_ok:
                    now_epoch = time.time()
                    cands: list[dict[str, Any]] = []
                    for m in self.markets:
                        ticker = str(m["ticker"]).upper()
                        df1 = self.frames_1m.get(ticker)
                        if df1 is None or df1.empty:
                            continue
                        cand = find_hybrid_scalp_candidate(
                            ticker=ticker,
                            name=str(m["name"]),
                            frame_1m=df1,
                            live_state=self.store.get(ticker),
                            btc_regime_ok=self.btc_regime_ok,
                            turnover_24h=float(m.get("turnover_24h", 0.0)),
                            min_score=self.config.min_entry_score,
                            max_spread_pct=self.config.max_spread_pct,
                            min_atr_pct=self.config.min_1m_atr_pct,
                            now_epoch=now_epoch,
                        )
                        if cand is not None:
                            cands.append(cand)
                    if cands:
                        cands.sort(
                            key=lambda item: (
                                item.get("tv_score", 0),
                                item.get("trade_strength_pct") or 0.0,
                                item.get("turnover_24h", 0.0),
                            ),
                            reverse=True,
                        )
                        entries = await asyncio.to_thread(
                            process_realtime_entries,
                            cands,
                            self.frames_1m,
                            self.config.data_path,
                            now_ts=datetime.now(KST),
                            ai_mode=self._effective_ai_mode(),
                            cached_regime=self.cached_regime,
                            broker_executor=executor,
                            reentry_cooldown_seconds=self.config.reentry_cooldown_seconds,
                            global_entry_spacing_seconds=self.config.global_entry_spacing_seconds,
                            max_entries_per_hour=self.config.max_entries_per_hour,
                            max_holdings=self.config.max_holdings,
                            max_entries_per_cycle=self.config.max_entries_per_cycle,
                        )
                        if entries:
                            self.entries_session += len(entries)
                            for e in entries:
                                LOGGER.info(
                                    "⚡ 실시간 진입 완료: %s @ %.2f [%s] (%s)",
                                    e["ticker"],
                                    e["price"],
                                    e["ai_mode"],
                                    e["reason"],
                                )
                            # Immediately subscribe to newly held ticker if needed
                            new_codes = self._collect_watched_codes()
                            if new_codes != self._watched_codes:
                                self._watched_codes = new_codes
                                self._resubscribe_event.set()
            except Exception:
                LOGGER.exception("실시간 하이브리드 진입 루프 오류")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.entry_eval_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def _background_refresh_loop(self) -> None:
        last_candle = time.time()
        last_universe = time.time()
        last_regime = 0.0
        while not self._stop_event.is_set():
            now_t = time.time()
            try:
                if (now_t - last_universe) >= self.config.universe_refresh_interval_sec:
                    await self.refresh_market_data(refresh_universe=True)
                    last_universe = now_t
                    last_candle = now_t
                elif (now_t - last_candle) >= self.config.candle_refresh_interval_sec:
                    await self.refresh_market_data(refresh_universe=False)
                    last_candle = now_t

                regime_ttl_sec = self.config.regime_cache_minutes * 60
                if self._effective_ai_mode() == SCALP_AI_MODE_REGIME_CACHE and (
                    self.cached_regime is None or (now_t - last_regime) >= regime_ttl_sec
                ):
                    await self.refresh_regime_cache(force=False)
                    last_regime = now_t
                self._write_heartbeat(running=True)
            except Exception:
                LOGGER.exception("백그라운드 시세·장세 갱신 루프 오류")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.heartbeat_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def run_forever(self, *, duration_seconds: float | None = None) -> dict[str, Any]:
        """Start all 4 concurrent loops until stopped or optional duration_seconds elapses."""
        LOGGER.info(
            "업비트 하이브리드 실시간 스캘퍼 시작: AI_MODE=%s, EXIT=%.1fs, ENTRY=%.1fs, REGIME_TTL=%dm",
            self._effective_ai_mode(),
            self.config.exit_tick_interval_sec,
            self.config.entry_eval_interval_sec,
            self.config.regime_cache_minutes,
        )
        await self.refresh_market_data(refresh_universe=True)
        if self._effective_ai_mode() == SCALP_AI_MODE_REGIME_CACHE:
            await self.refresh_regime_cache(force=False)
        self._write_heartbeat(running=True)

        tasks = [
            asyncio.create_task(self._ws_reader_loop(), name="upbit_ws_reader"),
            asyncio.create_task(self._fast_exit_loop(), name="upbit_fast_exit"),
            asyncio.create_task(self._entry_loop(), name="upbit_hybrid_entry"),
            asyncio.create_task(self._background_refresh_loop(), name="upbit_bg_refresh"),
        ]
        try:
            if duration_seconds is not None and duration_seconds > 0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=duration_seconds)
                except asyncio.TimeoutError:
                    self.stop()
            else:
                await self._stop_event.wait()
        finally:
            self.stop()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._write_heartbeat(running=False)
        return load_realtime_status(self.config.status_path)


def run_hybrid_once_sync(
    *,
    api: UpbitPublicAPI | None = None,
    data_path: str | Path = DEFAULT_DATA_PATH,
    status_path: str | Path = DEFAULT_REALTIME_STATUS_PATH,
    regime_cache_path: str | Path = DEFAULT_REGIME_CACHE_PATH,
    ai_mode: str | None = None,
    broker_executor: Any | None = None,
) -> dict[str, Any]:
    """Run one synchronous hybrid REST snapshot cycle (useful for manual UI button or CLI --once)."""
    from live_executor import execute_signal_order

    cfg = RealtimeScalpConfig.from_environment(
        data_path=data_path,
        status_path=status_path,
        regime_cache_path=regime_cache_path,
        ai_mode_override=ai_mode,
    )
    exchange = api or UpbitPublicAPI(delay_seconds=0.1)
    executor = broker_executor if broker_executor is not None else (execute_signal_order if api is None else None)
    scalper = UpbitRealtimeScalper(cfg, api=exchange, broker_executor=executor)

    async def _one_shot() -> dict[str, Any]:
        await scalper.refresh_market_data(refresh_universe=True)
        # Seed LiveMarketStore with one REST orderbook + latest 1m close snapshot
        spreads = exchange.get_orderbook_spreads(scalper._watched_codes)
        for code in scalper._watched_codes:
            st = scalper.store.get_or_create(code)
            df1 = scalper.frames_1m.get(code)
            if df1 is not None and not df1.empty:
                st.trade_price = float(df1["close"].iloc[-1])
                st.best_bid = st.trade_price
                st.best_ask = st.trade_price
            if code in spreads:
                st.spread_pct = spreads[code]

        eff_mode = resolve_scalp_ai_mode(ai_mode) if ai_mode is not None else get_effective_scalp_ai_mode(data_path)
        if eff_mode == SCALP_AI_MODE_REGIME_CACHE:
            await scalper.refresh_regime_cache(force=False)

        now = datetime.now(KST)
        exits = process_realtime_exits(
            scalper.store,
            scalper.frames_1m,
            data_path,
            now_ts=now,
            broker_executor=executor,
            max_hold_minutes=cfg.max_hold_minutes,
            flush_mark_to_market=True,
        )
        cands: list[dict[str, Any]] = []
        for m in scalper.markets:
            ticker = str(m["ticker"]).upper()
            df1 = scalper.frames_1m.get(ticker)
            if df1 is None or df1.empty:
                continue
            c = find_hybrid_scalp_candidate(
                ticker=ticker,
                name=str(m["name"]),
                frame_1m=df1,
                live_state=scalper.store.get(ticker),
                btc_regime_ok=scalper.btc_regime_ok,
                turnover_24h=float(m.get("turnover_24h", 0.0)),
                min_score=cfg.min_entry_score,
                max_spread_pct=cfg.max_spread_pct,
                min_atr_pct=cfg.min_1m_atr_pct,
            )
            if c is not None:
                cands.append(c)
        cands.sort(key=lambda x: (x.get("tv_score", 0), x.get("turnover_24h", 0.0)), reverse=True)
        entries = process_realtime_entries(
            cands,
            scalper.frames_1m,
            data_path,
            now_ts=now,
            ai_mode=eff_mode,
            cached_regime=scalper.cached_regime,
            broker_executor=executor,
            reentry_cooldown_seconds=cfg.reentry_cooldown_seconds,
            global_entry_spacing_seconds=cfg.global_entry_spacing_seconds,
            max_entries_per_hour=cfg.max_entries_per_hour,
            max_holdings=cfg.max_holdings,
            max_entries_per_cycle=cfg.max_entries_per_cycle,
        )
        return {
            "account": load_account(data_path),
            "exits": exits,
            "entries": entries,
            "candidates_found": len(cands),
            "ai_mode": eff_mode,
            "regime": scalper.cached_regime.details if scalper.cached_regime else None,
        }

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_one_shot())

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(_one_shot())).result()
