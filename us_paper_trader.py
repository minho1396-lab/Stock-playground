"""Public-data-only US stock paper trading bot for MinhoBot."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from astra_research import reprice_buy
from contextlib import contextmanager
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any, Generator
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ai_decider import bar_research, evaluate_gpt_exit_candidate_sync, evaluate_trade_candidate_sync
from paper_trader import MAX_HOLDINGS
from quant_ml_engine import predict_symbol_ml
from trade_logging import record_trade_event
from strategy_feedback import outcome_context
import swing_lab as lab
from tv_strategies import analyze_tv_strategies
from us_universe import (
    US_EXPANDED_UNIVERSE,
    US_INTRADAY_SCREEN_LIMIT,
    check_instrument_tradability,
    check_position_exposure_limits,
    classify_us_market_regime,
    get_instrument_meta,
    get_risk_profile,
    is_allowed_in_regime,
    is_inverse_etf,
    is_leveraged_bull_etf,
    select_intraday_screen_tickers,
)

INITIAL_CAPITAL = 10_000.0
START_DATE = date(2026, 1, 1)
BUY_FEE_RATE = 0.0007
SELL_FEE_RATE = 0.0007
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "us_paper.json"
SPY_TICKER = "SPY"
LOGGER = logging.getLogger(__name__)
NY_TZ = ZoneInfo("America/New_York")
US_MARKET_CLOSE = dt_time(16, 15)

# Expanded, deduplicated US universe: legacy 30 + APPS + Nasdaq-100 + ETFs + +2/+3 leveraged + -1/-2/-3 inverse (166 total)
US_UNIVERSE: tuple[tuple[str, str], ...] = US_EXPANDED_UNIVERSE


def new_account() -> dict[str, Any]:
    return {
        "initial_capital": INITIAL_CAPITAL,
        "currency": "USD",
        "start_date": START_DATE.isoformat(),
        "cash": INITIAL_CAPITAL,
        "holdings": {},
        "history": [],
        "closed_trades": [],
        "trade_logs": [],
        "last_updated_date": None,
    }


def load_account(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    path = Path(data_path)
    if not path.exists():
        return new_account()
    try:
        account = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"미국주식 가상계좌 파일을 읽지 못했습니다: {path}") from exc
    required = {
        "initial_capital",
        "cash",
        "holdings",
        "history",
        "closed_trades",
        "trade_logs",
        "last_updated_date",
    }
    if not isinstance(account, dict) or not required.issubset(account):
        raise RuntimeError(f"미국주식 가상계좌 파일 형식이 올바르지 않습니다: {path}")
    if (
        not isinstance(account["holdings"], dict)
        or not isinstance(account["history"], list)
        or not isinstance(account["closed_trades"], list)
        or not isinstance(account["trade_logs"], list)
    ):
        raise RuntimeError(f"미국주식 가상계좌 데이터 구조가 올바르지 않습니다: {path}")
    account.setdefault("currency", "USD")
    account.setdefault("start_date", START_DATE.isoformat())
    return account


def _account_start_date(account: dict[str, Any]) -> date:
    value = account.get("start_date", START_DATE.isoformat())
    try:
        if isinstance(value, str) and len(value) == 8:
            return datetime.strptime(value, "%Y%m%d").date()
        return date.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("미국주식 계좌 시작일 형식이 올바르지 않습니다.") from exc


def reset_account(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    path = Path(data_path)
    with _account_lock(path):
        account = new_account()
        _save_account(account, path)
        return account


def _save_account(account: dict[str, Any], data_path: Path) -> None:
    data_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=data_path.parent,
            prefix=f".{data_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            json.dump(account, temp_file, ensure_ascii=False, indent=2)
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, data_path)
    except OSError as exc:
        raise RuntimeError(f"미국주식 가상계좌 파일을 저장하지 못했습니다: {data_path}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@contextmanager
def _account_lock(data_path: Path) -> Generator[None, None, None]:
    lock_path = data_path.with_suffix(data_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            if lock_file.read(1) == b"":
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    cleaned = frame.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)
    rename_map = {str(col): str(col).strip().lower() for col in cleaned.columns}
    cleaned = cleaned.rename(columns=rename_map)
    required = ("open", "high", "low", "close", "volume")
    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        raise ValueError(f"미국주식 OHLCV 데이터에 열이 없습니다: {', '.join(missing)}")
    cleaned = cleaned.loc[:, list(required)].dropna()
    return cleaned


class USMarketDataAPI:
    """Kiwoom US daily prices, with an injectable offline downloader."""

    def __init__(self, downloader: Any | None = None) -> None:
        self.downloader = downloader

    def get_universe(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ticker, name in US_UNIVERSE:
            meta = get_instrument_meta(ticker)
            rows.append(
                {
                    "ticker": ticker,
                    "name": name,
                    "asset_type": meta.asset_type,
                    "leverage": meta.leverage,
                    "underlying_index": meta.underlying_index,
                    "underlying_symbol": meta.underlying_symbol,
                    "single_stock": meta.single_stock,
                    "risk_group": meta.risk_group,
                }
            )
        return rows

    def get_daily_ohlcv(self, ticker: str, period: str = "6mo") -> pd.DataFrame:
        downloader = self.downloader
        if downloader is None:
            from kiwoom_market import market
            frame = market().us_daily(ticker,period)
        else:
            frame = downloader(ticker, period=period)
        normalized = _normalize_ohlcv(frame)
        if normalized.empty:
            raise RuntimeError(f"{ticker} 미국주식 일봉 데이터가 비어 있습니다.")
        return normalized


def closed_us_daily_candles(
    frame: pd.DataFrame,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    result = frame.copy()
    index = pd.DatetimeIndex(pd.to_datetime(result.index))
    if index.tz is not None:
        index = index.tz_convert(NY_TZ).tz_localize(None)
    result.index = index
    now_ny = as_of or datetime.now(NY_TZ)
    if now_ny.tzinfo is None:
        now_ny = now_ny.replace(tzinfo=NY_TZ)
    else:
        now_ny = now_ny.astimezone(NY_TZ)
    today_ny = now_ny.date()
    market_closed_today = now_ny.time() >= US_MARKET_CLOSE
    mask = [
        (ts.date() < today_ny) or (ts.date() == today_ny and market_closed_today)
        for ts in index
    ]
    return result.loc[mask]


def _market_bullish(spy_frame: pd.DataFrame) -> bool:
    if len(spy_frame) < 20:
        raise RuntimeError("SPY 시장 필터에 필요한 확정 일봉 20개가 부족합니다.")
    closes = pd.to_numeric(spy_frame["close"], errors="raise")
    sma20 = closes.rolling(20, min_periods=20).mean().iloc[-1]
    return bool(closes.iloc[-1] > sma20)


def _market_bullish_mid_long(spy_frame: pd.DataFrame) -> bool:
    """Mid/long-term US bull regime: SPY above 50-day SMA (or 20-day SMA)."""
    if len(spy_frame) < 20:
        raise RuntimeError("SPY 시장 필터에 필요한 확정 일봉 20개가 부족합니다.")
    closes = pd.to_numeric(spy_frame["close"], errors="raise")
    last_c = float(closes.iloc[-1])
    sma20 = float(closes.rolling(20, min_periods=20).mean().iloc[-1])
    if len(closes) >= 50:
        sma50 = float(closes.rolling(50, min_periods=50).mean().iloc[-1])
        return bool(last_c > sma50 or last_c > sma20)
    return bool(last_c > sma20)


US_MID_LONG_MAX_STAGNANT_DAYS = 60  # Rotate stagnant US swings after ~60 calendar days (<+3%)
US_EARNINGS_AVOID_DAYS = 3  # Avoid entering US swings within ±3 calendar days of earnings
US_EARNINGS_TIMEOUT_SECONDS = 5.0


def _fetch_next_earnings_date_raw(ticker: str) -> date | None:
    """Uncapped inner yfinance next earnings date lookup."""
    try:
        import yfinance as yf

        cal = yf.Ticker(ticker).calendar
        raw_val: Any = None
        if isinstance(cal, dict):
            raw_val = cal.get("Earnings Date") or cal.get("earningsDate")
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                raw_val = cal.loc["Earnings Date"].iloc[0]
            elif "Earnings Date" in cal.columns:
                raw_val = cal["Earnings Date"].iloc[0]
        if isinstance(raw_val, (list, tuple)) and raw_val:
            raw_val = raw_val[0]
        if raw_val is None:
            return None
        if isinstance(raw_val, datetime):
            return raw_val.date()
        if isinstance(raw_val, date):
            return raw_val
        parsed = pd.to_datetime(raw_val, errors="coerce")
        if pd.isna(parsed):
            return None
        return parsed.date()
    except Exception:
        return None


def _fetch_next_earnings_date(ticker: str, *, timeout: float = US_EARNINGS_TIMEOUT_SECONDS) -> date | None:
    """Best-effort yfinance next earnings date lookup with a strict finite wall-clock timeout."""
    import threading

    result_box: list[date | None] = [None]
    done = threading.Event()

    def _worker() -> None:
        try:
            result_box[0] = _fetch_next_earnings_date_raw(ticker)
        finally:
            done.set()

    worker = threading.Thread(target=_worker, name=f"us-earnings-{ticker}", daemon=True)
    worker.start()
    if not done.wait(max(0.1, float(timeout))):
        LOGGER.warning("US earnings lookup timed out for %s after %.1fs (continuing)", ticker, timeout)
        return None
    return result_box[0]


def is_within_earnings_window(
    ticker: str,
    trade_date: date,
    *,
    window_days: int = US_EARNINGS_AVOID_DAYS,
    earnings_lookup: Any | None = None,
    timeout: float = US_EARNINGS_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Return (True, reason) if ticker's earnings date falls within ±window_days of trade_date."""
    import threading

    lookup_fn = earnings_lookup or _fetch_next_earnings_date
    earn_box: list[Any] = [None]
    done = threading.Event()

    def _run_lookup() -> None:
        try:
            earn_box[0] = lookup_fn(ticker)
        except Exception:
            earn_box[0] = None
        finally:
            done.set()

    if earnings_lookup is None:
        earn_dt = _fetch_next_earnings_date(ticker, timeout=timeout)
    else:
        t = threading.Thread(target=_run_lookup, daemon=True)
        t.start()
        if not done.wait(max(0.1, float(timeout))):
            LOGGER.warning("US custom earnings lookup timed out for %s after %.1fs", ticker, timeout)
            earn_dt = None
        else:
            earn_dt = earn_box[0]
    if earn_dt is None:
        return False, ""
    if isinstance(earn_dt, datetime):
        earn_dt = earn_dt.date()
    diff_days = (earn_dt - trade_date).days
    if -1 <= diff_days <= window_days:
        return True, f"실적발표 임박 회피 ({earn_dt.isoformat()}, D{diff_days:+d})"
    return False, ""


def evaluate_us_mid_long_exit(
    position: dict[str, Any],
    prices: dict[str, float],
    trade_date: date,
    frame: pd.DataFrame | None = None,
) -> tuple[bool, str, float | None]:
    """Mid/long-term US trend-following exit (Minervini SEPA + 50SMA + Chandelier ATR trailing).

    Ignores noisy short-term RSI blips so US mega-cap trends can run 2~8+ weeks.
    Returns (should_exit, reason_text, updated_stop_price).
    """
    buy_p = float(position["buy_price"])
    stop_p = float(position["stop_price"])
    close_p = float(prices["close"])
    high_p = float(prices["high"])
    if buy_p <= 0 or close_p <= 0:
        return False, "", None

    pnl_pct = (close_p / buy_p - 1.0) * 100.0
    peak_pct = (high_p / buy_p - 1.0) * 100.0
    best_pct = max(pnl_pct, peak_pct)

    sma50_cur: float | None = None
    sma50_prev: float | None = None
    prev_close_val: float | None = None
    atr14_val: float | None = None
    if frame is not None and len(frame) >= 55:
        analyzed = _add_indicators(frame)
        closes = analyzed["close"]
        sma50_s = closes.rolling(50, min_periods=50).mean()
        if np.isfinite(sma50_s.iloc[-1]) and np.isfinite(sma50_s.iloc[-2]):
            sma50_cur = float(sma50_s.iloc[-1])
            sma50_prev = float(sma50_s.iloc[-2])
            prev_close_val = float(closes.iloc[-2])
        if np.isfinite(analyzed["atr14"].iloc[-1]) and float(analyzed["atr14"].iloc[-1]) > 0:
            atr14_val = float(analyzed["atr14"].iloc[-1])

    # 1. Minervini + Chandelier ATR + 50SMA Trailing Stop Ratchet
    new_stop = stop_p
    if best_pct >= 15.0:
        # Ride big winners with 50-day SMA & 2.5*ATR Chandelier floor (never below +8% lock)
        cands = [new_stop, buy_p * 1.08]
        if sma50_cur is not None:
            cands.append(sma50_cur * 0.99)
        if atr14_val is not None:
            cands.append(close_p - 2.5 * atr14_val)
        new_stop = max(cands)
    elif best_pct >= 8.0:
        # Lock breakeven + fees (+0.5%) once +8% cushion is achieved
        new_stop = max(new_stop, buy_p * 1.005)
    updated_stop = round(new_stop, 4) if new_stop > stop_p * 1.0005 else None

    # 2. Structural Stage-2 breakdown: 2 consecutive daily closes below 50-day SMA
    if (
        sma50_cur is not None
        and sma50_prev is not None
        and prev_close_val is not None
        and close_p < sma50_cur
        and prev_close_val < sma50_prev
    ):
        return True, f"중장기 50일선 2연속 이탈 ({pnl_pct:+.1f}%)", updated_stop

    # 3. Stagnant position rotation after 60 calendar days with < +3% gain
    try:
        buy_dt = datetime.strptime(str(position.get("buy_date", "")), "%Y%m%d").date()
        held_days = max(0, (trade_date - buy_dt).days)
        if held_days >= US_MID_LONG_MAX_STAGNANT_DAYS and pnl_pct < 3.0:
            return True, f"중장기 횡보 교체 ({held_days}일 경과 · {pnl_pct:+.1f}%)", updated_stop
    except ValueError:
        pass

    return False, "", updated_stop


def _add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    result = _normalize_ohlcv(frame)
    for col in ("open", "high", "low", "close", "volume"):
        result[col] = pd.to_numeric(result[col], errors="raise")
    close = result["close"]
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    strength = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + strength)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)
    result["rsi14"] = rsi
    result["ma20"] = close.rolling(20, min_periods=20).mean()
    result["ma60"] = close.rolling(60, min_periods=60).mean()
    result["volume_ma20_prev"] = (
        result["volume"].shift(1).rolling(20, min_periods=20).mean()
    )
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            result["high"] - result["low"],
            (result["high"] - prev_close).abs(),
            (result["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["atr14"] = true_range.ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()
    return result


def find_candidate(
    ticker: str,
    name: str,
    frame: pd.DataFrame,
    spy_is_bullish: bool,
    strategy_mode: str = "classic",
    spy_frame: pd.DataFrame | None = None,
    *,
    regime: str | None = None,
    spy_meta: dict[str, Any] | None = None,
    drop_reason_out: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    def _drop(code: str, reason: str, extra: dict[str, Any] | None = None) -> None:
        if drop_reason_out is not None:
            drop_reason_out.update(code=code, reason=reason, **(extra or {}))
        return None

    meta = get_instrument_meta(ticker)
    prof = get_risk_profile(ticker)

    if regime is not None:
        eff_regime = regime
        eff_spy_meta = spy_meta if spy_meta is not None else (
            classify_us_market_regime(spy_frame)[1] if spy_frame is not None and len(spy_frame) >= 20 else {}
        )
    elif spy_frame is not None and len(spy_frame) >= 20:
        eff_regime, eff_spy_meta = classify_us_market_regime(spy_frame)
    else:
        eff_regime = "breakout" if spy_is_bullish else "weak"
        eff_spy_meta = {"spy_below_ma20": not spy_is_bullish, "spy_ret_5d_pct": 1.0 if spy_is_bullish else -2.0}

    allowed_regime, reg_reason = is_allowed_in_regime(ticker, eff_regime, spy_meta=eff_spy_meta)
    if not allowed_regime:
        return _drop("regime_block", reg_reason, {"regime": eff_regime, "asset_type": meta.asset_type, "leverage": meta.leverage, "single_stock": meta.single_stock})

    tradable, liq_reason, liq_metrics = check_instrument_tradability(ticker, frame)
    if not tradable:
        return _drop("low_liquidity", liq_reason, {**liq_metrics, "asset_type": meta.asset_type, "leverage": meta.leverage, "single_stock": meta.single_stock})

    min_bars = 40 if meta.asset_type in {"inverse_etf", "leveraged_etf"} else 70
    if len(frame) < min_bars:
        return _drop("insufficient_bars", f"확정 일봉 부족({len(frame)}/{min_bars})")

    analyzed = _add_indicators(frame)
    today = analyzed.iloc[-1]
    previous = analyzed.iloc[-2]
    recent = analyzed.iloc[-5:]

    if meta.asset_type in {"inverse_etf", "leveraged_etf"}:
        is_inv = meta.asset_type == "inverse_etf"
        kind_label = "인버스" if is_inv else "레버리지"
        ma10_s = analyzed["close"].rolling(10, min_periods=10).mean()
        ma10 = float(ma10_s.iloc[-1]) if np.isfinite(ma10_s.iloc[-1]) else math.nan
        needed = [
            ma10,
            today["ma20"],
            today["rsi14"],
            previous["rsi14"],
            today["atr14"],
            today["volume_ma20_prev"],
        ]
        if not np.isfinite(np.asarray(needed, dtype=float)).all():
            return _drop("tech_miss", f"{kind_label} 지표 결측")
        if today["atr14"] <= 0 or today["volume_ma20_prev"] <= 0:
            return _drop("tech_miss", f"{kind_label} 변동성/거래량 기준 미달")
        close = float(today["close"])
        atr = float(today["atr14"])
        atr_pct = atr / close
        max_atr_pct = 0.24 if meta.single_stock else 0.22
        if not (0.005 <= atr_pct <= max_atr_pct):
            return _drop("tech_miss", f"{kind_label} 변동성 범위 이탈(ATR {atr_pct * 100:.1f}%)")

        # Strict market trend + own uptrend + anti-chase + volume confirmation (never news-only!)
        if is_inv and eff_regime == "crash":
            trend_ok = close > ma10 and close >= float(today["ma20"]) * 0.98
        else:
            trend_ok = close > float(today["ma20"]) and ma10 >= float(today["ma20"]) * 0.99
        max_ext = 1.14 if meta.single_stock else (1.08 + 0.04 * abs(meta.leverage))
        max_rsi = 76.0 if not is_inv else 78.0
        not_overheated = float(today["rsi14"]) <= max_rsi and close <= float(today["ma20"]) * max_ext
        momentum_ok = (
            close > float(today["open"])
            and float(today["rsi14"]) > float(previous["rsi14"])
            and float(today["rsi14"]) >= 50.0
        )
        vol_mult = 1.10 if (is_inv and eff_regime == "crash") else 1.20
        volume_ok = float(today["volume"]) >= float(today["volume_ma20_prev"]) * vol_mult
        if not (trend_ok and not_overheated and momentum_ok and volume_ok):
            failed_parts: list[str] = []
            if not trend_ok:
                failed_parts.append("자체추세(MA10/20)")
            if not not_overheated:
                failed_parts.append("과열방지")
            if not momentum_ok:
                failed_parts.append("양봉·RSI모멘텀")
            if not volume_ok:
                failed_parts.append("거래량확인")
            return _drop("tech_miss", f"{kind_label} 기술조건 미충족({', '.join(failed_parts)})")

        stop_price = max(close - prof.stop_atr_mult * atr, close * (1.0 - prof.max_stop_pct))
        risk_dist = max(close - stop_price, close * 0.01)
        target_price = max(close + prof.target_atr_mult * atr, close + risk_dist * prof.min_rr)
        if not (0 < stop_price < close < target_price):
            return _drop("tech_miss", f"{kind_label} 손절/목표 가격 범위 오류")
        planned_rr = (target_price - close) / max(close - stop_price, 1e-6)
        if planned_rr < prof.min_rr - 1e-6:
            return _drop("tech_miss", f"{kind_label} 손익비 부족({planned_rr:.2f} < {prof.min_rr:.2f})")

        tv_result = analyze_tv_strategies(frame)
        sepa_score = ""
        sepa_passed_count = 0
        rs_vs_spy_pct: float | None = None
        ml_win_prob: float | None = None
        kelly_weight_pct: float | None = None
        try:
            ml_info = predict_symbol_ml("US", frame, rr_ratio=planned_rr, entry_price=close)
            ml_win_prob = ml_info.get("win_prob_pct")
            kelly_weight_pct = (ml_info.get("kelly_sizing") or {}).get("recommended_weight_pct")
        except Exception:
            pass
        base_tag = meta.underlying_symbol or meta.underlying_index
        scope_tag = "개별주" if meta.single_stock else "지수"
        sign_lbl = f"-{abs(meta.leverage)}배" if is_inv else f"+{meta.leverage}배"
        tags_list = [
            f"{scope_tag}{kind_label} {sign_lbl}({base_tag})",
            f"국면:{eff_regime}",
            f"최대{prof.max_hold_days}일",
        ]
        if tv_result.active_tags:
            tags_list.append(tv_result.active_tags[0])
        return {
            "ticker": ticker,
            "name": name,
            "current_price": round(close, 4),
            "rsi14": float(today["rsi14"]),
            "change_pct": (close / float(previous["close"]) - 1.0) * 100.0,
            "stop_price": round(stop_price, 4),
            "target_price": round(target_price, 4),
            "dollar_volume": float(close * float(today["volume"])),
            "avg20_dollar_vol": liq_metrics.get("avg20_dollar_vol"),
            "tv_score": tv_result.confluence_score,
            "tv_tags": ", ".join(tags_list[:3]),
            "sepa_score": sepa_score,
            "sepa_passed": sepa_passed_count,
            "rs_vs_spy_pct": rs_vs_spy_pct,
            "ml_win_prob": ml_win_prob,
            "kelly_weight_pct": kelly_weight_pct,
            "mode": strategy_mode,
            "asset_type": meta.asset_type,
            "leverage": meta.leverage,
            "underlying_index": meta.underlying_index,
            "underlying_symbol": meta.underlying_symbol,
            "single_stock": meta.single_stock,
            "risk_group": meta.risk_group,
            "defensive": meta.defensive,
            "max_hold_days": prof.max_hold_days,
            "market_regime": eff_regime,
        }

    needed = [
        today["ma20"],
        today["ma60"],
        today["rsi14"],
        previous["rsi14"],
        today["atr14"],
        today["volume_ma20_prev"],
    ]
    if not np.isfinite(np.asarray(needed, dtype=float)).all():
        return _drop("tech_miss", "지표 결측")
    if today["atr14"] <= 0 or today["volume_ma20_prev"] <= 0:
        return _drop("tech_miss", "ATR/거래량 기준 미달")

    close = float(today["close"])
    atr = float(today["atr14"])
    tv_result = analyze_tv_strategies(frame)
    rs_vs_spy_pct = None
    sepa_passed_count = 0

    if strategy_mode == "swing_mid_long":
        from quant_ml_engine import evaluate_minervini_sepa

        sepa_eval = evaluate_minervini_sepa(frame)
        sepa_passed_count = int(sepa_eval.get("passed", 0))
        closes_s = analyzed["close"]
        sma50 = float(closes_s.rolling(50, min_periods=50).mean().iloc[-1])
        ema21 = float(closes_s.ewm(span=21, adjust=False).mean().iloc[-1])
        if not np.isfinite(sma50) or sma50 <= 0:
            return _drop("tech_miss", "50일선 미산출")

        # Relative Strength vs SPY (60-trading-day alpha — GitHub mark_minervini_stock_screener standard)
        roc_win = min(60, len(closes_s) - 1)
        stock_roc = (close / max(float(closes_s.iloc[-1 - roc_win]), 1e-9) - 1.0) * 100.0
        if spy_frame is not None and len(spy_frame) > roc_win:
            spy_c = pd.to_numeric(spy_frame["close"], errors="coerce").dropna()
            if len(spy_c) > roc_win:
                spy_roc = (float(spy_c.iloc[-1]) / max(float(spy_c.iloc[-1 - roc_win]), 1e-9) - 1.0) * 100.0
                rs_vs_spy_pct = round(stock_roc - spy_roc, 2)
        if rs_vs_spy_pct is None:
            rs_vs_spy_pct = round(stock_roc, 2)

        # Minervini Stage-2 alignment + RS leadership + non-extended entry zone (avoid chasing > +18% over 50MA)
        stage2_ok = sepa_passed_count >= 5 and close > sma50 and ema21 >= sma50 * 0.99
        not_extended = close <= sma50 * 1.18 and float(today["rsi14"]) <= 74.0
        rs_ok = rs_vs_spy_pct >= -1.0 and stock_roc > 0.0
        momentum_ok = tv_result.supertrend_direction == 1 or (close > float(today["open"]) and close >= ema21 * 0.99)
        if not (stage2_ok and not_extended and rs_ok and momentum_ok):
            return _drop("tech_miss", "SEPA/RS/모멘텀 조건 미충족")

        # Mid/long-term Minervini brackets: 5%~9.5% stop (below 50MA/2.6ATR), 18%~38% target (R:R >= 2.5:1)
        raw_stop = max(close - 2.6 * atr, sma50 * 0.975)
        stop_price = min(close * 0.95, max(close * 0.905, raw_stop))
        risk_dist = max(close - stop_price, close * 0.05)
        raw_target = max(close + 5.5 * atr, close + risk_dist * 2.6, close * 1.18)
        target_price = min(close * 1.38, raw_target)
    elif strategy_mode == "tv_modern":
        modern_ok = (
            tv_result.confluence_score >= 65
            and tv_result.supertrend_direction == 1
            and close > float(today["open"])
        )
        if not modern_ok:
            return _drop("tech_miss", "TV 모던 지표 미충족")
        stop_price = tv_result.dynamic_stop
        target_price = tv_result.dynamic_target
    else:
        trend_ok = today["close"] > today["ma60"] and today["ma20"] > today["ma60"]
        pullback_ok = (
            recent["rsi14"].min() <= 45
            or recent["low"].min() <= today["ma20"] * 1.03
        )
        bounce_ok = (
            today["close"] > today["open"]
            and today["rsi14"] > previous["rsi14"]
            and today["volume"] >= today["volume_ma20_prev"] * 1.2
        )
        stop_price = close - 2 * atr
        target_price = close + 3 * atr
        if not (trend_ok and pullback_ok and bounce_ok):
            return _drop("tech_miss", "추세·눌림·반등·거래량 조건 미충족")

    if not (0 < stop_price < close < target_price):
        return _drop("tech_miss", "손절/목표 가격 범위 오류")
    sepa_score = ""
    ml_win_prob = None
    kelly_weight_pct = None
    try:
        rr = (target_price - close) / max(close - stop_price, 1e-6)
        ml_info = predict_symbol_ml("US", frame, rr_ratio=rr, entry_price=close)
        sepa = ml_info.get("minervini_sepa") or {}
        if sepa:
            sepa_passed_count = max(sepa_passed_count, int(sepa.get("passed", 0)))
            sepa_score = f"{sepa.get('passed', 0)}/{sepa.get('total', 8)}"
        ml_win_prob = ml_info.get("win_prob_pct")
        kelly_weight_pct = (ml_info.get("kelly_sizing") or {}).get("recommended_weight_pct")
    except Exception:
        pass
    tags_list = list(tv_result.active_tags[:3])
    if meta.asset_type == "etf":
        tags_list.insert(0, f"ETF({meta.underlying_index})")
    if strategy_mode == "swing_mid_long":
        tags_list = [f"SEPA {sepa_score or f'{sepa_passed_count}/8'}"]
        if rs_vs_spy_pct is not None:
            tags_list.append(f"RS {rs_vs_spy_pct:+.1f}%")
        if tv_result.active_tags:
            tags_list.append(tv_result.active_tags[0])
    return {
        "ticker": ticker,
        "name": name,
        "current_price": round(close, 4),
        "rsi14": float(today["rsi14"]),
        "change_pct": (close / float(previous["close"]) - 1.0) * 100.0,
        "stop_price": round(stop_price, 4),
        "target_price": round(target_price, 4),
        "dollar_volume": float(close * float(today["volume"])),
        "avg20_dollar_vol": liq_metrics.get("avg20_dollar_vol"),
        "tv_score": tv_result.confluence_score,
        "tv_tags": ", ".join(tags_list[:3]),
        "sepa_score": sepa_score,
        "sepa_passed": sepa_passed_count,
        "rs_vs_spy_pct": rs_vs_spy_pct,
        "ml_win_prob": ml_win_prob,
        "kelly_weight_pct": kelly_weight_pct,
        "mode": strategy_mode,
        "asset_type": meta.asset_type,
        "leverage": meta.leverage,
        "underlying_index": meta.underlying_index,
        "risk_group": meta.risk_group,
        "defensive": meta.defensive,
        "max_hold_days": prof.max_hold_days,
        "market_regime": eff_regime,
    }


def scan_candidates(
    universe: list[dict[str, Any]],
    daily_frames: dict[str, pd.DataFrame],
    spy_is_bullish: bool,
    strategy_mode: str = "classic",
    spy_frame: pd.DataFrame | None = None,
    *,
    regime: str | None = None,
    spy_meta: dict[str, Any] | None = None,
    drop_stats: dict[str, list[dict[str, Any]]] | None = None,
) -> pd.DataFrame:
    candidates: list[dict[str, Any]] = []
    for item in universe:
        ticker = str(item["ticker"])
        frame = daily_frames.get(ticker)
        if frame is None or frame.empty:
            if drop_stats is not None:
                drop_stats.setdefault("missing_data", []).append(
                    {"ticker": ticker, "name": str(item.get("name", ticker)), "code": "missing_data", "reason": "일봉 미수신"}
                )
            continue
        drop_info: dict[str, Any] = {}
        candidate = find_candidate(
            ticker=ticker,
            name=str(item.get("name", ticker)),
            frame=frame,
            spy_is_bullish=spy_is_bullish,
            strategy_mode=strategy_mode,
            spy_frame=spy_frame,
            regime=regime,
            spy_meta=spy_meta,
            drop_reason_out=drop_info if drop_stats is not None else None,
        )
        if candidate is not None:
            candidates.append(candidate)
        elif drop_stats is not None and drop_info:
            meta = get_instrument_meta(ticker)
            drop_stats.setdefault(str(drop_info.get("code") or "other"), []).append(
                {
                    "ticker": ticker,
                    "name": str(item.get("name", ticker)),
                    "asset_type": meta.asset_type,
                    "leverage": meta.leverage,
                    "underlying_index": meta.underlying_index,
                    **drop_info,
                }
            )
    if strategy_mode == "swing_mid_long":
        candidates.sort(
            key=lambda row: (
                int(row.get("sepa_passed", 0)),
                float(row.get("rs_vs_spy_pct") or 0.0),
                int(row.get("tv_score", 0)),
                row["dollar_volume"],
            ),
            reverse=True,
        )
    elif strategy_mode == "tv_modern":
        candidates.sort(
            key=lambda row: (row.get("tv_score", 0), row["dollar_volume"]),
            reverse=True,
        )
    else:
        candidates.sort(key=lambda row: row["dollar_volume"], reverse=True)
    return pd.DataFrame(candidates)


def _validated_bar(bar: dict[str, Any], ticker: str) -> dict[str, float]:
    fields = ("open", "high", "low", "close")
    try:
        prices = {field: float(bar[field]) for field in fields}
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{ticker} 미국주식 일봉 가격 형식이 올바르지 않습니다.") from exc
    if not all(math.isfinite(value) and value > 0 for value in prices.values()):
        raise RuntimeError(f"{ticker} 미국주식 일봉 가격이 유효하지 않습니다.")
    return prices


def _close_position(
    account: dict[str, Any],
    ticker: str,
    position: dict[str, Any],
    trade_date: str,
    price: float,
    reason: str,
    detail_reason: str | None = None,
) -> dict[str, Any]:
    quantity = float(position["shares"])
    buy_cost = float(position["buy_price"]) * quantity + float(position["buy_fee"])
    price *= 1-position.get("paper_slip",0)
    gross_proceeds = price * quantity
    sell_fee = gross_proceeds * SELL_FEE_RATE
    net_proceeds = gross_proceeds - sell_fee
    realized_pnl = net_proceeds - buy_cost
    return_pct = realized_pnl / buy_cost * 100.0
    account["cash"] = round(float(account["cash"]) + net_proceeds, 4)
    trade_label = reason if reason in {"손절", "목표익절", "시그널 매도"} else "목표익절"
    pos_meta = get_instrument_meta(ticker)
    pos_asset_type = str(position.get("asset_type") or pos_meta.asset_type)
    pos_leverage = int(position.get("leverage", pos_meta.leverage))
    pos_underlying = str(position.get("underlying_index") or pos_meta.underlying_index)
    account["closed_trades"].append(
        {
            "ticker": ticker,
            "name": position["name"],
            "asset_type": pos_asset_type,
            "leverage": pos_leverage,
            "underlying_index": pos_underlying,
            "buy_date": position["buy_date"],
            "sell_date": trade_date,
            "buy_price": position["buy_price"],
            "buy_fee": round(float(position.get("buy_fee") or 0.0), 4),
            "sell_price": round(price, 4),
            "shares": quantity,
            "stop_price": position.get("stop_price"),
            "target_price": position.get("target_price"),
            "return_pct": round(return_pct, 4),
            "realized_pnl": round(realized_pnl, 2),
            "reason": trade_label,
            "detail_reason": detail_reason,
            "learning_id": position.get("learning_id"),
            "entry_decision_id": position.get("decision_id"),
            "gpt_shadow": position.get("gpt_shadow"),
        }
    )
    lab.link_closed_trade(
        "US",
        position.get("learning_id"),
        {
            "sell_date": trade_date,
            "sell_price": round(price, 4),
            "realized_pnl": round(realized_pnl, 2),
            "return_pct": round(return_pct, 4),
            "reason": trade_label,
            "detail_reason": detail_reason,
            "asset_type": pos_asset_type,
            "leverage": pos_leverage,
            "underlying_index": pos_underlying,
        },
    )
    log_reason = detail_reason or ("-2 ATR 손절" if trade_label == "손절" else ("+3 ATR 목표익절" if trade_label == "목표익절" else trade_label))
    record_trade_event(
        account, trade_date=trade_date,
        side=trade_label,
        ticker=ticker,
        name=str(position["name"]),
        price=price,
        quantity=quantity,
        fee_tax=sell_fee,
        reason=log_reason,
        realized_pnl=realized_pnl,
        return_pct=return_pct,
    )
    del account["holdings"][ticker]
    return {"ticker": ticker, "name": str(position["name"]), "shares": quantity, "price": price, "reason": log_reason}


def _partial_close_position(
    account: dict[str, Any],
    ticker: str,
    position: dict[str, Any],
    trade_date: str,
    price: float,
    close_price_today: float,
) -> dict[str, Any]:
    """Take 50% partial profit at TP1 and convert remaining 50% into a risk-free runner."""
    orig_qty = float(position["shares"])
    sell_qty = math.floor(orig_qty * 0.5) if orig_qty>=2 else round(orig_qty * .5,4)
    rem_qty = round(orig_qty - sell_qty, 4)
    orig_buy_fee = float(position["buy_fee"])
    sold_buy_fee = round(orig_buy_fee * (sell_qty / orig_qty), 4)
    buy_p = float(position["buy_price"])
    buy_cost = buy_p * sell_qty + sold_buy_fee
    price *= 1-position.get("paper_slip",0)
    gross_proceeds = price * sell_qty
    sell_fee = gross_proceeds * SELL_FEE_RATE
    net_proceeds = gross_proceeds - sell_fee
    realized_pnl = net_proceeds - buy_cost
    return_pct = realized_pnl / buy_cost * 100.0
    account["cash"] = round(float(account["cash"]) + net_proceeds, 4)
    reason_txt = "1차 목표 50% 분할익절 · 잔여 50% 본절+50일선 러너 전환"
    account["closed_trades"].append(
        {
            "ticker": ticker,
            "name": position["name"],
            "buy_date": position["buy_date"],
            "sell_date": trade_date,
            "buy_price": buy_p,
            "sell_price": round(price, 4),
            "shares": sell_qty,
            "return_pct": round(return_pct, 4),
            "realized_pnl": round(realized_pnl, 2),
            "reason": "분할익절(TP1)",
            "learning_id": position.get("learning_id"),
            "gpt_shadow": position.get("gpt_shadow"),
        }
    )
    record_trade_event(
        account, trade_date=trade_date,
        side="분할익절",
        ticker=ticker,
        name=str(position["name"]),
        price=price,
        quantity=sell_qty,
        fee_tax=sell_fee,
        reason=reason_txt,
        realized_pnl=realized_pnl,
        return_pct=return_pct,
    )
    orig_target = float(position["target_price"])
    position["shares"] = rem_qty
    position["buy_fee"] = round(max(0.0, orig_buy_fee - sold_buy_fee), 4)
    position["tp1_taken"] = True
    position["stop_price"] = round(max(float(position["stop_price"]), buy_p * 1.005), 4)
    position["target_price"] = round(buy_p + max(orig_target - buy_p, buy_p * 0.12) * 1.75, 4)
    position["current_price"] = round(close_price_today, 4)
    return {
        "ticker": ticker,
        "name": str(position["name"]),
        "shares": sell_qty,
        "price": price,
        "reason": reason_txt,
        "idempotency_suffix": "TP1_SELL",
    }


def update_account(
    trade_date: str | date,
    candidates: pd.DataFrame,
    daily_bars: dict[str, dict[str, Any]],
    data_path: str | Path = DEFAULT_DATA_PATH,
    ai_evaluator: Any | None = None,
    force_rescan: bool = False,
    daily_frames: dict[str, pd.DataFrame] | None = None,
    broker_executor: Any | None = None,
    enable_signal_exit: bool = False,
    enable_partial_tp: bool = False,
    exit_style: str = "chart",
    earnings_checker: Any | None = None,
    session: dict | None = None,
) -> dict[str, Any]:
    if isinstance(trade_date, datetime):
        parsed_date = trade_date.date()
    elif isinstance(trade_date, date):
        parsed_date = trade_date
    else:
        parsed_date = datetime.strptime(trade_date, "%Y%m%d").date()
    date_key = parsed_date.strftime("%Y%m%d")
    path = Path(data_path)
    account = load_account(path)
    if parsed_date < _account_start_date(account):
        return account

    with _account_lock(path):
        account = load_account(path)
        if parsed_date < _account_start_date(account):
            return account
        last_date = account["last_updated_date"]
        same_day_rescan = last_date == date_key and force_rescan and not session
        if session:
            lab.paper_only()
            broker_executor = None
            if account.get("session",{}).get("day") != date_key:
                account["session"] = {"day":date_key,"reviewed":[]}
            book = account["session"]
            book.update(session)
            def fresh(ticker):
                now = datetime.now(NY_TZ)
                age = now.timestamp() - daily_bars.get(ticker,{}).get("timestamp",0)
                return (now.date() == parsed_date and dt_time(9,30) <= now.time() < dt_time(16)
                        and 0 <= age <= 180 and os.getenv("LIVE_TRADING","false").lower()=="false")

        if last_date == date_key and not force_rescan:
            LOGGER.info("미국주식 가상계좌 %s 업데이트가 이미 완료되었습니다.", date_key)
            return account
        if last_date and date_key < last_date:
            raise ValueError(
                f"미국주식 계좌는 과거 날짜로 갱신할 수 없습니다: {last_date} 이후 날짜를 사용하세요."
            )

        session_regime = str((session or {}).get("regime") or account.get("session", {}).get("regime") or "unknown")
        if not same_day_rescan:
            for ticker, position in list(account["holdings"].items()):
                if session and not fresh(ticker):
                    candidates = candidates.head(0)
                    continue
                if ticker not in daily_bars:
                    raise RuntimeError(
                        f"{ticker} 당일 일봉 데이터가 누락되어 업데이트를 중단합니다."
                    )
                prices = _validated_bar(daily_bars[ticker], ticker)
                stop_price = float(position["stop_price"])
                target_price = float(position["target_price"])
                pos_meta = get_instrument_meta(ticker)
                pos_leverage = int(position.get("leverage", pos_meta.leverage))
                pos_is_inverse = pos_leverage < 0 or position.get("asset_type") == "inverse_etf"
                pos_is_lev_bull = pos_leverage >= 2 or position.get("asset_type") == "leveraged_etf"
                pos_is_any_lev = pos_is_inverse or pos_is_lev_bull
                pos_prof = get_risk_profile(ticker)
                pos_max_hold = int(position.get("max_hold_days") or pos_prof.max_hold_days)
                held_trading_days = 0
                if pos_is_any_lev and position.get("buy_date") and position["buy_date"] != date_key:
                    try:
                        buy_dt = datetime.strptime(str(position["buy_date"]), "%Y%m%d").date()
                        if daily_frames and ticker in daily_frames and not daily_frames[ticker].empty:
                            idx_days = daily_frames[ticker].index.strftime("%Y%m%d")
                            held_trading_days = int(sum(d > str(position["buy_date"]) and d <= date_key for d in idx_days))
                            if session and (len(idx_days) == 0 or idx_days[-1] < date_key):
                                held_trading_days += 1
                        else:
                            held_trading_days = max(0, len(pd.bdate_range(buy_dt, parsed_date)) - 1)
                    except (ValueError, TypeError):
                        held_trading_days = 0
                closed_info: dict[str, Any] | None = None
                if prices["low"] <= stop_price:
                    fill_price = (
                        prices["open"] if prices["open"] < stop_price else stop_price
                    )
                    is_profit_stop = fill_price >= float(position["buy_price"]) * 1.003
                    closed_info = _close_position(
                        account,
                        ticker,
                        position,
                        date_key,
                        fill_price,
                        "목표익절" if is_profit_stop else "손절",
                        detail_reason="중장기 트레일링 수익확정" if is_profit_stop else (
                            f"인버스 {abs(pos_leverage)}배 손절" if pos_is_inverse else (
                                f"레버리지 +{pos_leverage}배 손절" if pos_is_lev_bull else None
                            )
                        ),
                    )
                elif pos_is_inverse and position.get("buy_date") != date_key and session_regime in {"breakout", "pullback"}:
                    # Mandatory regime-reversal exit for inverse ETFs (never held into confirmed bull uptrend)
                    closed_info = _close_position(
                        account,
                        ticker,
                        position,
                        date_key,
                        prices["close"],
                        "시그널 매도",
                        detail_reason=f"상승장({session_regime}) 전환 인버스 강제 청산 ({abs(pos_leverage)}배)",
                    )
                elif pos_is_lev_bull and position.get("buy_date") != date_key and session_regime in {"weak", "crash"}:
                    # Mandatory regime-reversal exit for +2/+3 leveraged bull ETFs (never held into bear/crash)
                    closed_info = _close_position(
                        account,
                        ticker,
                        position,
                        date_key,
                        prices["close"],
                        "시그널 매도",
                        detail_reason=f"약세·급락장({session_regime}) 전환 레버리지 강제 청산 (+{pos_leverage}배)",
                    )
                elif pos_is_any_lev and held_trading_days >= pos_max_hold:
                    # Mandatory max-holding-period exit to cap daily-reset compounding decay
                    kind_txt = "인버스" if pos_is_inverse else "레버리지"
                    closed_info = _close_position(
                        account,
                        ticker,
                        position,
                        date_key,
                        prices["close"],
                        "시그널 매도",
                        detail_reason=f"{kind_txt} 최대 보유기간({pos_max_hold}거래일) 만기 청산 ({pos_leverage:+d}배)",
                    )
                elif session and position.get("review_after",0) > datetime.now(NY_TZ).timestamp():
                    position["current_price"] = round(prices["close"],4)
                elif prices["high"] >= target_price:
                    fill_price = (
                        prices["open"] if prices["open"] > target_price else target_price
                    )
                    exit_check = evaluate_gpt_exit_candidate_sync(
                        market="US", symbol=ticker, name=str(position.get("name", ticker)),
                        price=fill_price, buy_price=float(position["buy_price"]),
                        exit_signal="Astra가 승인한 매수 당시 목표가 도달",
                        tv_score=position.get("tv_score"), ohlcv=(daily_frames or {}).get(ticker),
                        caller_source="US_PAPER_EXIT", feedback=outcome_context("US",account),
                    )
                    dec_px = fill_price
                    recheck_ok = True
                    if session:
                        position["review_after"] = datetime.now(NY_TZ).timestamp() + 1800
                        position["current_price"] = prices["close"]
                        if exit_check.approved:
                            latest = _session_bar(ticker)
                            if not latest or latest["close"] < target_price or latest["timestamp"] < daily_bars[ticker]["timestamp"]:
                                recheck_ok = False
                            else:
                                daily_bars[ticker] = prices = latest
                                fill_price = prices["close"]
                        if recheck_ok and not fresh(ticker):
                            recheck_ok = False
                    sell_rec = lab.build_decision_record(
                        market="US",
                        ticker=ticker,
                        name=str(position.get("name", ticker)),
                        action="SELL",
                        ai_decision=exit_check,
                        decision_price=dec_px,
                        entry_price=fill_price,
                        stop_price=float(position.get("stop_price") or 0) or None,
                        target_price=float(position.get("target_price") or 0) or None,
                        lab_day=date_key,
                        regime=account.get("session", {}).get("regime", "unknown"),
                        approved_override=False if (exit_check.approved and not recheck_ok) else None,
                        reason_override="재확인 실패 · 미체결" if (exit_check.approved and not recheck_ok) else None,
                        final_status_override="no_fill" if (exit_check.approved and not recheck_ok) else None,
                        learning_id=position.get("learning_id"),
                        tv_score=position.get("tv_score"),
                        tv_tags=position.get("tv_tags"),
                        extra_input={
                            "asset_type": position.get("asset_type", pos_meta.asset_type),
                            "leverage": pos_leverage,
                            "underlying_index": position.get("underlying_index", pos_meta.underlying_index),
                        },
                    )
                    account.setdefault("ai_decisions", []).append(sell_rec)
                    lab.annotate(account, date_key, account.get("session", {}).get("regime", "unknown"), dec_px, market="US")
                    if session and (not recheck_ok):
                        continue
                    allow_partial = enable_partial_tp and (abs(pos_leverage) < 2)
                    if exit_check.approved and allow_partial and not position.get("tp1_taken") and float(position["shares"]) >= 2:
                        closed_info = _partial_close_position(
                            account, ticker, position, date_key, fill_price, prices["close"]
                        )
                    elif exit_check.approved:
                        closed_info = _close_position(
                            account,
                            ticker,
                            position,
                            date_key,
                            fill_price,
                            "목표익절",
                            detail_reason="2차 러너 목표익절" if position.get("tp1_taken") else (
                                f"인버스 {abs(pos_leverage)}배 목표익절(전량)" if pos_is_inverse else (
                                    f"레버리지 +{pos_leverage}배 목표익절(전량)" if pos_is_lev_bull else None
                                )
                            ),
                        )
                        lab.link_closed_trade("US", position.get("learning_id"), {"sell_date": date_key, "sell_price": fill_price, "exit_decision_id": sell_rec["decision_id"], "reason": "목표익절", "asset_type": position.get("asset_type", pos_meta.asset_type), "leverage": pos_leverage, "underlying_index": position.get("underlying_index", pos_meta.underlying_index)})
                    else:
                        position["current_price"] = round(prices["close"], 4)
                else:
                    sig_exit, sig_reason = (False, "")
                    if enable_signal_exit and daily_frames and ticker in daily_frames:
                        if exit_style == "mid_long":
                            ml_exit, ml_reason, new_stop = evaluate_us_mid_long_exit(
                                position, prices, parsed_date, daily_frames[ticker]
                            )
                            if new_stop is not None:
                                position["stop_price"] = new_stop
                            sig_exit, sig_reason = ml_exit, ml_reason
                        else:
                            from live_executor import evaluate_chart_sell_signal

                            history = daily_frames[ticker]
                            sig_exit, sig_reason = evaluate_chart_sell_signal(history)
                            if session and sum(history.index.strftime("%Y%m%d")>=position["buy_date"])>=10:
                                sig_exit, sig_reason = True,"확정 일봉 10개 경과 · 보유 재심사"
                    if sig_exit and (not session or position["buy_date"] != date_key):
                        exit_check = evaluate_gpt_exit_candidate_sync(
                            market="US", symbol=ticker, name=str(position.get("name", ticker)),
                            price=prices["close"], buy_price=float(position["buy_price"]),
                            exit_signal=sig_reason, tv_score=position.get("tv_score"),
                            ohlcv=(daily_frames or {}).get(ticker), caller_source="US_PAPER_EXIT", feedback=outcome_context("US",account),
                        )
                        dec_px = prices["close"]
                        recheck_ok = True
                        if session:
                            position["review_after"] = datetime.now(NY_TZ).timestamp() + 1800
                            if exit_check.approved:
                                latest = _session_bar(ticker)
                                if not latest or latest["timestamp"] < daily_bars[ticker]["timestamp"]:
                                    recheck_ok = False
                                else:
                                    daily_bars[ticker] = prices = latest
                            if recheck_ok and not fresh(ticker):
                                recheck_ok = False
                        sell_rec = lab.build_decision_record(
                            market="US",
                            ticker=ticker,
                            name=str(position.get("name", ticker)),
                            action="SELL",
                            ai_decision=exit_check,
                            decision_price=dec_px,
                            entry_price=prices["close"],
                            stop_price=float(position.get("stop_price") or 0) or None,
                            target_price=float(position.get("target_price") or 0) or None,
                            lab_day=date_key,
                            regime=account.get("session", {}).get("regime", "unknown"),
                            approved_override=False if (exit_check.approved and not recheck_ok) else None,
                            reason_override="재확인 실패 · 미체결" if (exit_check.approved and not recheck_ok) else None,
                            final_status_override="no_fill" if (exit_check.approved and not recheck_ok) else None,
                            learning_id=position.get("learning_id"),
                            tv_score=position.get("tv_score"),
                            tv_tags=position.get("tv_tags"),
                        )
                        account.setdefault("ai_decisions", []).append(sell_rec)
                        lab.annotate(account, date_key, account.get("session", {}).get("regime", "unknown"), dec_px, market="US")
                        if session and (not recheck_ok):
                            continue
                        if exit_check.approved:
                            closed_info = _close_position(
                                account, ticker, position, date_key, prices["close"],
                                "시그널 매도", detail_reason=sig_reason,
                            )
                            lab.link_closed_trade("US", position.get("learning_id"), {"sell_date": date_key, "sell_price": prices["close"], "exit_decision_id": sell_rec["decision_id"], "reason": sig_reason})
                        else:
                            position["current_price"] = round(prices["close"], 4)
                    else:
                        position["current_price"] = round(prices["close"], 4)
                if closed_info is not None and broker_executor is not None:
                    idem_suffix = str(closed_info.get("idempotency_suffix") or "SELL")
                    b_rec = broker_executor(
                        market="US",
                        symbol=ticker,
                        name=closed_info["name"],
                        side="SELL",
                        price=closed_info["price"],
                        quantity=closed_info["shares"],
                        source="US_BOT",
                        signal_reason=closed_info["reason"],
                        idempotency_key=f"US:{date_key}:{ticker}:{idem_suffix}",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]
        else:
            for ticker, position in account["holdings"].items():
                if ticker in daily_bars:
                    prices = _validated_bar(daily_bars[ticker], ticker)
                    position["current_price"] = round(prices["close"], 4)

        if not candidates.empty:
            if "sepa_passed" in candidates.columns and "rs_vs_spy_pct" in candidates.columns:
                ordered = candidates.sort_values(
                    ["sepa_passed", "rs_vs_spy_pct", "dollar_volume"],
                    ascending=False,
                    kind="stable",
                )
            else:
                ordered = candidates.sort_values(
                    "dollar_volume", ascending=False, kind="stable"
                )
            if session:
                ordered = candidates
            for _, candidate in ordered.iterrows():
                if len(account["holdings"]) >= MAX_HOLDINGS:
                    break
                ticker = str(candidate["ticker"]).upper()
                if ticker in account["holdings"]:
                    continue
                meta = get_instrument_meta(ticker)
                prof = get_risk_profile(ticker)
                if session:
                    if not fresh(ticker):
                        lab.record_candidate_event(market="US", day=date_key, ticker=ticker, name=str(candidate.get("name", ticker)), stage="pre_astra", status="stale_quote", reason="미국 장중 시세 미확인/지연", details={"asset_type": meta.asset_type, "leverage": meta.leverage, "underlying_index": meta.underlying_index, "single_stock": meta.single_stock})
                        continue
                    if ticker in book["reviewed"] and not lab_recheck(book, ticker, daily_bars[ticker]["close"]):
                        lab.record_candidate_event(market="US", day=date_key, ticker=ticker, name=str(candidate.get("name", ticker)), stage="pre_astra", status="rereview_wait", reason="재심사 조건 미충족(대기)", price=float(daily_bars[ticker]["close"]), details={"asset_type": meta.asset_type, "leverage": meta.leverage, "underlying_index": meta.underlying_index, "single_stock": meta.single_stock})
                        continue
                    if any(t.get("sell_date")==date_key and t["ticker"]==ticker for t in account["closed_trades"]):
                        continue
                earn_target = ticker if meta.asset_type == "stock" else (meta.underlying_symbol if meta.single_stock else "")
                if earnings_checker is not None and earn_target:
                    near_earn, earn_msg = earnings_checker(earn_target, parsed_date)
                    if near_earn:
                        lab.record_candidate_event(market="US", day=date_key, ticker=ticker, name=str(candidate.get("name", ticker)), stage="pre_astra", status="earnings_avoid", reason=f"{earn_msg} (기준:{earn_target})", details={"asset_type": meta.asset_type, "leverage": meta.leverage, "underlying_symbol": earn_target})
                        LOGGER.info("미국주식 %s(%s) %s — 진입 보류", ticker, earn_target, earn_msg)
                        continue
                exp_ok, exp_reason = check_position_exposure_limits(account["holdings"], ticker)
                if not exp_ok:
                    lab.record_candidate_event(
                        market="US",
                        day=date_key,
                        ticker=ticker,
                        name=str(candidate.get("name", ticker)),
                        stage="pre_astra",
                        status="exposure_limit",
                        reason=exp_reason,
                        price=float(candidate.get("current_price") or 0) or None,
                        stop=float(candidate.get("stop_price") or 0) or None,
                        target=float(candidate.get("target_price") or 0) or None,
                        details={
                            "asset_type": meta.asset_type,
                            "leverage": meta.leverage,
                            "underlying_index": meta.underlying_index,
                            "underlying_symbol": meta.underlying_symbol,
                            "single_stock": meta.single_stock,
                            "regime": session_regime,
                        },
                    )
                    LOGGER.info("미국주식 %s %s — 진입 보류", ticker, exp_reason)
                    continue
                close_price = float(candidate["current_price"])
                stop_price = float(candidate["stop_price"])
                target_price = float(candidate["target_price"])
                if not all(
                    math.isfinite(val) and val > 0
                    for val in (close_price, stop_price, target_price)
                ) or not stop_price < close_price < target_price:
                    LOGGER.warning("%s: 유효하지 않은 진입 가격으로 매수를 건너뜁니다.", ticker)
                    continue

                slots_left = MAX_HOLDINGS - len(account["holdings"])
                allocation = min(
                    float(account["cash"]) / slots_left,
                    INITIAL_CAPITAL * prof.max_weight_nav,
                )
                group = lab.group_for("US",ticker,candidate)
                state_name = account.get("session",{}).get("regime", session_regime)
                if session:
                    allocation = lab.allowance(account,"US",date_key,ticker,close_price,stop_price,
                                               allocation,state_name,group,leverage=meta.leverage,single_stock=meta.single_stock)
                    allocation *= float(candidate.get("_risk_scale",1))
                    if allocation<=0:
                        lab.record_candidate_event(
                            market="US",
                            day=date_key,
                            ticker=ticker,
                            name=str(candidate.get("name", ticker)),
                            stage="pre_astra",
                            status="risk_cap",
                            reason=f"비중·위험한도 또는 국면 제한(배율 {meta.leverage:+d}x · {'개별주' if meta.single_stock else '일반/지수'} · {state_name})",
                            price=close_price,
                            stop=stop_price,
                            target=target_price,
                            details={
                                "asset_type": meta.asset_type,
                                "leverage": meta.leverage,
                                "underlying_index": meta.underlying_index,
                                "underlying_symbol": meta.underlying_symbol,
                                "single_stock": meta.single_stock,
                                "regime": state_name,
                            },
                        )
                        continue
                quantity = math.floor(
                    allocation / (close_price * (1.0 + BUY_FEE_RATE))
                )
                if quantity <= 0:
                    continue
                gross_cost = close_price * quantity
                buy_fee = gross_cost * BUY_FEE_RATE
                if gross_cost + buy_fee > float(account["cash"]) + 1e-6:
                    continue
                name = str(candidate.get("name", ticker))
                tv_score = candidate.get("tv_score")
                tv_tags = str(candidate.get("tv_tags", "") or "").strip()
                product_prefix = ""
                if meta.asset_type == "inverse_etf":
                    scope = f"개별주({meta.underlying_symbol}) 집중위험" if meta.single_stock else f"기초지수={meta.underlying_index}"
                    product_prefix = (
                        f"상품=인버스ETF(-{abs(meta.leverage)}배·{scope}·"
                        f"최대보유={prof.max_hold_days}거래일·일간재설정 끌림 주의·뉴스단독진입금지) · "
                    )
                elif meta.asset_type == "leveraged_etf":
                    scope = f"개별주({meta.underlying_symbol}) 집중위험" if meta.single_stock else f"기초지수={meta.underlying_index}"
                    product_prefix = (
                        f"상품=정방향레버리지ETF(+{meta.leverage}배·{scope}·"
                        f"최대보유={prof.max_hold_days}거래일·일간재설정 끌림·변동성 주의) · "
                    )
                elif meta.asset_type == "etf":
                    product_prefix = f"상품=ETF(1배·기초지수={meta.underlying_index}) · "
                ai_kwargs: dict[str, Any] = {
                    "market": "US",
                    "action": "BUY",
                    "symbol": ticker,
                    "name": name,
                    "price": close_price,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "tv_score": int(tv_score) if tv_score is not None and pd.notna(tv_score) else None,
                    "extra_context": product_prefix + tv_tags,
                    "deep_analysis": True,
                    "caller_source": "US_PAPER_BOT",
                }
                if ai_evaluator is None:
                    ai_kwargs["ohlcv"] = (daily_frames or {}).get(ticker)
                    ai_kwargs["feedback"] = outcome_context("US",account)
                if session:
                    ai_kwargs["regime"] = state_name
                    ai_kwargs["extra_context"] = f"시장={lab.STYLES.get(state_name, state_name)} · " + ai_kwargs["extra_context"]
                decision_price = close_price
                ai_check = (ai_evaluator or evaluate_trade_candidate_sync)(**ai_kwargs)
                if session:
                    state = ((ai_check.details or {}).get("gpt_primary") or {}).get("status")
                    if state == "limit":
                        book["limited"] = True
                    if state in {"ok","invalid"}:
                        if ticker not in book["reviewed"]:
                            book["reviewed"].append(ticker)
                        entry = book.setdefault("buy_checks",{})
                        entry[ticker]=dict(at=time.time(),price=close_price,count=entry.get(ticker,{}).get("count",0)+1)
                    if ai_check.approved:
                        original = daily_bars[ticker]
                        latest = _session_bar(ticker)
                        if latest:
                            daily_bars[ticker] = latest
                        px,cap = lab.quote_fill("US",latest,"BUY",allocation,slippage_override=prof.est_slippage)
                        revised = reprice_buy(px,close_price,stop_price,target_price,cap,BUY_FEE_RATE,0)
                        if revised and fresh(ticker) and latest["timestamp"] >= original["timestamp"]:
                            close_price,quantity,gross_cost,buy_fee = revised
                            quantity = int(quantity)
                        else:
                            ai_check = type(ai_check)(False,ai_check.score,"승인 후 시세·가격 범위 재확인 실패 · 미체결",
                                                     ai_check.model,False,ai_check.details)
                    verdict = (ai_check.details or {}).get("gpt_primary")
                    if verdict:
                        verdict["quote_to_decision_ms"] = round(1000*(time.time()-session["quotes_at"]))

                cand_tv_score = int(tv_score) if tv_score is not None and pd.notna(tv_score) else None
                cand_ml_prob = float(candidate["ml_win_prob"]) if candidate.get("ml_win_prob") is not None and pd.notna(candidate.get("ml_win_prob")) else None
                learn_id = f"US:{ticker}:{date_key}:{round(close_price, 4):.4f}" if (not ai_check.skipped and ai_check.approved) else None
                buy_rec = lab.build_decision_record(
                    market="US",
                    ticker=ticker,
                    name=name,
                    action="BUY",
                    ai_decision=ai_check,
                    decision_price=decision_price,
                    entry_price=round(close_price, 4),
                    stop_price=round(stop_price, 4),
                    target_price=round(target_price, 4),
                    lab_day=date_key,
                    regime=state_name,
                    learning_id=learn_id,
                    tv_score=cand_tv_score,
                    tv_tags=tv_tags,
                    ml_win_prob=cand_ml_prob,
                    extra_input={
                        "asset_type": meta.asset_type,
                        "leverage": meta.leverage,
                        "underlying_index": meta.underlying_index,
                        "underlying_symbol": meta.underlying_symbol or None,
                        "single_stock": meta.single_stock,
                        "risk_group": group,
                        "max_hold_days": prof.max_hold_days,
                        "est_slippage": prof.est_slippage,
                        "market_regime": state_name,
                        "avg20_dollar_vol": float(candidate["avg20_dollar_vol"]) if candidate.get("avg20_dollar_vol") is not None and pd.notna(candidate.get("avg20_dollar_vol")) else None,
                    },
                )
                account.setdefault("ai_decisions", []).append(buy_rec)
                lab.annotate(account, date_key, state_name, decision_price, market="US")
                if not ai_check.skipped:
                    if session and state=="limit":
                        break
                    if not ai_check.approved:
                        LOGGER.info("미국주식 AI 필터 거절(%s): %s", ticker, ai_check.reason)
                        continue
                else:
                    LOGGER.warning("Astra 판정이 생략되어 미국주식 신규 진입을 보류합니다: %s", ticker)
                    continue

                account["cash"] = round(
                    float(account["cash"]) - gross_cost - buy_fee, 4
                )
                holding_record: dict[str, Any] = {
                    "ticker": ticker,
                    "name": name,
                    "asset_type": meta.asset_type,
                    "leverage": meta.leverage,
                    "underlying_index": meta.underlying_index,
                    "underlying_symbol": meta.underlying_symbol,
                    "single_stock": meta.single_stock,
                    "max_hold_days": prof.max_hold_days,
                    "buy_date": date_key,
                    "buy_price": round(close_price, 4),
                    "entry_price": round(decision_price, 4),
                    "shares": quantity,
                    "buy_fee": round(buy_fee, 4),
                    "stop_price": round(stop_price, 4),
                    "target_price": round(target_price, 4),
                    "current_price": round(close_price, 4),
                    "decision_id": buy_rec["decision_id"],
                    "timestamp": buy_rec["timestamp"],
                    "approved": True,
                }
                if cand_tv_score is not None:
                    holding_record["tv_score"] = cand_tv_score
                if tv_tags:
                    holding_record["tv_tags"] = tv_tags
                if candidate.get("sepa_score"):
                    holding_record["sepa_score"] = str(candidate["sepa_score"])
                if cand_ml_prob is not None:
                    holding_record["ml_win_prob"] = cand_ml_prob
                if candidate.get("kelly_weight_pct") is not None and pd.notna(candidate.get("kelly_weight_pct")):
                    holding_record["kelly_weight_pct"] = float(candidate["kelly_weight_pct"])
                if not ai_check.skipped:
                    holding_record["ai_score"] = ai_check.score
                    holding_record["ai_reason"] = ai_check.reason
                    holding_record["gpt_shadow"] = buy_rec.get("gpt_shadow")
                    holding_record["gemini_advisory"] = buy_rec.get("gemini_advisory")
                    holding_record["local_quant"] = buy_rec.get("local_quant")
                    holding_record["learning_id"] = learn_id
                if session:
                    holding_record.update(risk_group=group,regime=state_name,paper_slip=prof.est_slippage)
                account["holdings"][ticker] = holding_record
                lab.link_fill("US", buy_rec["decision_id"], learn_id, {
                    "fill_status": "filled",
                    "trade_date": date_key,
                    "fill_price": round(close_price, 4),
                    "quantity": quantity,
                    "buy_fee": round(buy_fee, 4),
                    "asset_type": meta.asset_type,
                    "leverage": meta.leverage,
                    "underlying_index": meta.underlying_index,
                    "est_slippage": prof.est_slippage,
                })
                reason_parts = ["스캔 통과 진입"]
                if tv_score is not None and pd.notna(tv_score) and tv_tags:
                    reason_parts.append(f"TV {int(tv_score)}점 ({tv_tags})")
                if not ai_check.skipped:
                    reason_parts.append(f"AI {ai_check.score}점 ({ai_check.reason})")
                entry_reason = " · ".join(reason_parts)
                record_trade_event(
                    account, trade_date=date_key,
                    side="매수",
                    ticker=ticker,
                    name=name,
                    price=close_price,
                    quantity=quantity,
                    fee_tax=buy_fee,
                    reason=entry_reason,
                )
                if broker_executor is not None:
                    b_rec = broker_executor(
                        market="US",
                        symbol=ticker,
                        name=name,
                        side="BUY",
                        price=close_price,
                        quantity=quantity,
                        source="US_BOT",
                        signal_reason=entry_reason,
                        idempotency_key=f"US:{date_key}:{ticker}:BUY",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]

        equity = float(account["cash"]) + sum(
            float(pos["current_price"]) * float(pos["shares"])
            for pos in account["holdings"].values()
        )
        snapshot = {
            "date": date_key,
            "equity": round(equity, 2),
            "return_pct": round(
                (equity / float(account["initial_capital"]) - 1.0) * 100.0,
                4,
            ),
        }
        if account["history"] and account["history"][-1].get("date") == date_key:
            account["history"][-1] = snapshot
        else:
            account["history"].append(snapshot)
        account["last_updated_date"] = date_key
        if session:
            lab.mark(account)
        _save_account(account, path)
        if session:
            lab.archive("US",account,date_key)
        return account


def lab_recheck(book,ticker,price):
    from session_watch import can_review
    prev=book.get("buy_checks",{}).get(ticker)
    return bool(prev and can_review(prev,price,time.time()))


def _session_bar(symbol):
    from kiwoom_market import market
    try:
        return market().us_quote(symbol)
    except Exception as exc:
        LOGGER.warning("Kiwoom US quote unavailable %s (%s)",symbol,type(exc).__name__)
        return None


def run_daily_update(
    api: USMarketDataAPI | None = None,
    data_path: str | Path = DEFAULT_DATA_PATH,
    as_of: datetime | None = None,
    strategy_mode: str = "classic",
    force_rescan: bool = False,
    intraday: bool = False,
    prepare: bool = False,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    provider = api or USMarketDataAPI()
    if api is None:
        strategy_mode = "swing_daily"
    fetch_period = "6mo"

    def _get_ohlcv(sym: str) -> pd.DataFrame:
        if api is None:
            return provider.get_daily_ohlcv(sym, period=fetch_period)
        return provider.get_daily_ohlcv(sym)

    now_ny = as_of or datetime.now(NY_TZ)
    account = load_account(data_path)
    if api is None:
        lab.paper_only()
        if not prepare:
            intraday = True
    session = None
    if prepare and (now_ny.weekday()>=5 or not dt_time(6) <= now_ny.time() < dt_time(9,30)):
        return account
    if intraday:
        if not (now_ny.weekday()<5 and dt_time(9,30)<=now_ny.time()<dt_time(16)):
            return account
        from session_watch import regular,quote_marks
        if not regular("US",now_ny):
            return account
        benchmark_ok=bool(_session_bar(SPY_TICKER))
        session = {"checked":now_ny.isoformat(timespec="seconds"),"source":"KIWOOM"}
        book = account.get("session",{})
        if not benchmark_ok:
            session["scan_note"]="키움 SPY 최신 체결 대기 · 신규 심사 보류"
            session["candidates"]=None
            session["regime"] = book.get("regime","unknown")
            with ThreadPoolExecutor(max_workers=5) as pool:
                quotes = {t:q for t,q in zip(account["holdings"],pool.map(_session_bar,account["holdings"])) if q}
            session["quotes_seen"]=quote_marks(account["holdings"],quotes)
            return update_account(now_ny.date(),pd.DataFrame(),quotes,data_path,force_rescan=True,
                                  session=session, enable_partial_tp=True)
        force_rescan = True

    def _run_intraday_holdings_protection(reason_note: str) -> dict[str, Any]:
        assert session is not None
        session["scan_note"] = reason_note
        session["candidates"] = None
        session["regime"] = book.get("regime", "unknown")
        quotes: dict[str, dict[str, Any]] = {}
        if account["holdings"]:
            with ThreadPoolExecutor(max_workers=5) as pool:
                quotes = {t: q for t, q in zip(account["holdings"], pool.map(_session_bar, account["holdings"])) if q}
        session["quotes_seen"] = quote_marks(account["holdings"], quotes)
        session["quotes_at"] = time.time()
        return update_account(
            now_ny.date(),
            pd.DataFrame(),
            quotes,
            data_path,
            force_rescan=True,
            session=session,
            enable_partial_tp=True,
        )

    try:
        spy_history = closed_us_daily_candles(
            _get_ohlcv(SPY_TICKER),
            as_of=now_ny,
        )
        if spy_history.empty:
            raise RuntimeError("SPY 확정 일봉 데이터를 찾지 못했습니다.")
        signal_day = spy_history.index[-1].date()
        trade_day = now_ny.date() if intraday or prepare else signal_day
        if (intraday or prepare) and not 0 < (trade_day-signal_day).days <= 5:
            raise RuntimeError("미국 기준 일봉 확인 필요")
    except Exception as exc:
        if intraday:
            LOGGER.warning("US SPY 일봉 확인 실패(%s) — 보유종목 손절 보호 감시만 수행", exc)
            return _run_intraday_holdings_protection(f"SPY 기준 일봉 지연({type(exc).__name__}) · 보유종목 보호 감시만 수행")
        raise
    trade_date = trade_day.strftime("%Y%m%d")
    account = load_account(data_path)
    if trade_day < _account_start_date(account):
        LOGGER.info("미국주식 봇 시작 기준일 이전이므로 업데이트를 생략합니다.")
        return account
    if (account["last_updated_date"] or "") > trade_date:
        return account
    if not intraday and account["last_updated_date"] == trade_date and not (
        force_rescan and len(account["holdings"]) < MAX_HOLDINGS
    ):
        LOGGER.info("미국주식 가상계좌 %s 업데이트가 이미 완료되었습니다.", trade_date)
        return account

    universe = provider.get_universe()
    current_regime, spy_meta = classify_us_market_regime(spy_history)
    from io import StringIO
    cache_path = Path(data_path).with_name("us_swing_signals.json")
    cache = None
    payload: dict[str, Any] = {}
    model = Path(__file__).resolve().parent/"data"/"quant_models"/"model_US.joblib"
    cache_key = [trade_date,signal_day.isoformat(),strategy_mode,[t["ticker"] for t in universe],
                 "kiwoom-daily-v6-leveraged", current_regime, model.stat().st_mtime_ns if model.exists() else 0]
    if intraday and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text("utf-8"))
            if payload.get("key")==cache_key:
                cache = {t:pd.read_json(StringIO(table),orient="split") for t,table in payload["frames"].items()}
                for symbol,frame in cache.items():
                    frame.index = pd.to_datetime(frame.index)
                    frozen = payload.get("research",{}).get(symbol)
                    if frozen and abs(float(frame["close"].iloc[-1])-frozen["close"])<1e-5:
                        frame.attrs["us_bar_research"] = frozen
                if any(frame.empty or frame.index[-1].date()!=signal_day for frame in cache.values()):
                    cache = None
        except (ValueError,TypeError,KeyError,OSError,IndexError):
            cache = None
    spy_is_bullish = (
        _market_bullish_mid_long(spy_history)
        if strategy_mode == "swing_mid_long"
        else _market_bullish(spy_history)
    )
    frames: dict[str, pd.DataFrame] = {}
    bars: dict[str, dict[str, Any]] = {}

    def _fetch_one(ticker: str) -> tuple[str, pd.DataFrame | None]:
        try:
            if cache and ticker in cache:
                return ticker,cache[ticker]
            frame = closed_us_daily_candles(
                _get_ohlcv(ticker),
                as_of=now_ny,
            )
            return ticker, frame
        except Exception as exc:
            LOGGER.warning("%s 미국주식 일봉 조회 실패로 스캔 제외: %s", ticker, exc)
            return ticker, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for ticker, frame in pool.map(_fetch_one, [item["ticker"] for item in universe]):
            if frame is None or frame.empty or frame.index[-1].date() != signal_day:
                continue
            frames[ticker] = frame
            bars[ticker] = frame.iloc[-1].to_dict()

    for ticker in account["holdings"]:
        if ticker not in bars:
            if intraday:
                continue
            held_frame = closed_us_daily_candles(
                _get_ohlcv(ticker),
                as_of=now_ny,
            )
            if held_frame.empty or held_frame.index[-1].date() != signal_day:
                raise RuntimeError(
                    f"{ticker} 보유 종목의 미국주식 확정 일봉 데이터를 찾지 못했습니다."
                )
            frames[ticker] = held_frame
            bars[ticker] = held_frame.iloc[-1].to_dict()

    drop_stats: dict[str, list[dict[str, Any]]] = {}
    if cache and len(cache)==len(frames) and payload.get("bull")==bool(spy_is_bullish) and payload.get("regime")==current_regime:
        candidates = pd.DataFrame(payload["candidates"])
        drop_summary = dict(payload.get("drop_summary") or {})
    else:
        candidates = scan_candidates(
            universe,
            frames,
            spy_is_bullish,
            strategy_mode=strategy_mode,
            spy_frame=spy_history,
            regime=current_regime,
            spy_meta=spy_meta,
            drop_stats=drop_stats,
        )
        drop_summary = {
            "low_liquidity": [d["ticker"] for d in drop_stats.get("low_liquidity", [])],
            "regime_block_count": len(drop_stats.get("regime_block", [])),
            "tech_miss_count": len(drop_stats.get("tech_miss", [])),
            "missing_data_count": len(drop_stats.get("missing_data", [])),
        }
        if prepare or intraday:
            # Record low-liquidity exclusions & inverse ETF regime/tech drops for experience tracking (idempotent per day)
            for item in drop_stats.get("low_liquidity", []):
                lab.record_candidate_event(
                    market="US",
                    day=trade_date,
                    ticker=item["ticker"],
                    name=item.get("name", item["ticker"]),
                    stage="liquidity_gate",
                    status="low_liquidity",
                    reason=item.get("reason", "저유동성 제외"),
                    price=item.get("close"),
                    details={
                        "asset_type": item.get("asset_type"),
                        "leverage": item.get("leverage"),
                        "underlying_index": item.get("underlying_index"),
                        "avg20_dollar_vol": item.get("avg20_dollar_vol"),
                        "avg20_vol": item.get("avg20_vol"),
                    },
                )
            for code in ("regime_block", "tech_miss"):
                for item in drop_stats.get(code, []):
                    if item.get("asset_type") in {"inverse_etf", "leveraged_etf"}:
                        lab.record_candidate_event(
                            market="US",
                            day=trade_date,
                            ticker=item["ticker"],
                            name=item.get("name", item["ticker"]),
                            stage="daily_scan",
                            status=code,
                            reason=item.get("reason", code),
                            details={
                                "asset_type": item.get("asset_type"),
                                "leverage": item.get("leverage"),
                                "underlying_index": item.get("underlying_index"),
                                "single_stock": item.get("single_stock"),
                                "regime": current_regime,
                            },
                        )
        if (prepare or intraday) and frames:
            research = {}
            if prepare:
                to_prepare = set(account["holdings"])
                if not candidates.empty:
                    to_prepare.update(candidates["ticker"])
                for t in sorted(to_prepare.intersection(frames)):
                    try:
                        features = bar_research(frames[t], "US")
                        research[t] = json.loads(json.dumps(features, default=lambda v:v.item(),allow_nan=False))
                    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError) as exc:
                        LOGGER.warning("Precompute skipped %s (%s)", t,type(exc).__name__)
            _save_account(dict(key=cache_key, bull=bool(spy_is_bullish), regime=current_regime,
                               drop_summary=drop_summary, research=research,
                               frames={k:v.to_json(orient="split",date_format="iso") for k,v in frames.items()},
                               candidates=json.loads(candidates.to_json(orient="records"))),cache_path)
    if prepare:
        LOGGER.info("Pre-market data prepared: day=%s regime=%s bars=%s/%s eligible=%s low_liq=%s",
                    signal_day, current_regime, len(frames), len(universe), len(candidates), len(drop_summary.get("low_liquidity", [])))
        return account

    if intraday:
        session["regime"] = current_regime
        session["drop_summary"] = drop_summary
        candidates = lab.rank(candidates,frames,session["regime"])
        from session_watch import intraday_frame,can_review
        # Only use already observed volume. A partially formed day cannot replace confirmed history.
        fixed = len(candidates)
        received = {}
        screen_tickers = select_intraday_screen_tickers(
            frames,
            account["holdings"],
            candidates,
            session["regime"],
            spy_meta,
            limit=US_INTRADAY_SCREEN_LIMIT,
        )
        if api is None:
            from kiwoom_market import market
            for ticker in screen_tickers:
                try:
                    now = datetime.now(NY_TZ)
                    if now.date()!=trade_day or not regular("US",now):
                        break
                    tick = market().us_intraday(ticker)
                    received[ticker] = intraday_frame(frames[ticker],tick,trade_day)
                except Exception as exc:
                    LOGGER.warning("US screening quote %s %s",ticker,type(exc).__name__)
            live_set = scan_candidates(
                universe,
                received,
                spy_is_bullish,
                strategy_mode=strategy_mode,
                spy_frame=spy_history,
                regime=session["regime"],
                spy_meta=spy_meta,
            )
            if not live_set.empty:
                candidates = pd.concat([candidates,live_set],ignore_index=True).drop_duplicates("ticker")
                candidates = lab.rank(candidates,frames,session["regime"])
        seen = set(book.get("reviewed",[])) if book.get("day")==trade_date else set()
        checks_today = book.get("buy_checks",{}) if book.get("day")==trade_date else {}
        if not candidates.empty:
            potential = set(candidates["ticker"])-set(account["holdings"])
            pending = {t for t in potential if t in seen and t in checks_today and
                       checks_today[t]["count"]<2 and time.time()-checks_today[t]["at"]>=5400}
            seen -= pending
            candidates = pd.concat([candidates[~candidates["ticker"].isin(pending)],candidates[candidates["ticker"].isin(pending)]])
        session.update(total=len(universe),screen_budget=len(screen_tickers),stream_bars=len(received),daily_pass=fixed,technical=len(candidates))
        if not candidates.empty:
            candidates = candidates[~candidates["ticker"].isin(seen | set(account["holdings"]))].copy()
        if not candidates.empty and strategy_mode=="swing_daily":
            # Evaluate earnings filter sequentially/bounded with strict per-ticker finite timeout
            # (check stocks directly AND single-stock leveraged/inverse ETFs via their base underlying stock!).
            def _earn_check(tk: str) -> tuple[bool, str]:
                m = get_instrument_meta(tk)
                if m.asset_type == "stock":
                    return is_within_earnings_window(tk, trade_day, timeout=US_EARNINGS_TIMEOUT_SECONDS)
                if m.single_stock and m.underlying_symbol:
                    return is_within_earnings_window(m.underlying_symbol, trade_day, timeout=US_EARNINGS_TIMEOUT_SECONDS)
                return False, ""
            checks = [_earn_check(t) for t in candidates["ticker"]]
            candidates = candidates.loc[[not c[0] for c in checks]].head(5).copy()
        symbols = list(account["holdings"]) + (list(candidates["ticker"]) if not candidates.empty else [])
        with ThreadPoolExecutor(max_workers=5) as pool:
            bars = {t:b for t,b in zip(symbols,pool.map(_session_bar,symbols)) if b}
        inv_cand_count = int(sum(is_inverse_etf(t) for t in candidates["ticker"])) if not candidates.empty else 0
        lev_cand_count = int(sum(is_leveraged_bull_etf(t) for t in candidates["ticker"])) if not candidates.empty else 0
        session.update(last_scan=time.time(),quotes_at=time.time(), signal_day=signal_day.isoformat(), frames=len(frames),
                       candidates=len(candidates), inverse_candidates=inv_cand_count, leveraged_candidates=lev_cand_count, quotes=len(bars), limited=False)
        if not candidates.empty:
            candidates = candidates[candidates["ticker"].isin(bars)].copy()
            candidates["current_price"] = candidates["ticker"].map(lambda t:bars[t]["close"])
            candidates = candidates.loc[[t not in checks_today or can_review(checks_today[t],bars[t]["close"],time.time())
                                         for t in candidates["ticker"]]]
        session["quotes_seen"] = quote_marks(account["holdings"],bars)
        low_liq_n = len(drop_summary.get("low_liquidity", []))
        session["scan_note"] = (
            f"국면 {lab.STYLES.get(session['regime'], session['regime'])} · 기준 일봉 {len(frames)}/{len(universe)} "
            f"(저유동 제외 {low_liq_n}개) · 키움 장중 스크리닝 {len(received)}/{len(screen_tickers)}개 · "
            f"기술 조건 통과 {session['technical']}개(레버리지 {lev_cand_count}·인버스 {inv_cand_count}) · 시세 확인 후보 {len(candidates)}개"
        )
        if not received:
            session["scan_note"] += " · 장중 시세 미확인"
        elif not session["technical"]:
            session["scan_note"] += (
                " · 상승장 조건 동시 충족 없음" if session["regime"] in {"breakout", "pullback"}
                else f" · {session['regime']} 국면 인버스·방어 조건 동시 충족 없음"
            )
        if api is None and not candidates.empty:
            candidates=candidates[candidates["ticker"].isin(received)].copy()
        LOGGER.info("US session %s",session)
    return update_account(
        trade_day,
        candidates,
        bars,
        data_path,
        force_rescan=force_rescan,
        daily_frames=frames,
        broker_executor=None, session=session,
        enable_signal_exit=(strategy_mode in {"tv_modern", "swing_mid_long","swing_daily"}),
        enable_partial_tp=(strategy_mode in {"tv_modern", "swing_mid_long","swing_daily"}),
        exit_style="mid_long" if strategy_mode == "swing_mid_long" else "chart",
        earnings_checker=is_within_earnings_window if (not intraday and api is None and strategy_mode == "swing_mid_long") else None,
    )
