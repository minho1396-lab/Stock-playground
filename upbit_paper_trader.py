"""Public-data-only Upbit KRW paper trading for MinhoBot."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Generator
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from ai_decider import evaluate_gpt_exit_candidate_sync, evaluate_trade_candidate_sync
from paper_trader import MAX_HOLDINGS
from quant_ml_engine import predict_symbol_ml
from astra_research import reprice_buy
from trade_logging import record_trade_event
from strategy_feedback import outcome_context
import swing_lab as lab
from tv_strategies import analyze_tv_strategies
from upbit_universe import (
    MAX_ORDERBOOK_SPREAD_PCT,
    MAX_SWING_ATR_PCT,
    MAX_SWING_STOP_PCT,
    MIN_KRW_AVG20_TURNOVER,
    MIN_KRW_TURNOVER_24H,
    MIN_SWING_RR,
    build_forming_intraday_frame,
    check_coin_historical_liquidity,
    classify_upbit_market_entry,
    evaluate_btc_swing_regime,
    format_funnel_scan_note,
)

INITIAL_CAPITAL = 10_000_000
START_DATE = date(2026, 1, 1)
LEGACY_START_DATE = date(2026, 12, 13)
BUY_FEE_RATE = 0.0005
SELL_FEE_RATE = 0.0005
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "upbit_paper.json"
UPBIT_API_BASE = "https://api.upbit.com/v1"
KRW_BTC = "KRW-BTC"
LOGGER = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")


def new_account() -> dict[str, Any]:
    return {
        "initial_capital": INITIAL_CAPITAL,
        "start_date": START_DATE.isoformat(),
        "cash": INITIAL_CAPITAL,
        "holdings": {},
        "history": [],
        "closed_trades": [],
        "trade_logs": [],
        "last_updated_date": None,
    }


def load_account(
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    persist_migration: bool = True,
) -> dict[str, Any]:
    path = Path(data_path)
    if not path.exists():
        return new_account()
    try:
        account = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"업비트 가상계좌 파일을 읽지 못했습니다: {path}") from exc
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
        raise RuntimeError(f"업비트 가상계좌 파일 형식이 올바르지 않습니다: {path}")
    if (
        not isinstance(account["holdings"], dict)
        or not isinstance(account["history"], list)
        or not isinstance(account["closed_trades"], list)
        or not isinstance(account["trade_logs"], list)
    ):
        raise RuntimeError(f"업비트 가상계좌 데이터 구조가 올바르지 않습니다: {path}")
    pristine = not any(
        (
            account["holdings"],
            account["closed_trades"],
            account["history"],
            account["trade_logs"],
        )
    )
    stored_start_date = account.get("start_date")
    migrated = False
    legacy_dates = {
        LEGACY_START_DATE.isoformat(),
        LEGACY_START_DATE.strftime("%Y%m%d"),
        "2026-12-12",
        "20261212",
    }
    if stored_start_date is None:
        account["start_date"] = (
            START_DATE.isoformat()
            if pristine
            else LEGACY_START_DATE.isoformat()
        )
        migrated = True
    elif (
        isinstance(stored_start_date, str)
        and stored_start_date in legacy_dates
        and pristine
    ):
        account["start_date"] = START_DATE.isoformat()
        migrated = True
    _account_start_date(account)
    if migrated and persist_migration:
        with _account_lock(path):
            account = load_account(path, persist_migration=False)
            _save_account(account, path)
    return account


def _account_start_date(account: dict[str, Any]) -> date:
    value = account.get("start_date", START_DATE.isoformat())
    try:
        if isinstance(value, str) and len(value) == 8:
            return datetime.strptime(value, "%Y%m%d").date()
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("업비트 계좌 시작일 형식이 올바르지 않습니다.") from exc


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
        raise RuntimeError(f"업비트 가상계좌 파일을 저장하지 못했습니다: {data_path}") from exc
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


class UpbitPublicAPI:
    """Official public quotation REST adapter with pacing between requests."""

    def __init__(
        self,
        delay_seconds: float = 0.1,
        session: Any = requests,
        candle_client: Any | None = None,
    ) -> None:
        if delay_seconds < 0:
            raise ValueError("요청 간 대기시간은 0 이상이어야 합니다.")
        self.delay_seconds = delay_seconds
        self.session = session
        self.candle_client = candle_client

    def _get_json(self, path: str, params: dict[str, str] | None = None) -> Any:
        max_attempts = 3
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                response = self.session.get(
                    f"{UPBIT_API_BASE}/{path}",
                    params=params,
                    timeout=15,
                )
                status = int(getattr(response, "status_code", 200) or 200)
                if status in (429, 502, 503, 504) and attempt < max_attempts - 1:
                    retry_after_raw = (getattr(response, "headers", None) or {}).get("Retry-After")
                    wait_sec = min(4.0, 0.5 * (2**attempt))
                    if retry_after_raw is not None:
                        try:
                            wait_sec = min(10.0, max(0.2, float(str(retry_after_raw).strip())))
                        except ValueError:
                            pass
                    LOGGER.warning(
                        "업비트 API HTTP %d (%s) — %.1f초 후 재시도 (%d/%d)",
                        status,
                        path,
                        wait_sec,
                        attempt + 1,
                        max_attempts,
                    )
                    time.sleep(wait_sec)
                    continue
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                last_exc = exc
                resp = getattr(exc, "response", None)
                status = int(getattr(resp, "status_code", 0) or 0) if resp is not None else 0
                retryable = (status == 0) or (status in (429, 502, 503, 504))
                if retryable and attempt < max_attempts - 1:
                    wait_sec = min(4.0, 0.5 * (2**attempt))
                    LOGGER.warning(
                        "업비트 API 연결 오류(%s, %s) — %.1f초 후 재시도 (%d/%d)",
                        type(exc).__name__,
                        path,
                        wait_sec,
                        attempt + 1,
                        max_attempts,
                    )
                    time.sleep(wait_sec)
                    continue
                raise
            finally:
                if self.delay_seconds:
                    time.sleep(self.delay_seconds)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"업비트 API 호출 실패: {path}")

    def get_top_markets(self, limit: int = 30) -> list[dict[str, Any]]:
        all_markets = self._get_json("market/all", {"isDetails": "false"})
        if not isinstance(all_markets, list):
            raise RuntimeError("업비트 마켓 목록 응답 형식이 올바르지 않습니다.")
        krw_markets = [
            item
            for item in all_markets
            if isinstance(item, dict)
            and isinstance(item.get("market"), str)
            and item["market"].startswith("KRW-")
        ]
        if not krw_markets:
            raise RuntimeError("업비트 KRW 마켓 목록이 비어 있습니다.")

        ticker_rows: list[dict[str, Any]] = []
        market_codes = [item["market"] for item in krw_markets]
        for offset in range(0, len(market_codes), 100):
            codes = market_codes[offset : offset + 100]
            response = self._get_json("ticker", {"markets": ",".join(codes)})
            if not isinstance(response, list):
                raise RuntimeError("업비트 거래대금 응답 형식이 올바르지 않습니다.")
            ticker_rows.extend(
                item for item in response if isinstance(item, dict)
            )

        names = {item["market"]: item.get("korean_name", item["market"]) for item in krw_markets}
        turnover = {
            item["market"]: float(item["acc_trade_price_24h"])
            for item in ticker_rows
            if isinstance(item.get("market"), str)
            and item.get("acc_trade_price_24h") is not None
        }
        ranked = sorted(
            (
                {
                    "ticker": market,
                    "name": names[market],
                    "turnover_24h": amount,
                }
                for market, amount in turnover.items()
                if market in names and math.isfinite(amount)
            ),
            key=lambda item: item["turnover_24h"],
            reverse=True,
        )
        if not ranked:
            raise RuntimeError("업비트 24시간 거래대금 데이터를 찾지 못했습니다.")
        return ranked[:limit]

    def get_krw_universe(
        self,
        *,
        min_turnover_24h: float = MIN_KRW_TURNOVER_24H,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Scan ALL Upbit KRW markets with isDetails=true, excluding warnings, hard cautions, halted, and thin coins."""
        all_markets = self._get_json("market/all", {"isDetails": "true"})
        if not isinstance(all_markets, list):
            raise RuntimeError("업비트 마켓 목록 응답 형식이 올바르지 않습니다.")
        krw_markets = [
            item
            for item in all_markets
            if isinstance(item, dict)
            and isinstance(item.get("market"), str)
            and item["market"].startswith("KRW-")
        ]
        if not krw_markets:
            raise RuntimeError("업비트 KRW 마켓 목록이 비어 있습니다.")

        ticker_map: dict[str, dict[str, Any]] = {}
        market_codes = [item["market"] for item in krw_markets]
        for offset in range(0, len(market_codes), 100):
            codes = market_codes[offset : offset + 100]
            response = self._get_json("ticker", {"markets": ",".join(codes)})
            if not isinstance(response, list):
                raise RuntimeError("업비트 거래대금 응답 형식이 올바르지 않습니다.")
            for row in response:
                if isinstance(row, dict) and isinstance(row.get("market"), str):
                    ticker_map[row["market"]] = row

        now_ts = time.time()
        eligible: list[dict[str, Any]] = []
        warning_excluded: list[dict[str, Any]] = []
        caution_excluded: list[dict[str, Any]] = []
        halted_excluded: list[dict[str, Any]] = []
        low_liquidity_excluded: list[dict[str, Any]] = []

        for item in krw_markets:
            tk = str(item["market"])
            status, reason, rec = classify_upbit_market_entry(
                item,
                ticker_map.get(tk),
                now_ts=now_ts,
                min_turnover_24h=min_turnover_24h,
            )
            rec["reason"] = reason
            if status == "eligible":
                eligible.append(rec)
            elif status == "warning_excluded":
                warning_excluded.append(rec)
            elif status == "caution_excluded":
                caution_excluded.append(rec)
            elif status == "halted_excluded":
                halted_excluded.append(rec)
            else:
                low_liquidity_excluded.append(rec)

        eligible.sort(key=lambda item: float(item.get("turnover_24h") or 0.0), reverse=True)
        safety_passed = len(krw_markets) - len(warning_excluded) - len(caution_excluded) - len(halted_excluded)
        stats: dict[str, Any] = {
            "krw_total": len(krw_markets),
            "safety_passed": safety_passed,
            "warning_excluded": len(warning_excluded),
            "warning_tickers": [r["ticker"] for r in warning_excluded],
            "caution_excluded": len(caution_excluded),
            "caution_tickers": [r["ticker"] for r in caution_excluded],
            "halted_excluded": len(halted_excluded),
            "low_liquidity_excluded": len(low_liquidity_excluded),
            "eligible_count": len(eligible),
            "ticker_map": {r["ticker"]: r for r in eligible},
            "excluded_samples": {
                "warning": warning_excluded[:20],
                "caution": caution_excluded[:20],
                "halted": halted_excluded[:20],
            },
        }
        return eligible, stats

    def get_daily_ohlcv(self, ticker: str, count: int = 120) -> pd.DataFrame:
        return self._get_ohlcv(ticker, interval="day", count=count)

    def get_minute_ohlcv(
        self,
        ticker: str,
        minutes: int = 15,
        count: int = 160,
    ) -> pd.DataFrame:
        return self._get_ohlcv(ticker, interval=f"minute{int(minutes)}", count=count)

    def get_orderbook_spreads(self, tickers: list[str]) -> dict[str, float]:
        """Fetch live bid-ask spread (%) in one batch call to avoid scalping thin orderbooks."""
        if not tickers:
            return {}
        spreads: dict[str, float] = {}
        try:
            rows = self._get_json("orderbook", {"markets": ",".join(tickers[:30])})
            if not isinstance(rows, list):
                return {}
            for item in rows:
                if not isinstance(item, dict):
                    continue
                mkt = str(item.get("market") or "").upper()
                units = item.get("orderbook_units") or []
                if not mkt or not units or not isinstance(units[0], dict):
                    continue
                ask = float(units[0].get("ask_price") or 0.0)
                bid = float(units[0].get("bid_price") or 0.0)
                if ask > 0 and bid > 0 and ask >= bid:
                    spreads[mkt] = round((ask - bid) / bid * 100.0, 4)
        except Exception as exc:
            LOGGER.debug("업비트 호가 스프레드 조회 생략: %s", exc)
        return spreads

    def _get_ohlcv(self, ticker: str, *, interval: str, count: int = 120) -> pd.DataFrame:
        candle_client = self.candle_client
        if candle_client is None:
            if interval != "day" and not interval.startswith("minute"):
                raise ValueError("지원하지 않는 업비트 캔들")
            path = "candles/days" if interval=="day" else "candles/minutes/"+interval[6:]
            params = {"market":ticker}
            records = {}
            while len(records)<count:
                params["count"] = str(min(200,count-len(records)))
                rows = self._get_json(path,params)
                if not isinstance(rows,list) or not rows:
                    break
                before = len(records)
                for row in rows:
                    if row["market"]!=ticker:
                        raise ValueError("업비트 종목 불일치")
                    ts = pd.Timestamp(row["candle_date_time_kst"])
                    utc = pd.Timestamp(row["candle_date_time_utc"],tz="UTC").tz_convert(KST).tz_localize(None)
                    if utc!=ts or (interval=="day" and (ts.hour,ts.minute,ts.second)!=(9,0,0)):
                        raise ValueError("업비트 캔들 기준시각 불일치")
                    o,h,l,c,v = (float(row[k]) for k in ("opening_price","high_price","low_price","trade_price","candle_acc_trade_volume"))
                    if not (0<l<=min(o,c)<=max(o,c)<=h<math.inf and 0<v<math.inf):
                        raise ValueError("업비트 캔들 범위 오류")
                    records[ts] = o,h,l,c,v
                if len(records)==before or len(rows)<int(params["count"]):
                    break
                params["to"] = min(r["candle_date_time_utc"] for r in rows)+"Z"
            if not records:
                raise RuntimeError(f"{ticker} 업비트 캔들 없음")
            return pd.DataFrame.from_dict(records,orient="index",
                        columns=["open","high","low","close","volume"]).sort_index().tail(count)
        try:
            frame = None
            for attempt in range(2):
                frame = candle_client.get_ohlcv(
                    ticker,
                    interval=interval,
                    count=count,
                )
                if frame is not None and not frame.empty:
                    break
                if attempt == 0:
                    time.sleep(max(self.delay_seconds, 0.25))
            if frame is None or frame.empty:
                raise RuntimeError(f"{ticker} {interval} 봉 응답이 비어 있습니다.")
            return frame
        finally:
            if self.delay_seconds:
                time.sleep(self.delay_seconds)


def closed_minute_candles(
    frame: pd.DataFrame,
    *,
    minutes: int = 15,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Keep only fully closed N-minute candles (prevents intrabar repainting)."""
    if frame.empty:
        return frame.copy()
    result = frame.copy()
    index = pd.DatetimeIndex(pd.to_datetime(result.index))
    if index.tz is None:
        index = index.tz_localize(KST)
    else:
        index = index.tz_convert(KST)
    now = as_of or datetime.now(KST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    else:
        now = now.astimezone(KST)
    result.index = index
    bar_delta = timedelta(minutes=int(minutes))
    completed = [
        candle_start.to_pydatetime() + bar_delta <= now
        for candle_start in index
    ]
    return result.loc[completed]


def closed_daily_candles(
    frame: pd.DataFrame,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    result = frame.copy()
    index = pd.DatetimeIndex(pd.to_datetime(result.index))
    if index.tz is None:
        index = index.tz_localize(KST)
    else:
        index = index.tz_convert(KST)
    now = as_of or datetime.now(KST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    else:
        now = now.astimezone(KST)
    result.index = index
    completed = [
        candle_start.to_pydatetime() + timedelta(days=1) <= now
        for candle_start in index
    ]
    return result.loc[completed]


def _market_bullish(btc_frame: pd.DataFrame) -> bool:
    if len(btc_frame) < 20:
        raise RuntimeError("BTC 시장 필터에 필요한 확정 일봉 20개가 부족합니다.")
    closes = pd.to_numeric(btc_frame["close"], errors="raise")
    sma20 = closes.rolling(20, min_periods=20).mean().iloc[-1]
    return bool(closes.iloc[-1] > sma20)


def _scalp_btc_regime_ok(btc_intraday: pd.DataFrame) -> bool:
    """Intraday 15m BTC crash guard: allow scalping unless BTC is in active dump."""
    if len(btc_intraday) < 25:
        return True
    closes = pd.to_numeric(btc_intraday["close"], errors="coerce").dropna()
    if len(closes) < 25:
        return True
    ema20 = closes.ewm(span=20, adjust=False).mean().iloc[-1]
    last_c = float(closes.iloc[-1])
    prev_3c = float(closes.iloc[-4])
    drop_3bar_pct = (last_c / max(prev_3c, 1e-9) - 1.0) * 100.0
    delta = closes.diff()
    avg_g = delta.clip(lower=0).ewm(alpha=1 / 7, min_periods=7, adjust=False).mean()
    avg_l = (-delta.clip(upper=0)).ewm(alpha=1 / 7, min_periods=7, adjust=False).mean()
    rs = avg_g.iloc[-1] / max(float(avg_l.iloc[-1]), 1e-9)
    rsi7 = 100.0 - 100.0 / (1.0 + rs)
    # Block new scalps only during sharp intraday BTC selloffs
    if drop_3bar_pct <= -2.2:
        return False
    return bool(last_c >= float(ema20) * 0.992 or rsi7 >= 35.0)


def _add_scalp_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Fast intraday indicators for 15m crypto scalping (Freqtrade Scalp.py + NFI inspired)."""
    required = ("open", "high", "low", "close", "volume")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"스캘핑 OHLCV 데이터에 열이 없습니다: {', '.join(missing)}")
    df = frame.copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="raise")
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"].clip(lower=0.0)

    df["ema9"] = c.ewm(span=9, adjust=False, min_periods=9).mean()
    df["ema21"] = c.ewm(span=21, adjust=False, min_periods=21).mean()
    df["ema_low5"] = l.ewm(span=5, adjust=False, min_periods=5).mean()
    tp = (h + l + c) / 3.0
    v_sum = v.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    df["vwap20"] = ((tp * v).rolling(20, min_periods=10).sum() / v_sum).fillna(df["ema21"])

    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    ag7 = gain.ewm(alpha=1 / 7, min_periods=7, adjust=False).mean()
    al7 = loss.ewm(alpha=1 / 7, min_periods=7, adjust=False).mean()
    rsi7 = 100.0 - 100.0 / (1.0 + ag7 / al7.replace(0.0, np.nan))
    rsi7 = rsi7.mask((al7 == 0) & (ag7 > 0), 100.0).mask((al7 == 0) & (ag7 == 0), 50.0)
    df["rsi7"] = rsi7

    # Stochastic Fast (5, 3) — from GitHub freqtrade-strategies/berlinguyinca/Scalp.py
    low5 = l.rolling(5, min_periods=5).min()
    high5 = h.rolling(5, min_periods=5).max()
    denom5 = (high5 - low5).replace(0.0, np.nan)
    stoch_k = (((c - low5) / denom5) * 100.0).fillna(50.0).clip(0.0, 100.0)
    df["stoch_k"] = stoch_k
    df["stoch_d"] = stoch_k.rolling(3, min_periods=3).mean().fillna(stoch_k)

    bb_mid = c.rolling(20, min_periods=15).mean()
    bb_std = c.rolling(20, min_periods=15).std()
    df["bb_mid"] = bb_mid
    df["bb_upper"] = bb_mid + 2.0 * bb_std
    df["bb_lower"] = bb_mid - 2.0 * bb_std

    df["vol_ma20_prev"] = v.shift(1).rolling(20, min_periods=12).mean()
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["atr14"] = atr14

    # Wilder ADX(14) — avoids dead fee-draining chop (Scalp.py / NFI standard)
    up_move = h.diff()
    down_move = -l.diff()
    pos_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    neg_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    atr_safe = atr14.replace(0.0, np.nan)
    pos_di = 100.0 * pos_dm.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr_safe
    neg_di = 100.0 * neg_dm.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr_safe
    di_sum = (pos_di + neg_di).replace(0.0, np.nan)
    dx = 100.0 * (pos_di - neg_di).abs() / di_sum
    df["adx14"] = dx.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().fillna(20.0)
    return df


def _check_1h_mtf_bias(frame_15m: pd.DataFrame) -> tuple[bool, str]:
    """Derive 1-hour higher-timeframe trend bias directly from 15m candles (zero extra HTTP calls)."""
    if not isinstance(frame_15m.index, pd.DatetimeIndex) or len(frame_15m) < 60:
        return True, "1H 중립"
    try:
        c1h = pd.to_numeric(frame_15m["close"], errors="coerce").resample("1h").last().dropna()
        if len(c1h) < 15:
            return True, "1H 중립"
        ema9 = float(c1h.ewm(span=9, adjust=False).mean().iloc[-1])
        ema21 = float(c1h.ewm(span=21, adjust=False).mean().iloc[-1])
        last_c = float(c1h.iloc[-1])
        if last_c >= ema21 and ema9 >= ema21 * 0.997:
            return True, "1H 상승정렬"
        if last_c >= ema21 * 0.992:
            return True, "1H 지지권"
        return False, "1H 약세역행"
    except Exception:
        return True, "1H 중립"


SCALP_BAR_MINUTES = 15
SCALP_MAX_HOLD_BARS = 16  # 16 * 15m = 4 hours max hold time-stop
SCALP_COOLDOWN_MINUTES = 45
SCALP_MAX_ENTRIES_PER_CYCLE = 2
SCALP_MAX_SPREAD_PCT = 0.20  # Reject illiquid coins with wide bid-ask spread > 0.20%
SCALP_MIN_ATR_PCT = 0.32  # Low-volatility sleep threshold (must clearly exceed fee+spread friction)
SCALP_LOSS_STREAK_LIMIT = 3  # Trigger circuit breaker after 3 consecutive losing exits
SCALP_CIRCUIT_COOLDOWN_MINUTES = 120  # 2-hour cooling-off pause on new entries
STABLECOIN_TICKERS: frozenset[str] = frozenset(
    {"KRW-USDT", "KRW-USDC", "KRW-USDS", "KRW-DAI", "KRW-TUSD", "KRW-FDUSD", "KRW-PYUSD"}
)


def find_scalp_candidate(
    ticker: str,
    name: str,
    frame: pd.DataFrame,
    btc_regime_ok: bool,
    turnover_24h: float = 0.0,
    min_score: int = 62,
    spread_pct: float | None = None,
) -> dict[str, Any] | None:
    """Evaluate a 15m crypto chart for an ultra-short-term scalping entry (Freqtrade/NFI upgraded)."""
    if not btc_regime_ok or len(frame) < 40 or str(ticker).upper() in STABLECOIN_TICKERS:
        return None
    if spread_pct is not None and spread_pct > SCALP_MAX_SPREAD_PCT:
        return None
    df = _add_scalp_indicators(frame)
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
    close = float(cur["close"])
    open_p = float(cur["open"])
    high_p = float(cur["high"])
    low_p = float(cur["low"])
    atr = float(cur["atr14"])
    vol_ma = float(cur["vol_ma20_prev"])
    if close <= 0 or atr <= 0 or vol_ma <= 0:
        return None
    # Low-volatility sleep filter (r/algotrading): skip flat markets where fees + spread eat edge
    atr_pct = (atr / close) * 100.0
    min_atr_needed = max(SCALP_MIN_ATR_PCT, (spread_pct or 0.0) + 0.18)
    if atr_pct < min_atr_needed:
        return None

    rvol = float(cur["volume"]) / vol_ma
    ema9 = float(cur["ema9"])
    ema21 = float(cur["ema21"])
    vwap20 = float(cur["vwap20"])
    rsi7 = float(cur["rsi7"])
    prev_rsi7 = float(prev["rsi7"])
    adx14 = float(cur["adx14"]) if np.isfinite(cur["adx14"]) else 20.0
    stoch_k = float(cur["stoch_k"]) if np.isfinite(cur["stoch_k"]) else 50.0
    stoch_d = float(cur["stoch_d"]) if np.isfinite(cur["stoch_d"]) else 50.0
    prev_k = float(prev["stoch_k"]) if np.isfinite(prev["stoch_k"]) else stoch_k
    prev_d = float(prev["stoch_d"]) if np.isfinite(prev["stoch_d"]) else stoch_d
    bb_lower = float(cur["bb_lower"]) if np.isfinite(cur["bb_lower"]) else close * 0.98
    bar_range = max(high_p - low_p, 1e-9)
    close_pos = (close - low_p) / bar_range

    # Require bullish confirmation candle (no falling-knife catching on red bars)
    if close <= open_p or close_pos < 0.50:
        return None
    # Avoid chasing extreme overbought vertical spikes
    if rsi7 > 76.0:
        return None

    mtf_ok, mtf_label = _check_1h_mtf_bias(frame)
    # Against a 1H downtrend, only allow sharp oversold snapbacks (NFI counter-trend guard)
    is_oversold_snap = bool(prev_rsi7 <= 35.0 and rsi7 > prev_rsi7 + 2.0)
    if not mtf_ok and not is_oversold_snap:
        return None

    score = 0
    tags: list[str] = []

    # 1. Micro-trend EMA9/21, VWAP & 1H MTF alignment (28 pts)
    if ema9 > ema21 and close >= ema9:
        score += 14
        tags.append("EMA9>21 돌파")
    elif close > ema9 and float(prev["close"]) <= float(prev["ema9"]):
        score += 12
        tags.append("EMA9 단기전환")
    elif close >= ema21:
        score += 7
    if close >= vwap20 * 0.998:
        score += 8
        tags.append("VWAP 안착")
    if mtf_ok:
        score += 6
        if mtf_label == "1H 상승정렬":
            tags.append("1H 정배열")

    # 2. Fast RSI(7) + Stochastic Fast K/D momentum (26 pts — Scalp.py inspired)
    if is_oversold_snap:
        score += 18
        tags.append(f"RSI7 과매도반등({rsi7:.0f})")
    elif 42.0 <= rsi7 <= 68.0 and rsi7 > prev_rsi7:
        score += 15
        tags.append(f"RSI7 모멘텀({rsi7:.0f})")
    elif rsi7 > prev_rsi7:
        score += 8
    if prev_k <= prev_d and stoch_k > stoch_d and stoch_k <= 82.0:
        score += 8
        tags.append("StochF 골든")
    elif stoch_k > stoch_d and 25.0 <= stoch_k <= 82.0:
        score += 5

    # 3. Volume surge RVOL & ADX trend energy (28 pts)
    if rvol >= 1.8:
        score += 18
        tags.append(f"거래량폭발 {rvol:.1f}x")
    elif rvol >= 1.35:
        score += 13
        tags.append(f"수급유입 {rvol:.1f}x")
    elif rvol >= 1.15:
        score += 8
    if adx14 >= 22.0:
        score += 10
        tags.append(f"ADX {adx14:.0f}")
    elif adx14 >= 16.0:
        score += 6
    elif adx14 < 12.0:
        score = max(0, score - 6)  # Penalize flat fee-bleeding chop

    # 4. Candle body / Bollinger bounce & tight spread quality (18 pts)
    if close_pos >= 0.72:
        score += 10
        tags.append("강한양봉마감")
    elif close_pos >= 0.55:
        score += 6
    if float(prev["low"]) <= bb_lower * 1.004 or (close > float(prev["high"])):
        score += 8
        tags.append("단기돌파/밴드반등")
    if spread_pct is not None and spread_pct <= 0.08:
        tags.append(f"스프레드 {spread_pct:.2f}%")

    if score < min_score or rvol < 1.15:
        return None

    # Fee-aware noise-resistant scalping brackets: SL -1.0%..-2.2%, TP +1.8%..+4.2%, min R:R 1.7:1
    raw_sl_dist = max(atr * 1.15, close * 0.010)
    sl_dist = min(raw_sl_dist, close * 0.022)
    raw_tp_dist = max(atr * 2.0, sl_dist * 1.75, close * 0.018)
    tp_dist = min(raw_tp_dist, close * 0.042)
    stop_price = close - sl_dist
    target_price = close + tp_dist
    if not (0 < stop_price < close < target_price):
        return None
    round_trip_cost_pct = (BUY_FEE_RATE + SELL_FEE_RATE) * 100.0 + max(float(spread_pct or 0.05), 0.05)
    if (tp_dist / close) * 100.0 < max(1.60, round_trip_cost_pct * 6.0):
        return None

    return {
        "ticker": ticker,
        "name": name,
        "current_price": close,
        "rsi14": rsi7,
        "change_pct": (close / max(float(prev["close"]), 1e-9) - 1.0) * 100.0,
        "stop_price": stop_price,
        "target_price": target_price,
        "turnover_24h": float(turnover_24h),
        "tv_score": int(min(100, score)),
        "tv_tags": ", ".join(tags[:3]) or "15m 스캘핑",
        "scalp_rvol": round(rvol, 2),
        "spread_pct": spread_pct,
        "mtf_bias": mtf_label,
        "adx14": round(adx14, 1),
        "mode": "scalp",
    }


def evaluate_scalp_exit(
    position: dict[str, Any],
    frame: pd.DataFrame,
    *,
    now_ts: datetime,
    max_hold_bars: int = SCALP_MAX_HOLD_BARS,
    bar_minutes: int = SCALP_BAR_MINUTES,
) -> tuple[bool, str, float | None]:
    """Check Freqtrade/NFI 4-stage trailing stop ratchet, momentum exit, and 4h time-stop.

    Returns (should_exit, reason_text, updated_stop_price).
    """
    if frame is None or len(frame) < 25:
        return False, "", None
    df = _add_scalp_indicators(frame)
    cur = df.iloc[-1]
    close = float(cur["close"])
    high_p = float(cur["high"])
    buy_p = float(position["buy_price"])
    stop_p = float(position["stop_price"])
    if buy_p <= 0 or close <= 0:
        return False, "", None

    pnl_pct = (close / buy_p - 1.0) * 100.0
    peak_pct = (high_p / buy_p - 1.0) * 100.0
    best_pct = max(pnl_pct, peak_pct)

    # Fee-aware 4-stage custom_stoploss ladder (ensures net profit after Upbit 0.10% fee + spread)
    new_stop = stop_p
    if best_pct >= 4.0:
        # Stage 4: Lock >= +3.0% profit and trail tightly at -0.6%
        new_stop = max(new_stop, buy_p * 1.030, close * 0.994)
    elif best_pct >= 2.8:
        # Stage 3: Lock >= +1.9% profit and trail at -0.65%
        new_stop = max(new_stop, buy_p * 1.019, close * 0.9935)
    elif best_pct >= 1.8:
        # Stage 2: Lock >= +1.0% profit and trail at -0.65%
        new_stop = max(new_stop, buy_p * 1.010, close * 0.9935)
    elif best_pct >= 1.2:
        # Stage 1: Lock net-of-fee profit (+0.45% gross >= +0.35% net after Upbit fees)
        new_stop = max(new_stop, buy_p * 1.0045)
    updated_stop = new_stop if new_stop > stop_p * 1.0001 else None

    # 1. High-conviction overbought profit take-out ONLY when gain comfortably beats fees (+1.5%+)
    rsi7 = float(cur["rsi7"]) if np.isfinite(cur["rsi7"]) else 50.0
    if rsi7 >= 84.0 and pnl_pct >= 1.50:
        return True, f"스캘핑 과열 익절 (RSI7 {rsi7:.0f} · {pnl_pct:+.2f}%)", updated_stop

    # 2. Time-stop (avoid turning failed scalps into stuck swing positions; -0.35% noise dump removed)
    entry_iso = str(position.get("entry_ts") or "")
    if entry_iso:
        try:
            entry_dt = datetime.fromisoformat(entry_iso)
            if entry_dt.tzinfo is None:
                entry_dt = entry_dt.replace(tzinfo=KST)
            held_minutes = (now_ts - entry_dt).total_seconds() / 60.0
            if held_minutes >= max_hold_bars * bar_minutes:
                return True, f"스캘핑 시간청산 ({int(held_minutes)}분 경과 · {pnl_pct:+.2f}%)", updated_stop
        except ValueError:
            pass

    return False, "", updated_stop


def _add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("open", "high", "low", "close", "volume")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"업비트 OHLCV 데이터에 열이 없습니다: {', '.join(missing)}")
    result = frame.copy()
    for column in required:
        result[column] = pd.to_numeric(result[column], errors="raise")
    close = result["close"]
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    average_gain = gains.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    average_loss = losses.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + strength)
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    result["rsi14"] = rsi
    result["ma20"] = close.rolling(20, min_periods=20).mean()
    result["ma60"] = close.rolling(60, min_periods=60).mean()
    result["volume_ma20_prev"] = result["volume"].shift(1).rolling(
        20, min_periods=20
    ).mean()
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            result["high"] - result["low"],
            (result["high"] - previous_close).abs(),
            (result["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["atr14"] = true_range.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False,
    ).mean()
    return result


def find_candidate(
    ticker: str,
    name: str,
    frame: pd.DataFrame,
    btc_is_bullish: bool,
    turnover_24h: float = 0.0,
    strategy_mode: str = "classic",
    *,
    regime: str | None = None,
    btc_allowed: bool | None = None,
    drop_reason_out: dict[str, Any] | None = None,
    source_bar: str = "confirmed",
    caution_flags: list[str] | None = None,
    check_hist_liquidity: bool = False,
) -> dict[str, Any] | None:
    def _drop(code: str, reason: str, extra: dict[str, Any] | None = None) -> None:
        if drop_reason_out is not None:
            drop_reason_out.update(code=code, reason=reason, **(extra or {}))
        return None

    if strategy_mode == "swing":
        eff_btc_ok = (
            bool(btc_allowed)
            if btc_allowed is not None
            else (regime in {"breakout", "pullback", "range"} if regime is not None else bool(btc_is_bullish))
        )
        if not eff_btc_ok:
            return _drop("btc_block", f"BTC 시장 국면 차단({regime or 'bear'})")
    else:
        if not btc_is_bullish:
            return _drop("btc_block", "BTC 20일선 하회 차단")

    if len(frame) < 70:
        return _drop("missing_bars", f"확정 일봉 부족({len(frame)}/70)")

    avg20_turnover: float | None = None
    if strategy_mode == "swing" and check_hist_liquidity:
        liq_ok, liq_reason, avg20_val = check_coin_historical_liquidity(frame)
        avg20_turnover = round(avg20_val, 2)
        if not liq_ok:
            return _drop("low_liquidity", liq_reason, {"avg20_turnover": avg20_turnover})

    analyzed = _add_indicators(frame)
    today = analyzed.iloc[-1]
    previous = analyzed.iloc[-2]
    recent = analyzed.iloc[-5:]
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
    atr_pct = atr / max(close, 1e-9)
    tv_result = analyze_tv_strategies(frame)
    setup_type = strategy_mode

    if strategy_mode == "tv_modern":
        modern_ok = (
            tv_result.confluence_score >= 65
            and tv_result.supertrend_direction == 1
            and close > float(today["open"])
        )
        if not modern_ok:
            return _drop("tech_miss", "TV 모던 지표 미충족")
        stop_price = tv_result.dynamic_stop
        target_price = tv_result.dynamic_target
    elif strategy_mode == "swing":
        # Walk-forward verified (365d IS/OOS): block pump traps (ATR > 7.5%), cap stop <= 10%,
        # and allow either Pullback Bounce (vol >= 1.2x) OR 20d Breakout (vol >= 1.3x, non-extended).
        if atr_pct > MAX_SWING_ATR_PCT:
            return _drop(
                "volatility_cap",
                f"과변동성 차단(일봉 ATR {atr_pct * 100:.1f}% > {MAX_SWING_ATR_PCT * 100:.1f}%)",
                {"atr_pct": round(atr_pct * 100.0, 2)},
            )
        high20_prev_s = analyzed["high"].shift(1).rolling(20, min_periods=20).max()
        high20_prev = float(high20_prev_s.iloc[-1]) if np.isfinite(high20_prev_s.iloc[-1]) else math.nan

        pb_ok = (
            close > float(today["ma20"])
            and close > float(today["ma60"])
            and float(today["ma20"]) > float(today["ma60"])
            and (
                float(recent["rsi14"].min()) <= 48.0
                or float(recent["low"].min()) <= float(today["ma20"]) * 1.03
            )
            and close > float(today["open"])
            and float(today["rsi14"]) > float(previous["rsi14"])
            and float(today["rsi14"]) <= 74.0
            and float(today["volume"]) >= float(today["volume_ma20_prev"]) * 1.2
        )
        bo_ok = (
            close > float(today["ma20"])
            and math.isfinite(high20_prev)
            and close >= high20_prev * 0.995
            and close <= float(today["ma20"]) * 1.12
            and close > float(today["open"])
            and 52.0 <= float(today["rsi14"]) <= 72.0
            and float(today["volume"]) >= float(today["volume_ma20_prev"]) * 1.3
        )
        if not (pb_ok or bo_ok):
            return _drop("tech_miss", "스윙 눌림(1.2x)·20일돌파(1.3x) 조건 미충족")
        setup_type = "눌림반등" if pb_ok else "20일돌파"
        stop_price = max(close - 1.8 * atr, close * (1.0 - MAX_SWING_STOP_PCT))
        target_price = max(close + 3.0 * atr, close + (close - stop_price) * 1.70)
    else:
        trend_ok = (
            today["close"] > today["ma60"]
            and today["ma20"] > today["ma60"]
        )
        pullback_ok = (
            recent["rsi14"].min() <= 45
            or recent["low"].min() <= today["ma20"] * 1.03
        )
        bounce_ok = (
            today["close"] > today["open"]
            and today["rsi14"] > previous["rsi14"]
            and today["volume"] >= today["volume_ma20_prev"] * 1.5
        )
        stop_price = close - 2 * atr
        target_price = close + 3 * atr
        if not (trend_ok and pullback_ok and bounce_ok):
            return _drop("tech_miss", "추세·눌림·반등·거래량(1.5x) 미충족")

    if not (0 < stop_price < close < target_price):
        return _drop("tech_miss", "손절/목표 가격 범위 오류")
    sepa_score = ""
    ml_win_prob: float | None = None
    kelly_weight_pct: float | None = None
    try:
        rr = (target_price - close) / max(close - stop_price, 1e-6)
        ml_info = predict_symbol_ml("UPBIT", frame, rr_ratio=rr, entry_price=close)
        sepa = ml_info.get("minervini_sepa") or {}
        if sepa:
            sepa_score = f"{sepa.get('passed', 0)}/{sepa.get('total', 8)}"
        ml_win_prob = ml_info.get("win_prob_pct")
        kelly_weight_pct = (ml_info.get("kelly_sizing") or {}).get("recommended_weight_pct")
    except Exception:
        pass
    tags = list(tv_result.active_tags[:3])
    if strategy_mode == "swing":
        bar_tag = "장중돌파" if source_bar == "intraday" else "확정봉"
        tags = [f"스윙:{setup_type}({bar_tag})", f"ATR {atr_pct * 100:.1f}%"] + tags[:1]
        if caution_flags:
            tags.append(f"주의:{','.join(caution_flags[:1])}")
    return {
        "ticker": ticker,
        "name": name,
        "current_price": close,
        "rsi14": float(today["rsi14"]),
        "change_pct": (close / float(previous["close"]) - 1) * 100,
        "stop_price": stop_price,
        "target_price": target_price,
        "turnover_24h": float(turnover_24h),
        "avg20_turnover": avg20_turnover,
        "atr_pct": round(atr_pct * 100.0, 2),
        "setup_type": setup_type,
        "source_bar": source_bar,
        "caution_flags": list(caution_flags or []),
        "tv_score": tv_result.confluence_score,
        "tv_tags": ", ".join(tags[:3]),
        "sepa_score": sepa_score,
        "ml_win_prob": ml_win_prob,
        "kelly_weight_pct": kelly_weight_pct,
    }


def scan_candidates(
    markets: list[dict[str, Any]],
    daily_frames: dict[str, pd.DataFrame],
    btc_is_bullish: bool,
    strategy_mode: str = "classic",
    *,
    regime: str | None = None,
    btc_allowed: bool | None = None,
    drop_stats: dict[str, list[dict[str, Any]]] | None = None,
    source_bar: str = "confirmed",
    check_hist_liquidity: bool = False,
) -> pd.DataFrame:
    candidates: list[dict[str, Any]] = []
    for market in markets:
        ticker = str(market["ticker"])
        frame = daily_frames.get(ticker)
        if frame is None or frame.empty:
            if drop_stats is not None:
                drop_stats.setdefault("missing_bars", []).append(
                    {"ticker": ticker, "name": str(market.get("name", ticker)), "code": "missing_bars", "reason": "일봉 미수신"}
                )
            continue
        drop_info: dict[str, Any] = {}
        result = find_candidate(
            ticker=ticker,
            name=str(market["name"]),
            frame=frame,
            btc_is_bullish=btc_is_bullish,
            turnover_24h=float(market.get("turnover_24h", 0)),
            strategy_mode=strategy_mode,
            regime=regime,
            btc_allowed=btc_allowed,
            drop_reason_out=drop_info if drop_stats is not None else None,
            source_bar=source_bar,
            caution_flags=market.get("caution_flags") if isinstance(market.get("caution_flags"), list) else None,
            check_hist_liquidity=check_hist_liquidity,
        )
        if result is not None:
            candidates.append(result)
        elif drop_stats is not None and drop_info:
            code = str(drop_info.get("code") or "tech_miss")
            drop_stats.setdefault(code, []).append(
                {"ticker": ticker, "name": str(market.get("name", ticker)), **drop_info}
            )
    if strategy_mode == "tv_modern":
        candidates.sort(
            key=lambda item: (item.get("tv_score", 0), item["turnover_24h"]),
            reverse=True,
        )
    else:
        candidates.sort(key=lambda item: item["turnover_24h"], reverse=True)
    return pd.DataFrame(candidates)


def _validated_bar(bar: dict[str, Any], ticker: str) -> dict[str, float]:
    fields = ("open", "high", "low", "close")
    try:
        prices = {field: float(bar[field]) for field in fields}
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{ticker} 확정 일봉 가격 형식이 올바르지 않습니다.") from exc
    if not all(math.isfinite(value) and value > 0 for value in prices.values()):
        raise RuntimeError(f"{ticker} 확정 일봉 가격이 유효하지 않습니다.")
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
    buy_cost = (
        float(position["buy_price"]) * quantity + float(position["buy_fee"])
    )
    price *= 1-position.get("paper_slip",0)
    gross_proceeds = price * quantity
    sell_fee = gross_proceeds * SELL_FEE_RATE
    net_proceeds = gross_proceeds - sell_fee
    realized_pnl = net_proceeds - buy_cost
    return_pct = realized_pnl / buy_cost * 100
    account["cash"] = round(float(account["cash"]) + net_proceeds, 2)
    trade_label = reason if reason in {"손절", "목표익절", "시그널 매도"} else "목표익절"
    account["closed_trades"].append(
        {
            "ticker": ticker,
            "name": position["name"],
            "buy_date": position["buy_date"],
            "sell_date": trade_date,
            "strategy": position.get("strategy","legacy"),
            "buy_price": position["buy_price"],
            "buy_fee": round(float(position.get("buy_fee") or 0.0), 2),
            "sell_price": round(price, 8),
            "shares": quantity,
            "stop_price": position.get("stop_price"),
            "target_price": position.get("target_price"),
            "return_pct": round(return_pct, 4),
            "realized_pnl": round(realized_pnl, 2),
            "reason": trade_label,
            "learning_id": position.get("learning_id"),
            "entry_decision_id": position.get("decision_id"),
            "gpt_shadow": position.get("gpt_shadow"),
        }
    )
    lab.link_closed_trade(
        "UPBIT",
        position.get("learning_id"),
        {
            "sell_date": trade_date,
            "sell_price": round(price, 8),
            "realized_pnl": round(realized_pnl, 2),
            "return_pct": round(return_pct, 4),
            "reason": trade_label,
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
    regime: str = "unknown",
    quote_source: Any | None = None,
    funnel_state: dict[str, Any] | None = None,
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
        account = load_account(path, persist_migration=False)
        if parsed_date < _account_start_date(account):
            return account
        funnel: dict[str, Any] | None = None
        if funnel_state is not None:
            funnel = dict(funnel_state)
            funnel["drops"] = dict(funnel_state.get("drops") or {})
            funnel.setdefault("ai_reviewed", 0)
            funnel.setdefault("ai_approved", 0)
            funnel.setdefault("risk_passed", 0)
            funnel.setdefault("filled", 0)
        if quote_source or funnel is not None:
            if quote_source:
                lab.paper_only()
                broker_executor = None
            if account.get("session",{}).get("day")!=date_key:
                account["session"] = {"day":date_key}
            account["session"].update(
                regime=regime,
                source="UPBIT",
                checked=datetime.now(KST).isoformat(timespec="seconds"),
                last_scan=time.time(),
                candidates=len(candidates),
                frames=len(daily_frames or {}),
                scan_note=(
                    format_funnel_scan_note(funnel)
                    if funnel is not None
                    else f"업비트 확정 일봉 {len(daily_frames or {})}개 · 현재가 확인 후보 {len(candidates)}개"
                ),
            )
            if funnel is not None:
                account["session"].update(
                    total=funnel.get("krw_total"),
                    safety_passed=funnel.get("safety_passed"),
                    liquidity_passed=funnel.get("liquidity_passed"),
                    technical=funnel.get("technical_passed"),
                    intraday_checked=funnel.get("intraday_changed"),
                    cache_hits=funnel.get("cache_hits"),
                    cache_misses=funnel.get("cache_misses"),
                    funnel_stages=funnel,
                )
        last_date = account["last_updated_date"]
        same_day_rescan = last_date == date_key and force_rescan
        if last_date == date_key and not force_rescan:
            LOGGER.info("업비트 가상계좌 %s 업데이트가 이미 완료되었습니다.", date_key)
            return account
        if last_date and date_key < last_date:
            raise ValueError(f"업비트 계좌는 과거 날짜로 갱신할 수 없습니다: {last_date} 이후 날짜를 사용하세요.")

        if not same_day_rescan or quote_source is not None:
            for ticker, position in list(account["holdings"].items()):
                if ticker not in daily_bars:
                    if quote_source is not None:
                        LOGGER.warning("%s 실시간 시세 미확인으로 해당 종목 감시만 보류합니다.", ticker)
                        continue
                    raise RuntimeError(f"{ticker} 당일 일봉 데이터가 누락되어 업데이트를 중단합니다.")
                prices = _validated_bar(daily_bars[ticker], ticker)
                stop_price = float(position["stop_price"])
                target_price = float(position["target_price"])
                closed_info: dict[str, Any] | None = None
                if prices["low"] <= stop_price:
                    fill_price = prices["open"] if prices["open"] < stop_price else stop_price
                    closed_info = _close_position(account, ticker, position, date_key, fill_price, "손절")
                elif quote_source and position.get("review_after",0)>time.time():
                    position["current_price"] = prices["close"]
                    continue
                elif prices["high"] >= target_price:
                    fill_price = (
                        prices["open"] if prices["open"] > target_price else target_price
                    )
                    exit_check = evaluate_gpt_exit_candidate_sync(
                        market="UPBIT", symbol=ticker, name=str(position.get("name", ticker)),
                        price=fill_price, buy_price=float(position["buy_price"]),
                        exit_signal="Astra가 승인한 매수 당시 목표가 도달",
                        tv_score=position.get("tv_score"), ohlcv=(daily_frames or {}).get(ticker),
                        caller_source="UPBIT_PAPER_EXIT", feedback=outcome_context("UPBIT",account),
                    )
                    dec_px = fill_price
                    recheck_ok = True
                    if quote_source:
                        position["review_after"]=time.time()+1800
                        position["current_price"]=prices["close"]
                        if exit_check.approved:
                            latest = swing_quotes(quote_source,[ticker]).get(ticker)
                            if not latest or latest < target_price:
                                recheck_ok = False
                            else:
                                fill_price = latest
                    sell_rec = lab.build_decision_record(
                        market="UPBIT",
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
                    )
                    account.setdefault("ai_decisions", []).append(sell_rec)
                    lab.annotate(account, date_key, account.get("session", {}).get("regime", "unknown"), dec_px, market="UPBIT")
                    if exit_check.approved and not recheck_ok:
                        continue
                    if exit_check.approved:
                        closed_info = _close_position(account, ticker, position, date_key, fill_price, "목표익절")
                        lab.link_closed_trade("UPBIT", position.get("learning_id"), {"sell_date": date_key, "sell_price": fill_price, "exit_decision_id": sell_rec["decision_id"], "reason": "목표익절"})
                    else:
                        position["current_price"] = prices["close"]
                else:
                    sig_exit, sig_reason = (False, "")
                    if not same_day_rescan and enable_signal_exit and daily_frames and ticker in daily_frames:
                        from live_executor import evaluate_chart_sell_signal

                        sig_exit, sig_reason = evaluate_chart_sell_signal(daily_frames[ticker])
                        age = (parsed_date - datetime.strptime(position["buy_date"], "%Y%m%d").date()).days
                        if age >= 10:
                            sig_exit, sig_reason = True, f"스윙 {age}일 경과 · 추세 유지 여부 재평가"
                    if sig_exit:
                        exit_check = evaluate_gpt_exit_candidate_sync(
                            market="UPBIT", symbol=ticker, name=str(position.get("name", ticker)),
                            price=prices["close"], buy_price=float(position["buy_price"]),
                            exit_signal=sig_reason, tv_score=position.get("tv_score"),
                            ohlcv=(daily_frames or {}).get(ticker), caller_source="UPBIT_PAPER_EXIT", feedback=outcome_context("UPBIT",account),
                        )
                        dec_px = prices["close"]
                        recheck_ok = True
                        if quote_source:
                            position["review_after"] = time.time() + 1800
                            if exit_check.approved:
                                latest = swing_quotes(quote_source,[ticker]).get(ticker)
                                if not latest:
                                    recheck_ok = False
                                else:
                                    prices["close"] = latest
                        sell_rec = lab.build_decision_record(
                            market="UPBIT",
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
                        lab.annotate(account, date_key, account.get("session", {}).get("regime", "unknown"), dec_px, market="UPBIT")
                        if exit_check.approved and not recheck_ok:
                            continue
                        if exit_check.approved:
                            closed_info = _close_position(
                                account, ticker, position, date_key, prices["close"],
                                "시그널 매도", detail_reason=sig_reason,
                            )
                            lab.link_closed_trade("UPBIT", position.get("learning_id"), {"sell_date": date_key, "sell_price": prices["close"], "exit_decision_id": sell_rec["decision_id"], "reason": sig_reason})
                        else:
                            position["current_price"] = prices["close"]
                    else:
                        position["current_price"] = prices["close"]
                if closed_info is not None and broker_executor is not None:
                    b_rec = broker_executor(
                        market="UPBIT",
                        symbol=ticker,
                        name=closed_info["name"],
                        side="SELL",
                        price=closed_info["price"],
                        quantity=closed_info["shares"],
                        source="UPBIT_BOT",
                        signal_reason=closed_info["reason"],
                        idempotency_key=f"UPBIT:{date_key}:{ticker}:SELL",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]
        else:
            for ticker, position in account["holdings"].items():
                if ticker in daily_bars:
                    prices = _validated_bar(daily_bars[ticker], ticker)
                    position["current_price"] = prices["close"]

        if not candidates.empty:
            ordered_candidates = candidates.sort_values(
                "turnover_24h",
                ascending=False,
                kind="stable",
            )
            if quote_source:
                ordered_candidates = candidates
            def _inc_drop(key: str) -> None:
                if funnel is not None:
                    funnel["drops"][key] = int(funnel["drops"].get(key, 0)) + 1

            review_attempts=0
            for _, candidate in ordered_candidates.iterrows():
                if quote_source and review_attempts>=2:
                    break
                today_logs = [r for r in account["trade_logs"] if (r.get("trade_date") or str(r.get("timestamp",""))[:10].replace("-","")) == date_key]
                if len(today_logs) + len(account["holdings"]) + 2 > 15:
                    _inc_drop("risk_blocked")
                    break
                if any(r["ticker"] == str(candidate["ticker"]) for r in today_logs):
                    _inc_drop("risk_blocked")
                    continue
                if len(account["holdings"]) >= MAX_HOLDINGS:
                    _inc_drop("risk_blocked")
                    break
                ticker = str(candidate["ticker"])
                if ticker in account["holdings"]:
                    continue
                if quote_source:
                    from session_watch import can_review
                    checks = account["session"].setdefault("buy_checks",{})
                    if not can_review(checks.get(ticker),float(candidate["current_price"]),time.time()):
                        _inc_drop("rereview_wait")
                        lab.record_candidate_event(market="UPBIT", day=date_key, ticker=ticker, name=str(candidate.get("name", ticker)), stage="pre_astra", status="rereview_wait", reason="재심사 조건 미충족(90분·1% 변동 대기)", price=float(candidate["current_price"]))
                        continue
                close_price = float(candidate["current_price"])
                stop_price = float(candidate["stop_price"])
                target_price = float(candidate["target_price"])
                if not all(
                    math.isfinite(value) and value > 0
                    for value in (close_price, stop_price, target_price)
                ) or not stop_price < close_price < target_price:
                    _inc_drop("risk_blocked")
                    if quote_source or funnel is not None:
                        lab.record_candidate_event(market="UPBIT", day=date_key, ticker=ticker, name=str(candidate.get("name", ticker)), stage="pre_astra", status="invalid_levels", reason="가격/손절/목표 범위 오류", price=close_price if math.isfinite(close_price) else None, stop=stop_price if math.isfinite(stop_price) else None, target=target_price if math.isfinite(target_price) else None)
                    LOGGER.warning("%s: 유효하지 않은 진입 가격으로 매수를 건너뜁니다.", ticker)
                    continue
                slots_left = MAX_HOLDINGS - len(account["holdings"])
                allocation = min(
                    float(account["cash"]) / slots_left,
                    INITIAL_CAPITAL * 0.2,
                )
                group = lab.group_for("UPBIT",ticker,candidate)
                state_name = account.get("session",{}).get("regime","unknown")
                if quote_source:
                    allocation = lab.allowance(account,"UPBIT",date_key,ticker,close_price,stop_price,
                                               allocation,state_name,group)
                    allocation *= float(candidate.get("_risk_scale",1))
                    if allocation<=0:
                        _inc_drop("risk_blocked")
                        lab.record_candidate_event(
                            market="UPBIT",
                            day=date_key,
                            ticker=ticker,
                            name=str(candidate.get("name", ticker)),
                            stage="risk_check",
                            status="risk_blocked",
                            reason=f"위험검사 차단(배분 0 · 국면={state_name} · 그룹={group})",
                            price=close_price,
                            stop=stop_price,
                            target=target_price,
                        )
                        continue
                quantity = math.floor(
                    allocation / (close_price * (1 + BUY_FEE_RATE)) * 100_000_000
                ) / 100_000_000
                if quantity <= 0:
                    _inc_drop("risk_blocked")
                    continue
                gross_cost = close_price * quantity
                buy_fee = gross_cost * BUY_FEE_RATE
                if gross_cost + buy_fee > allocation + 1e-8:
                    quantity = math.floor(
                        (allocation / (close_price * (1 + BUY_FEE_RATE)) - 1e-8)
                        * 100_000_000
                    ) / 100_000_000
                    gross_cost = close_price * quantity
                    buy_fee = gross_cost * BUY_FEE_RATE
                if quantity <= 0:
                    _inc_drop("risk_blocked")
                    continue
                if funnel is not None:
                    funnel["risk_passed"] = int(funnel.get("risk_passed", 0)) + 1
                name = str(candidate.get("name", ticker))
                tv_score = candidate.get("tv_score")
                tv_tags = str(candidate.get("tv_tags", "") or "").strip()
                caution_list = candidate.get("caution_flags") if isinstance(candidate.get("caution_flags"), list) else []
                caution_ctx = f"업비트주의경보={','.join(caution_list)} · " if caution_list else ""
                ai_kwargs: dict[str, Any] = {
                    "market": "UPBIT",
                    "action": "BUY",
                    "symbol": ticker,
                    "name": name,
                    "price": close_price,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "tv_score": int(tv_score) if tv_score is not None and pd.notna(tv_score) else None,
                    "extra_context": caution_ctx + tv_tags,
                    "deep_analysis": True,
                    "caller_source": "UPBIT_PAPER_BOT",
                }
                if ai_evaluator is None:
                    ai_kwargs["ohlcv"] = (daily_frames or {}).get(ticker)
                    ai_kwargs["feedback"] = outcome_context("UPBIT",account)
                if quote_source:
                    ai_kwargs["regime"] = state_name
                    ai_kwargs["extra_context"] = f"시장={lab.STYLES.get(state_name, state_name)} · " + ai_kwargs["extra_context"]
                decision_price = close_price
                ai_check = (ai_evaluator or evaluate_trade_candidate_sync)(**ai_kwargs)
                if funnel is not None:
                    funnel["ai_reviewed"] = int(funnel.get("ai_reviewed", 0)) + 1
                status = ((ai_check.details or {}).get("gpt_primary") or {}).get("status")
                hit_limit = False
                if quote_source is not None:
                    review_attempts+=1
                    if status not in {"limit","unavailable","error"} or ai_check.approved:
                        checks[ticker]=dict(at=time.time(),price=close_price,count=checks.get(ticker,{}).get("count",0)+1)
                    if status=="limit":
                        _inc_drop("ai_limited")
                        account["session"]["scan_note"] += " · 심사 한도 대기"
                        hit_limit = True
                    elif status in {"unavailable", "error"} and not ai_check.approved:
                        _inc_drop("ai_error")
                post_approve_no_fill = False
                if not hit_limit and ai_check.approved and quote_source is not None:
                    try:
                        latest = coin_book(quote_source,ticker)
                    except Exception:
                        latest = None
                    px,cap = lab.quote_fill("UPBIT",latest,"BUY",allocation)
                    revised = reprice_buy(px,close_price,stop_price,target_price,cap,BUY_FEE_RATE,8) if cap>=5000 else None
                    if revised:
                        close_price,quantity,gross_cost,buy_fee = revised
                    else:
                        post_approve_no_fill = True
                        _inc_drop("no_fill")
                        ai_check = type(ai_check)(False,ai_check.score,"승인 후 시세·가격 범위 재확인 실패 · 미체결",
                                                 ai_check.model,False,ai_check.details)
                if not hit_limit and not post_approve_no_fill:
                    if not ai_check.skipped and ai_check.approved:
                        if funnel is not None:
                            funnel["ai_approved"] = int(funnel.get("ai_approved", 0)) + 1
                    elif not ai_check.skipped and status not in {"limit", "unavailable", "error"}:
                        _inc_drop("ai_rejected")
                cand_tv_score = int(tv_score) if tv_score is not None and pd.notna(tv_score) else None
                cand_ml_prob = float(candidate["ml_win_prob"]) if candidate.get("ml_win_prob") is not None and pd.notna(candidate.get("ml_win_prob")) else None
                learn_id = f"UPBIT:{ticker}:{date_key}:{close_price:.8f}" if (not ai_check.skipped and ai_check.approved and not hit_limit) else None
                buy_rec = lab.build_decision_record(
                    market="UPBIT",
                    ticker=ticker,
                    name=name,
                    action="BUY",
                    ai_decision=ai_check,
                    decision_price=decision_price,
                    entry_price=close_price,
                    stop_price=stop_price,
                    target_price=target_price,
                    lab_day=date_key,
                    regime=state_name,
                    learning_id=learn_id,
                    tv_score=cand_tv_score,
                    tv_tags=tv_tags,
                    ml_win_prob=cand_ml_prob,
                    extra_input={
                        "setup_type": candidate.get("setup_type"),
                        "source_bar": candidate.get("source_bar"),
                        "atr_pct": candidate.get("atr_pct"),
                        "avg20_turnover": candidate.get("avg20_turnover"),
                        "caution_flags": caution_list or None,
                    },
                )
                account.setdefault("ai_decisions", []).append(buy_rec)
                lab.annotate(account, date_key, state_name, decision_price, market="UPBIT")
                if hit_limit:
                    break
                if not ai_check.skipped:
                    if not ai_check.approved:
                        LOGGER.info("코인 AI 필터 거절(%s): %s", ticker, ai_check.reason)
                        continue
                else:
                    LOGGER.warning("Astra 판정이 생략되어 업비트 신규 진입을 보류합니다: %s", ticker)
                    continue

                if funnel is not None:
                    funnel["filled"] = int(funnel.get("filled", 0)) + 1

                account["cash"] = round(
                    float(account["cash"]) - gross_cost - buy_fee,
                    2,
                )
                holding_record: dict[str, Any] = {
                    "ticker": ticker,
                    "name": name,
                    "buy_date": date_key,
                    "strategy": "swing",
                    "buy_price": close_price,
                    "entry_price": decision_price,
                    "shares": quantity,
                    "buy_fee": round(buy_fee, 2),
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "current_price": close_price,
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
                if quote_source:
                    holding_record.update(risk_group=group,regime=state_name,paper_slip=lab.COST["UPBIT"][2])
                account["holdings"][ticker] = holding_record
                lab.link_fill("UPBIT", buy_rec["decision_id"], learn_id, {"fill_status": "filled", "trade_date": date_key, "fill_price": close_price, "quantity": quantity, "buy_fee": round(buy_fee, 2)})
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
                        market="UPBIT",
                        symbol=ticker,
                        name=name,
                        side="BUY",
                        price=close_price,
                        quantity=quantity,
                        krw_amount=gross_cost,
                        source="UPBIT_BOT",
                        signal_reason=entry_reason,
                        idempotency_key=f"UPBIT:{date_key}:{ticker}:BUY",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]

        equity = float(account["cash"]) + sum(
            float(position["current_price"]) * float(position["shares"])
            for position in account["holdings"].values()
        )
        snapshot = {
            "date": date_key,
            "equity": round(equity, 2),
            "return_pct": round(
                (equity / float(account["initial_capital"]) - 1) * 100,
                4,
            ),
        }
        if account["history"] and account["history"][-1].get("date") == date_key:
            account["history"][-1] = snapshot
        else:
            account["history"].append(snapshot)
        account["active_strategy_mode"] = "swing"
        account["last_updated_date"] = date_key
        if funnel is not None:
            account.setdefault("session", {}).update(
                funnel_stages=funnel,
                scan_note=format_funnel_scan_note(funnel),
                candidates=funnel.get("quote_passed", len(candidates)),
                technical=funnel.get("technical_passed", 0),
                ai_reviewed=funnel.get("ai_reviewed", 0),
                filled=funnel.get("filled", 0),
            )
        if quote_source:
            lab.mark(account)
        _save_account(account, path)
        if quote_source:
            lab.archive("UPBIT",account,date_key)
        return account


def scan_scalp_candidates(
    markets: list[dict[str, Any]],
    intraday_frames: dict[str, pd.DataFrame],
    btc_regime_ok: bool,
    min_score: int = 62,
    spreads: dict[str, float] | None = None,
) -> pd.DataFrame:
    candidates: list[dict[str, Any]] = []
    spread_map = spreads or {}
    for market in markets:
        ticker = str(market["ticker"])
        frame = intraday_frames.get(ticker)
        if frame is None or frame.empty:
            continue
        res = find_scalp_candidate(
            ticker=ticker,
            name=str(market["name"]),
            frame=frame,
            btc_regime_ok=btc_regime_ok,
            turnover_24h=float(market.get("turnover_24h", 0)),
            min_score=min_score,
            spread_pct=spread_map.get(ticker.upper()),
        )
        if res is not None:
            candidates.append(res)
    candidates.sort(
        key=lambda item: (item.get("tv_score", 0), item.get("scalp_rvol", 0.0), item["turnover_24h"]),
        reverse=True,
    )
    return pd.DataFrame(candidates)


def _recently_exited_cooldown(
    account: dict[str, Any],
    ticker: str,
    now_ts: datetime,
    cooldown_minutes: int = SCALP_COOLDOWN_MINUTES,
) -> bool:
    for event in reversed(account.get("trade_logs", [])[-30:]):
        if event.get("ticker") != ticker:
            continue
        if event.get("side") not in {"손절", "목표익절", "시그널 매도"}:
            continue
        ts_raw = str(event.get("timestamp") or "")
        try:
            ev_dt = datetime.fromisoformat(ts_raw)
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=KST)
            if (now_ts - ev_dt).total_seconds() < cooldown_minutes * 60:
                return True
        except ValueError:
            continue
        break
    return False


def _scalp_circuit_breaker_active(
    account: dict[str, Any],
    now_ts: datetime,
    *,
    streak_limit: int = SCALP_LOSS_STREAK_LIMIT,
    cooldown_minutes: int = SCALP_CIRCUIT_COOLDOWN_MINUTES,
) -> tuple[bool, str]:
    """Pause new scalping entries for 2 hours after 3 consecutive losing exits (open exits still run)."""
    # 1. Check persisted circuit-breaker expiry first
    until_raw = str(account.get("scalp_circuit_until") or "")
    if until_raw:
        try:
            until_dt = datetime.fromisoformat(until_raw)
            if until_dt.tzinfo is None:
                until_dt = until_dt.replace(tzinfo=KST)
            if now_ts < until_dt:
                return True, f"연속 손절 냉각기 가동 중 ({until_dt.strftime('%H:%M KST')}까지 신규진입 휴식)"
        except ValueError:
            pass

    # 2. Check latest consecutive closed scalp exits inside recent 12h window
    exit_events = [
        ev
        for ev in reversed(account.get("trade_logs", [])[-30:])
        if ev.get("side") in {"손절", "목표익절", "시그널 매도"} and ev.get("realized_pnl") is not None
    ]
    if len(exit_events) < streak_limit:
        return False, ""

    loss_streak = 0
    latest_loss_dt: datetime | None = None
    for ev in exit_events[:streak_limit]:
        pnl_v = float(ev.get("realized_pnl") or 0.0)
        if pnl_v < 0:
            loss_streak += 1
            if latest_loss_dt is None:
                try:
                    dt = datetime.fromisoformat(str(ev.get("timestamp") or ""))
                    latest_loss_dt = dt if dt.tzinfo is not None else dt.replace(tzinfo=KST)
                except ValueError:
                    latest_loss_dt = now_ts
        else:
            break

    if loss_streak >= streak_limit and latest_loss_dt is not None:
        until_dt = latest_loss_dt + timedelta(minutes=cooldown_minutes)
        if now_ts < until_dt:
            account["scalp_circuit_until"] = until_dt.isoformat(timespec="minutes")
            return True, f"연속 {loss_streak}회 손절 냉각기 발동 ({until_dt.strftime('%H:%M KST')}까지 휴식)"
    return False, ""


def update_scalp_account(
    bar_timestamp: datetime,
    candidates: pd.DataFrame,
    latest_bars: dict[str, dict[str, Any]],
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    ai_evaluator: Any | None = None,
    intraday_frames: dict[str, pd.DataFrame] | None = None,
    broker_executor: Any | None = None,
    force_rescan: bool = False,
    max_entries_per_cycle: int = SCALP_MAX_ENTRIES_PER_CYCLE,
) -> dict[str, Any]:
    """Apply one 15-minute ultra-short-term scalping cycle (exits, trailing stop, entries)."""
    bar_dt = bar_timestamp if bar_timestamp.tzinfo is not None else bar_timestamp.replace(tzinfo=KST)
    bar_dt = bar_dt.astimezone(KST)
    bar_key = bar_dt.isoformat(timespec="minutes")
    date_key = bar_dt.strftime("%Y%m%d")
    cycle_id = bar_dt.strftime("%Y%m%d_%H%M")
    path = Path(data_path)

    account = load_account(path)
    if bar_dt.date() < _account_start_date(account):
        return account

    with _account_lock(path):
        account = load_account(path, persist_migration=False)
        if bar_dt.date() < _account_start_date(account):
            return account
        if account.get("last_scalp_bar") == bar_key and not force_rescan:
            LOGGER.info("업비트 스캘핑 %s 15분봉 업데이트가 이미 완료되었습니다.", bar_key)
            return account

        # 1. Process exits & trailing stops on all open positions
        for ticker, position in list(account["holdings"].items()):
            if ticker not in latest_bars:
                continue
            prices = _validated_bar(latest_bars[ticker], ticker)
            stop_price = float(position["stop_price"])
            target_price = float(position["target_price"])
            closed_info: dict[str, Any] | None = None

            if prices["low"] <= stop_price:
                fill_price = prices["open"] if prices["open"] < stop_price else stop_price
                is_profit_stop = fill_price >= float(position["buy_price"]) * 1.001
                closed_info = _close_position(
                    account,
                    ticker,
                    position,
                    date_key,
                    fill_price,
                    "목표익절" if is_profit_stop else "손절",
                    detail_reason="스캘핑 트레일링 익절" if is_profit_stop else "스캘핑 타이트 손절",
                )
            elif prices["high"] >= target_price:
                fill_price = prices["open"] if prices["open"] > target_price else target_price
                exit_check = evaluate_gpt_exit_candidate_sync(
                    market="UPBIT", symbol=ticker, name=str(position.get("name", ticker)),
                    price=fill_price, buy_price=float(position["buy_price"]),
                    exit_signal="15분 스캘핑 목표가 도달",
                    tv_score=position.get("tv_score"), ohlcv=(intraday_frames or {}).get(ticker),
                    caller_source="UPBIT_SCALP_EXIT",
                )
                account.setdefault("ai_decisions", []).append({
                    "timestamp": datetime.now(KST).isoformat(timespec="seconds"),
                    "ticker": ticker, "name": str(position.get("name", ticker)),
                    "action": "SELL", "approved": exit_check.approved,
                    "score": exit_check.score, "reason": exit_check.reason,
                    "model": exit_check.model, "gpt_shadow": (exit_check.details or {}).get("gpt_primary") or (exit_check.details or {}).get("gpt_shadow"),
                })
                account["ai_decisions"] = account["ai_decisions"][-100:]
                if exit_check.approved:
                    closed_info = _close_position(
                        account, ticker, position, date_key, fill_price, "목표익절",
                        detail_reason="스캘핑 단기 목표익절",
                    )
                else:
                    position["current_price"] = prices["close"]
            else:
                frame = (intraday_frames or {}).get(ticker)
                sig_exit, sig_reason, new_stop = evaluate_scalp_exit(
                    position,
                    frame,
                    now_ts=bar_dt,
                )
                if new_stop is not None:
                    position["stop_price"] = round(new_stop, 8)
                if sig_exit:
                    exit_check = evaluate_gpt_exit_candidate_sync(
                        market="UPBIT", symbol=ticker, name=str(position.get("name", ticker)),
                        price=prices["close"], buy_price=float(position["buy_price"]),
                        exit_signal=sig_reason, tv_score=position.get("tv_score"),
                        ohlcv=frame, caller_source="UPBIT_SCALP_EXIT",
                    )
                    account.setdefault("ai_decisions", []).append({
                        "timestamp": datetime.now(KST).isoformat(timespec="seconds"),
                        "ticker": ticker, "name": str(position.get("name", ticker)),
                        "action": "SELL", "approved": exit_check.approved,
                        "score": exit_check.score, "reason": exit_check.reason,
                        "model": exit_check.model, "gpt_shadow": (exit_check.details or {}).get("gpt_primary") or (exit_check.details or {}).get("gpt_shadow"),
                    })
                    account["ai_decisions"] = account["ai_decisions"][-100:]
                    if exit_check.approved:
                        closed_info = _close_position(
                            account, ticker, position, date_key, prices["close"],
                            "시그널 매도", detail_reason=sig_reason,
                        )
                    else:
                        position["current_price"] = prices["close"]
                else:
                    position["current_price"] = prices["close"]

            if closed_info is not None and broker_executor is not None:
                b_rec = broker_executor(
                    market="UPBIT",
                    symbol=ticker,
                    name=closed_info["name"],
                    side="SELL",
                    price=closed_info["price"],
                    quantity=closed_info["shares"],
                    source="UPBIT_SCALP_BOT",
                    signal_reason=closed_info["reason"],
                    idempotency_key=f"UPBIT:{cycle_id}:{ticker}:SELL",
                )
                account.setdefault("broker_orders", []).append(b_rec)
                account["broker_orders"] = account["broker_orders"][-100:]

        # 2. Check consecutive-loss circuit breaker before opening any new scalp positions
        circuit_on, circuit_msg = _scalp_circuit_breaker_active(account, bar_dt)
        if circuit_on:
            LOGGER.warning("업비트 스캘핑 %s", circuit_msg)
        else:
            account.pop("scalp_circuit_until", None)

        # 3. Process fast scalping entries (skipped during circuit-breaker cooldown; exits above always run)
        entries_done = 0
        if not circuit_on and not candidates.empty:
            for _, candidate in candidates.iterrows():
                if len(account["holdings"]) >= MAX_HOLDINGS or entries_done >= max_entries_per_cycle:
                    break
                ticker = str(candidate["ticker"])
                if ticker in account["holdings"]:
                    continue
                if _recently_exited_cooldown(account, ticker, bar_dt):
                    LOGGER.info("스캘핑 재진입 쿨다운 적용(%s)", ticker)
                    continue
                close_price = float(candidate["current_price"])
                stop_price = float(candidate["stop_price"])
                target_price = float(candidate["target_price"])
                if not all(
                    math.isfinite(v) and v > 0 for v in (close_price, stop_price, target_price)
                ) or not stop_price < close_price < target_price:
                    continue

                slots_left = MAX_HOLDINGS - len(account["holdings"])
                allocation = min(
                    float(account["cash"]) / slots_left,
                    INITIAL_CAPITAL * 0.2,
                )
                quantity = math.floor(
                    allocation / (close_price * (1 + BUY_FEE_RATE)) * 100_000_000
                ) / 100_000_000
                if quantity <= 0:
                    continue
                gross_cost = close_price * quantity
                buy_fee = gross_cost * BUY_FEE_RATE
                if gross_cost + buy_fee > allocation + 1e-8:
                    quantity = math.floor(
                        (allocation / (close_price * (1 + BUY_FEE_RATE)) - 1e-8)
                        * 100_000_000
                    ) / 100_000_000
                    gross_cost = close_price * quantity
                    buy_fee = gross_cost * BUY_FEE_RATE
                if quantity <= 0:
                    continue

                name = str(candidate.get("name", ticker))
                tv_score = candidate.get("tv_score")
                tv_tags = str(candidate.get("tv_tags", "") or "").strip()
                ai_kwargs: dict[str, Any] = {
                    "market": "UPBIT",
                    "action": "BUY",
                    "symbol": ticker,
                    "name": name,
                    "price": close_price,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "tv_score": int(tv_score) if tv_score is not None and pd.notna(tv_score) else None,
                    "extra_context": f"15분봉 초단타 스캘핑 · {tv_tags}",
                    "caller_source": "UPBIT_PAPER_SCALPER",
                    "deep_analysis": True,
                }
                if ai_evaluator is None:
                    ai_kwargs["ohlcv"] = (intraday_frames or {}).get(ticker)
                    ai_kwargs["allow_local_fallback"] = True
                ai_check = (ai_evaluator or evaluate_trade_candidate_sync)(**ai_kwargs)
                if not ai_check.skipped:
                    account.setdefault("ai_decisions", []).append(
                        {
                            "timestamp": datetime.now(KST).isoformat(timespec="seconds"),
                            "ticker": ticker,
                            "name": name,
                            "action": "BUY",
                            "approved": ai_check.approved,
                            "score": ai_check.score,
                            "reason": ai_check.reason,
                            "model": ai_check.model,
                            "gpt_shadow": (ai_check.details or {}).get("gpt_primary") or (ai_check.details or {}).get("gpt_shadow"),
                            "gemini_advisory": (ai_check.details or {}).get("gemini_advisory"),
                            "entry_price": close_price,
                            "stop_price": stop_price,
                            "target_price": target_price,
                        }
                    )
                    account["ai_decisions"] = account["ai_decisions"][-100:]
                    if not ai_check.approved:
                        LOGGER.info("스캘핑 AI 필터 거절(%s): %s", ticker, ai_check.reason)
                        continue
                else:
                    LOGGER.warning("Astra 판정이 생략되어 업비트 스캘핑 진입을 보류합니다: %s", ticker)
                    continue

                account["cash"] = round(float(account["cash"]) - gross_cost - buy_fee, 2)
                holding_record: dict[str, Any] = {
                    "ticker": ticker,
                    "name": name,
                    "buy_date": date_key,
                    "entry_ts": bar_dt.isoformat(timespec="seconds"),
                    "buy_price": close_price,
                    "shares": quantity,
                    "buy_fee": round(buy_fee, 2),
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "current_price": close_price,
                    "mode": "scalp",
                }
                if tv_score is not None and pd.notna(tv_score):
                    holding_record["tv_score"] = int(tv_score)
                if tv_tags:
                    holding_record["tv_tags"] = tv_tags
                if not ai_check.skipped:
                    holding_record["ai_score"] = ai_check.score
                    holding_record["ai_reason"] = ai_check.reason
                    holding_record["gpt_shadow"] = (ai_check.details or {}).get("gpt_shadow")
                    holding_record["learning_id"] = f"UPBIT:{ticker}:{date_key}:{close_price:.8f}"
                account["holdings"][ticker] = holding_record
                entries_done += 1

                reason_parts = ["⚡ 15m 스캘핑 진입"]
                if tv_score is not None and pd.notna(tv_score) and tv_tags:
                    reason_parts.append(f"{int(tv_score)}점 ({tv_tags})")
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
                        market="UPBIT",
                        symbol=ticker,
                        name=name,
                        side="BUY",
                        price=close_price,
                        quantity=quantity,
                        krw_amount=gross_cost,
                        source="UPBIT_SCALP_BOT",
                        signal_reason=entry_reason,
                        idempotency_key=f"UPBIT:{cycle_id}:{ticker}:BUY",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]

        # 3. Update daily equity curve smoothly in-place for today's date_key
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
        account["last_scalp_bar"] = bar_key
        account["active_strategy_mode"] = "scalp"
        _save_account(account, path)
        return account


def run_scalp_update(
    api: UpbitPublicAPI | None = None,
    data_path: str | Path = DEFAULT_DATA_PATH,
    as_of: datetime | None = None,
    force_rescan: bool = False,
    bar_minutes: int = SCALP_BAR_MINUTES,
) -> dict[str, Any]:
    """Run one 15-minute ultra-short-term crypto scalping scan & trade cycle."""
    exchange = api or UpbitPublicAPI()
    now = as_of or datetime.now(KST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    else:
        now = now.astimezone(KST)

    btc_intraday = closed_minute_candles(
        exchange.get_minute_ohlcv(KRW_BTC, minutes=bar_minutes, count=160),
        minutes=bar_minutes,
        as_of=now,
    )
    if btc_intraday.empty:
        raise RuntimeError(f"BTC 확정 {bar_minutes}분봉 데이터를 찾지 못했습니다.")
    latest_bar_ts = btc_intraday.index[-1].to_pydatetime()
    bar_key = latest_bar_ts.isoformat(timespec="minutes")
    account = load_account(data_path)
    if latest_bar_ts.date() < _account_start_date(account):
        LOGGER.info("업비트 스캘핑 시작 기준일 이전이므로 업데이트를 생략합니다.")
        return account
    if account.get("last_scalp_bar") == bar_key and not force_rescan:
        LOGGER.info("업비트 스캘핑 %s 15분봉이 이미 반영되었습니다.", bar_key)
        return account

    markets = exchange.get_top_markets(limit=25)
    spreads: dict[str, float] = {}
    if hasattr(exchange, "get_orderbook_spreads"):
        spreads = exchange.get_orderbook_spreads([str(m["ticker"]) for m in markets])
    btc_ok = _scalp_btc_regime_ok(btc_intraday)
    frames: dict[str, pd.DataFrame] = {KRW_BTC: btc_intraday}
    bars: dict[str, dict[str, Any]] = {KRW_BTC: btc_intraday.iloc[-1].to_dict()}

    # Always inspect held coins first so stop/target/trailing/time-stop exits fire promptly
    target_tickers: list[dict[str, Any]] = list(markets)
    known = {str(m["ticker"]) for m in target_tickers}
    for held_t, held_pos in account.get("holdings", {}).items():
        if held_t not in known:
            target_tickers.append({"ticker": held_t, "name": held_pos.get("name", held_t), "turnover_24h": 0.0})

    for market in target_tickers:
        ticker = str(market["ticker"])
        if ticker == KRW_BTC:
            continue
        try:
            frame = closed_minute_candles(
                exchange.get_minute_ohlcv(ticker, minutes=bar_minutes, count=160),
                minutes=bar_minutes,
                as_of=now,
            )
        except Exception as exc:
            LOGGER.warning("%s %d분봉 조회 실패로 제외: %s", ticker, bar_minutes, exc)
            continue
        if frame.empty:
            continue
        frames[ticker] = frame
        bars[ticker] = frame.iloc[-1].to_dict()

    candidates = scan_scalp_candidates(markets, frames, btc_ok, spreads=spreads)

    return update_scalp_account(
        latest_bar_ts,
        candidates,
        bars,
        data_path,
        intraday_frames=frames,
        broker_executor=None,
        force_rescan=force_rescan,
    )


def run_daily_update(
    api: UpbitPublicAPI | None = None,
    data_path: str | Path = DEFAULT_DATA_PATH,
    as_of: datetime | None = None,
    strategy_mode: str = "swing",
    force_rescan: bool = False,
) -> dict[str, Any]:
    if strategy_mode == "scalp":
        return run_scalp_update(
            api=api,
            data_path=data_path,
            as_of=as_of,
            force_rescan=force_rescan,
        )
    exchange = api or UpbitPublicAPI()
    now = as_of or datetime.now(KST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=KST)
    btc_history = closed_daily_candles(
        exchange.get_daily_ohlcv(KRW_BTC),
        as_of=now,
    )
    if btc_history.empty:
        raise RuntimeError("BTC 확정 일봉 데이터를 찾지 못했습니다.")
    last_candle_date = btc_history.index[-1].date()
    trade_day = last_candle_date + timedelta(days=1)
    # Use the same 09:00 KST boundary as monitor_swing, including after midnight.
    if api is None and trade_day != lab.session_day("UPBIT", now):
        raise RuntimeError("업비트 최신 확정 일봉 누락")
    trade_date = trade_day.strftime("%Y%m%d")
    account = load_account(data_path)
    if trade_day < _account_start_date(account):
        LOGGER.info("업비트 봇 시작 기준일 이전이므로 업데이트를 생략합니다.")
        return account
    if account["last_updated_date"] == trade_date and not (
        force_rescan and len(account["holdings"]) < MAX_HOLDINGS
    ):
        LOGGER.info("업비트 가상계좌 %s 업데이트가 이미 완료되어 조회를 생략합니다.", trade_date)
        return account

    from io import StringIO

    # 1. Full KRW universe survey (with legacy get_top_markets fallback for minimal mock APIs)
    survey_stats: dict[str, Any]
    live_ticker_map: dict[str, dict[str, Any]] = {}
    if hasattr(exchange, "get_krw_universe"):
        markets, survey_stats = exchange.get_krw_universe()
        live_ticker_map = dict(survey_stats.get("ticker_map") or {})
    else:
        markets = exchange.get_top_markets(limit=30)
        survey_stats = {
            "krw_total": len(markets),
            "safety_passed": len(markets),
            "warning_excluded": 0,
            "caution_excluded": 0,
            "halted_excluded": 0,
            "low_liquidity_excluded": 0,
            "eligible_count": len(markets),
            "excluded_samples": {},
        }

    btc_is_bullish = _market_bullish(btc_history)
    btc_regime, btc_allowed, btc_reason, btc_meta = evaluate_btc_swing_regime(btc_history)
    if strategy_mode != "swing":
        btc_allowed = btc_is_bullish
        btc_reason = "BTC 20일선 상회" if btc_is_bullish else "BTC 20일선 하회 차단"

    # 2. Confirmed daily candle cache (refreshed once per 09:00 KST trading day; zero redundant /candles/days fetches!)
    cache_path = Path(data_path).with_name("upbit_swing_daily_cache.json")
    cached_frames: dict[str, pd.DataFrame] = {}
    cache_dirty = False
    if cache_path.exists():
        try:
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                raw_cache.get("version") == "upbit-daily-v2"
                and raw_cache.get("trade_date") == trade_date
                and raw_cache.get("candle_date") == last_candle_date.isoformat()
            ):
                for tk, tbl in (raw_cache.get("frames") or {}).items():
                    df_c = pd.read_json(StringIO(tbl), orient="split")
                    df_c.index = pd.to_datetime(df_c.index)
                    if df_c.index.tz is None:
                        df_c.index = df_c.index.tz_localize(KST)
                    else:
                        df_c.index = df_c.index.tz_convert(KST)
                    if not df_c.empty and df_c.index[-1].date() == last_candle_date:
                        cached_frames[tk] = df_c
        except (ValueError, TypeError, KeyError, OSError, IndexError):
            cached_frames = {}

    frames: dict[str, pd.DataFrame] = {KRW_BTC: btc_history}
    bars: dict[str, dict[str, Any]] = {}
    cache_hits = 0
    cache_misses = 0
    missing_bars_count = 0
    for market in markets:
        ticker = str(market["ticker"])
        if ticker == KRW_BTC:
            frame = btc_history
        elif ticker in cached_frames:
            frame = cached_frames[ticker]
            cache_hits += 1
        else:
            cache_misses += 1
            try:
                frame = closed_daily_candles(
                    exchange.get_daily_ohlcv(ticker),
                    as_of=now,
                )
            except Exception as exc:
                missing_bars_count += 1
                LOGGER.warning("%s 일봉 조회 실패로 스캔에서 제외합니다: %s", ticker, exc)
                continue
            if not frame.empty and frame.index[-1].date() + timedelta(days=1) == trade_day:
                cached_frames[ticker] = frame
                cache_dirty = True
        if frame.empty:
            missing_bars_count += 1
            LOGGER.warning("%s 확정 일봉 데이터가 없어 스캔에서 제외합니다.", ticker)
            continue
        if frame.index[-1].date() + timedelta(days=1) != trade_day:
            missing_bars_count += 1
            LOGGER.warning("%s 마지막 확정 일봉이 기준일과 달라 스캔에서 제외합니다.", ticker)
            continue
        frames[ticker] = frame
        bars[ticker] = frame.iloc[-1].to_dict()

    if KRW_BTC not in bars:
        bars[KRW_BTC] = btc_history.iloc[-1].to_dict()
    for ticker in account["holdings"]:
        if ticker not in bars:
            if ticker in cached_frames:
                held_history = cached_frames[ticker]
            else:
                try:
                    held_history = closed_daily_candles(
                        exchange.get_daily_ohlcv(ticker),
                        as_of=now,
                    )
                except Exception as exc:
                    if api is None:
                        LOGGER.warning("%s 보유 종목 일봉 조회 실패(종목 격리): %s", ticker, type(exc).__name__)
                        continue
                    raise
                if not held_history.empty and held_history.index[-1].date() + timedelta(days=1) == trade_day:
                    cached_frames[ticker] = held_history
                    cache_dirty = True
            if held_history.empty or held_history.index[-1].date() + timedelta(days=1) != trade_day:
                if api is None:
                    LOGGER.warning("%s 보유 종목 확정 일봉 미확인(종목 격리)", ticker)
                    continue
                raise RuntimeError(f"{ticker} 보유 종목의 확정 일봉 데이터를 찾지 못했습니다.")
            frames[ticker] = held_history
            bars[ticker] = held_history.iloc[-1].to_dict()

    if cache_dirty and cached_frames:
        try:
            _save_account(
                {
                    "version": "upbit-daily-v2",
                    "trade_date": trade_date,
                    "candle_date": last_candle_date.isoformat(),
                    "frames": {
                        k: v.to_json(orient="split", date_format="iso")
                        for k, v in cached_frames.items()
                    },
                },
                cache_path,
            )
        except Exception as exc:
            LOGGER.warning("업비트 일봉 캐시 저장 보류: %s", type(exc).__name__)

    # 3. Technical scan on confirmed daily candles
    drop_stats: dict[str, list[dict[str, Any]]] = {}
    check_hist_liq = strategy_mode == "swing" and hasattr(exchange, "get_krw_universe")
    confirmed_cands = scan_candidates(
        markets,
        frames,
        btc_is_bullish,
        strategy_mode=strategy_mode,
        regime=btc_regime,
        btc_allowed=btc_allowed,
        drop_stats=drop_stats,
        source_bar="confirmed",
        check_hist_liquidity=check_hist_liq,
    )

    # 4. Separated lightweight intraday change check (uses live batch /v1/ticker without mutating daily cache!)
    intraday_changed = 0
    intraday_cands_list: list[dict[str, Any]] = []
    intraday_frames: dict[str, pd.DataFrame] = {}
    confirmed_tickers = set(confirmed_cands["ticker"].tolist()) if not confirmed_cands.empty else set()
    if strategy_mode == "swing" and btc_allowed and live_ticker_map:
        for market in markets:
            tk = str(market["ticker"])
            if tk in confirmed_tickers or tk not in frames or tk not in live_ticker_map:
                continue
            combined, meaningful = build_forming_intraday_frame(frames[tk], live_ticker_map[tk], trade_day)
            if not meaningful or combined is None:
                continue
            intraday_changed += 1
            cand_live = find_candidate(
                ticker=tk,
                name=str(market.get("name", tk)),
                frame=combined,
                btc_is_bullish=btc_is_bullish,
                turnover_24h=float(market.get("turnover_24h", 0.0)),
                strategy_mode=strategy_mode,
                regime=btc_regime,
                btc_allowed=btc_allowed,
                source_bar="intraday",
                caution_flags=market.get("caution_flags") if isinstance(market.get("caution_flags"), list) else None,
                check_hist_liquidity=check_hist_liq,
            )
            if cand_live is not None:
                intraday_cands_list.append(cand_live)
                intraday_frames[tk] = combined

    if intraday_cands_list:
        intraday_df = pd.DataFrame(intraday_cands_list)
        candidates = (
            pd.concat([confirmed_cands, intraday_df], ignore_index=True)
            .drop_duplicates("ticker", keep="first")
            .sort_values("turnover_24h", ascending=False, kind="stable")
        )
    else:
        candidates = confirmed_cands

    hist_low_liq = len(drop_stats.get("low_liquidity", []))
    liquidity_passed_count = max(0, len(frames) - hist_low_liq)
    btc_blocked_count = len(drop_stats.get("btc_block", []))
    btc_passed_count = liquidity_passed_count if btc_allowed else 0
    tech_confirmed_count = len(confirmed_cands)
    tech_intraday_count = len(intraday_cands_list)
    tech_passed_count = len(candidates)

    stale_quote_count = 0
    wide_spread_count = 0
    if api is None:
        lab.paper_only()
        rank_frames = {**frames, **intraday_frames}
        candidates = lab.rank(candidates, rank_frames, btc_regime)
        tech_passed_count = len(candidates)
        cand_tickers = set(candidates["ticker"].tolist()) if not candidates.empty else set()
        symbols = set(account["holdings"]) | cand_tickers
        if symbols:
            quotes = swing_quotes(exchange, symbols)
            missing_held = sorted(set(account["holdings"]) - set(quotes))
            for miss in missing_held:
                LOGGER.warning("업비트 보유 코인 실시간 시세 미확인(타 종목 감시 계속): %s", miss)
                bars.pop(miss, None)
            for key, price in quotes.items():
                bars[key] = dict.fromkeys(("open","high","low","close"), price)
            if not candidates.empty:
                missing_cands = sorted(cand_tickers - set(quotes))
                stale_quote_count = len(missing_cands)
                for miss_tk in missing_cands:
                    lab.record_candidate_event(
                        market="UPBIT", day=trade_date, ticker=miss_tk,
                        stage="quote_check", status="stale_quote", reason="실시간 현재가 미수신 또는 90초 지연",
                    )
                candidates = candidates[candidates["ticker"].isin(quotes)].copy()
                candidates["current_price"] = candidates["ticker"].map(quotes)
            if not candidates.empty and hasattr(exchange, "get_orderbook_spreads"):
                spreads = exchange.get_orderbook_spreads(candidates["ticker"].tolist())
                keep_mask: list[bool] = []
                for _, row in candidates.iterrows():
                    tk = str(row["ticker"])
                    sp_pct = spreads.get(tk)
                    if sp_pct is not None and sp_pct > MAX_ORDERBOOK_SPREAD_PCT:
                        wide_spread_count += 1
                        keep_mask.append(False)
                        lab.record_candidate_event(
                            market="UPBIT", day=trade_date, ticker=tk, name=str(row.get("name", tk)),
                            stage="quote_check", status="wide_spread",
                            reason=f"호가 스프레드 과다({sp_pct:.2f}% > {MAX_ORDERBOOK_SPREAD_PCT:.2f}%)",
                            price=float(row["current_price"]),
                        )
                    else:
                        keep_mask.append(True)
                candidates = candidates.loc[keep_mask].copy()

    # Record structured funnel drop samples in SQLite candidates table (idempotent per day)
    if api is None or strategy_mode == "swing":
        for warn_item in (survey_stats.get("excluded_samples") or {}).get("warning", [])[:15]:
            lab.record_candidate_event(
                market="UPBIT", day=trade_date, ticker=warn_item["ticker"], name=warn_item.get("name", ""),
                stage="safety_gate", status="warning_excluded", reason=warn_item.get("reason", "투자유의 제외"),
            )
        for vol_item in drop_stats.get("volatility_cap", [])[:15]:
            lab.record_candidate_event(
                market="UPBIT", day=trade_date, ticker=vol_item["ticker"], name=vol_item.get("name", ""),
                stage="tech_filter", status="volatility_cap", reason=vol_item.get("reason", "과변동성 차단"),
                details={"atr_pct": vol_item.get("atr_pct")},
            )
        if not btc_allowed and btc_blocked_count > 0:
            lab.record_candidate_event(
                market="UPBIT", day=trade_date, ticker=KRW_BTC, name="비트코인(시장필터)",
                stage="btc_gate", status="btc_block", reason=f"{btc_reason} (차단 {btc_blocked_count}종목)",
                details=btc_meta,
            )

    funnel_state: dict[str, Any] = {
        "day": trade_date,
        "candle_date": last_candle_date.isoformat(),
        "krw_total": int(survey_stats.get("krw_total", len(markets))),
        "safety_passed": int(survey_stats.get("safety_passed", len(markets))),
        "liquidity_passed": liquidity_passed_count,
        "btc_passed": btc_passed_count,
        "technical_passed": tech_passed_count,
        "technical_confirmed": tech_confirmed_count,
        "technical_intraday": tech_intraday_count,
        "intraday_changed": intraday_changed,
        "quote_passed": len(candidates),
        "ai_reviewed": 0,
        "ai_approved": 0,
        "risk_passed": 0,
        "filled": 0,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "btc": {
            "regime": btc_regime,
            "allowed": bool(btc_allowed),
            "reason": btc_reason,
            **btc_meta,
        },
        "drops": {
            "warning_excluded": int(survey_stats.get("warning_excluded", 0)),
            "caution_excluded": int(survey_stats.get("caution_excluded", 0)),
            "halted_excluded": int(survey_stats.get("halted_excluded", 0)),
            "low_liquidity": int(survey_stats.get("low_liquidity_excluded", 0)) + hist_low_liq,
            "missing_bars": missing_bars_count + len(drop_stats.get("missing_bars", [])),
            "btc_block": btc_blocked_count,
            "volatility_cap": len(drop_stats.get("volatility_cap", [])),
            "tech_miss": len(drop_stats.get("tech_miss", [])),
            "stale_quote": stale_quote_count,
            "wide_spread": wide_spread_count,
            "rereview_wait": 0,
            "ai_rejected": 0,
            "ai_limited": 0,
            "ai_error": 0,
            "risk_blocked": 0,
            "no_fill": 0,
        },
    }

    return update_account(
        trade_day,
        candidates,
        bars,
        data_path,
        force_rescan=force_rescan,
        daily_frames=frames,
        broker_executor=None,
        enable_signal_exit=strategy_mode in {"swing","tv_modern"},
        quote_source=exchange if api is None else None,
        regime=btc_regime,
        funnel_state=funnel_state,
    )

def coin_book(exchange,ticker):
    rows = exchange._get_json("orderbook",{"markets":ticker})
    row = rows[0]
    unit = row["orderbook_units"][0]
    bid,ask = float(unit["bid_price"]),float(unit["ask_price"])
    if row["market"]!=ticker or not 0<bid<=ask:
        return None
    return dict(close=ask,depth=float(unit["ask_size"])*.25,spread=ask/bid-1,timestamp=row["timestamp"]/1000)


def swing_quotes(exchange, symbols):
    rows = exchange._get_json("ticker", {"markets": ",".join(sorted(symbols))})
    now = datetime.now(KST).timestamp()
    return {r["market"]: float(r["trade_price"]) for r in rows if r.get("market") in symbols
            and 0 < float(r.get("trade_price") or 0) < math.inf and -5 <= now - float(r.get("trade_timestamp",0))/1000 < 90}


def monitor_swing(data_path=DEFAULT_DATA_PATH, *, api: Any | None = None, as_of: datetime | None = None):
    """Check protective stop-losses FIRST (isolated from scan/daily-bar failures), then run guarded scan."""
    lab.paper_only()
    from live_executor import load_broker_ledger
    if load_broker_ledger().get("kill_switch"):
        raise RuntimeError("모의 거래 중지")
    wall = as_of or datetime.now(KST)
    check_day = lab.session_day("UPBIT", wall).strftime("%Y%m%d")
    path = Path(data_path)
    exchange = api or UpbitPublicAPI()

    # 1) Protective stop-loss & held-position monitoring ALWAYS runs first,
    #    isolated per holding and insulated from daily-bar / candidate scan failures.
    with _account_lock(path):
        account = load_account(path, persist_migration=False)
        state = account.setdefault("session", {})
        state["checked"] = wall.isoformat(timespec="seconds")
        today = check_day
        if account["holdings"]:
            lab.paper_only()
            try:
                prices = swing_quotes(exchange, account["holdings"])
            except Exception as exc:
                LOGGER.warning("업비트 보유종목 시세 조회 실패(보호 루프 보류): %s", type(exc).__name__)
                prices = {}
            state["quotes_seen"] = {
                t: (f"{prices[t]:,.2f}원" if t in prices else "시세 미확인")
                for t in account["holdings"]
            }
            for ticker in set(account["holdings"]) - set(prices):
                LOGGER.warning("Upbit stale or unavailable quote %s", ticker)
            for ticker, price in prices.items():
                pos = account["holdings"].get(ticker)
                if not pos:
                    continue
                try:
                    pos["current_price"] = price
                    if price <= float(pos["stop_price"]):
                        _close_position(account, ticker, pos, today, price, "손절")
                    elif (
                        price >= float(pos["target_price"])
                        and time.time() >= float(pos.get("review_after", 0) or 0)
                        and account.get("last_updated_date") == today
                    ):
                        pos["review_after"] = time.time() + 1800
                        try:
                            df = closed_daily_candles(exchange.get_daily_ohlcv(ticker), as_of=wall)
                            if df.empty or (df.index[-1].date() + timedelta(days=1)).strftime("%Y%m%d") != today:
                                raise ValueError("기준일 누락")
                            result = evaluate_gpt_exit_candidate_sync(
                                market="UPBIT",
                                symbol=ticker,
                                name=pos.get("name", ticker),
                                price=price,
                                buy_price=pos["buy_price"],
                                exit_signal="장중 목표가 도달",
                                tv_score=pos.get("tv_score"),
                                ohlcv=df,
                                caller_source="UPBIT_PAPER_EXIT",
                                feedback=outcome_context("UPBIT", account),
                            )
                            latest = swing_quotes(exchange, [ticker]).get(ticker)
                            filled = bool(
                                result.approved
                                and latest
                                and latest >= float(pos["target_price"])
                                and lab.session_day("UPBIT", wall).strftime("%Y%m%d") == today
                            )
                            account.setdefault("ai_decisions", []).append(
                                dict(
                                    timestamp=datetime.now(KST).isoformat(),
                                    ticker=ticker,
                                    name=pos.get("name", ticker),
                                    action="SELL",
                                    approved=filled,
                                    score=result.score,
                                    reason=result.reason if not result.approved or filled else "재확인 실패 · 미체결",
                                    model=result.model,
                                    gpt_shadow=(result.details or {}).get("gpt_primary"),
                                )
                            )
                            lab.annotate(account, today, state.get("regime", "unknown"), price)
                            if filled:
                                _close_position(account, ticker, pos, today, latest, "목표익절")
                        except Exception as exc:
                            LOGGER.warning("Upbit target review %s %s", ticker, type(exc).__name__)
                except Exception as exc:
                    LOGGER.warning("Upbit holding monitor isolated error %s: %s", ticker, type(exc).__name__)
            equity = account["cash"] + sum(
                float(p["shares"]) * float(p.get("current_price") or p["buy_price"])
                for p in account["holdings"].values()
            )
            hist = account["history"]
            if hist and hist[-1]["date"] == today:
                hist.pop()
            hist.append({"date": today, "equity": equity, "return_pct": 100 * (equity / account["initial_capital"] - 1)})
            lab.mark(account)
        _save_account(account, path)
        if account["holdings"] or account.get("trade_logs"):
            lab.archive("UPBIT", account, today)

    # 2) Separate guarded candidate scan / daily refresh (never blocks or aborts stop-losses above)
    book = account.get("session", {})
    after_daily_open = (wall.hour != 9 or wall.minute >= 6)
    needs_daily = after_daily_open and account.get("last_updated_date") != check_day
    needs_rescan = (
        after_daily_open
        and len(account["holdings"]) < MAX_HOLDINGS
        and (time.time() - float(book.get("last_scan", 0) or 0)) >= 300
    )
    last_err_at = float(book.get("last_scan_error_at", 0) or 0)
    if (needs_daily or needs_rescan) and (time.time() - last_err_at >= 180):
        try:
            return run_daily_update(
                data_path=data_path,
                api=api,
                as_of=as_of,
                strategy_mode="swing",
                force_rescan=True,
            )
        except Exception as exc:
            LOGGER.warning("업비트 신규 스캔/일봉 갱신 보류(보유종목 보호 감시 유지): %s", exc)
            with _account_lock(path):
                refreshed = load_account(path, persist_migration=False)
                st = refreshed.setdefault("session", {})
                st["last_scan_error_at"] = time.time()
                st["scan_note"] = f"신규 스캔 보류({type(exc).__name__}) · 보유종목 보호 감시 유지"
                _save_account(refreshed, path)
                return refreshed
    return account
