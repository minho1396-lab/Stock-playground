"""Persistent, long-only paper trading for MinhoBot."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Generator
from zoneinfo import ZoneInfo

import pandas as pd

from ai_decider import evaluate_trade_candidate_sync
from trade_logging import record_trade_event

INITIAL_CAPITAL = 10_000_000
START_DATE = date(2026, 12, 12)
MAX_HOLDINGS = 5
BUY_FEE_RATE = 0.00015
SELL_FEE_RATE = 0.00015
SELL_TAX_RATE = 0.0018
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "minhobot_paper.json"
LOGGER = logging.getLogger(__name__)


def new_account() -> dict[str, Any]:
    return {
        "initial_capital": INITIAL_CAPITAL,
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
        raise RuntimeError(f"가상계좌 파일을 읽지 못했습니다: {path}") from exc
    required = {"initial_capital", "cash", "holdings", "history", "last_updated_date"}
    if not isinstance(account, dict) or not required.issubset(account):
        raise RuntimeError(f"가상계좌 파일 형식이 올바르지 않습니다: {path}")
    if "closed_trades" not in account:
        account["closed_trades"] = account.pop("trades", [])
    else:
        account.pop("trades", None)
    account.setdefault("trade_logs", [])
    if (
        not isinstance(account["holdings"], dict)
        or not isinstance(account["history"], list)
        or not isinstance(account["closed_trades"], list)
        or not isinstance(account["trade_logs"], list)
    ):
        raise RuntimeError(f"가상계좌 데이터 구조가 올바르지 않습니다: {path}")
    return account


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
        raise RuntimeError(f"가상계좌 파일을 저장하지 못했습니다: {data_path}") from exc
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


def _ohlc_for_day(api: Any, ticker: str, trade_day: str) -> dict[str, float]:
    frame = api.get_market_ohlcv(trade_day, trade_day, ticker)
    if frame is None or frame.empty:
        raise RuntimeError(f"{ticker} {trade_day} 일봉 데이터를 찾지 못했습니다.")
    row = frame.iloc[-1]
    try:
        values = {key: float(row[key]) for key in ("시가", "고가", "저가", "종가")}
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{ticker} {trade_day} 일봉 데이터 형식이 올바르지 않습니다.") from exc
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise RuntimeError(f"{ticker} {trade_day} 일봉 가격이 유효하지 않습니다.")
    return values


def _close_position(
    account: dict[str, Any],
    ticker: str,
    position: dict[str, Any],
    trade_date: str,
    price: float,
    reason: str,
    detail_reason: str | None = None,
) -> dict[str, Any]:
    shares = int(position["shares"])
    buy_cost = float(position["buy_price"]) * shares + float(position["buy_fee"])
    gross_proceeds = price * shares
    sell_fee = gross_proceeds * SELL_FEE_RATE
    tax = gross_proceeds * SELL_TAX_RATE
    net_proceeds = gross_proceeds - sell_fee - tax
    realized_pnl = net_proceeds - buy_cost
    account["cash"] = round(float(account["cash"]) + net_proceeds, 2)
    return_pct = realized_pnl / buy_cost * 100.0
    account["closed_trades"].append(
        {
            "ticker": ticker,
            "name": position["name"],
            "buy_date": position["buy_date"],
            "sell_date": trade_date,
            "buy_price": position["buy_price"],
            "sell_price": round(price, 2),
            "shares": shares,
            "return_pct": round(return_pct, 4),
            "realized_pnl": round(realized_pnl, 2),
            "reason": reason,
        }
    )
    log_reason = detail_reason or ("-2 ATR 손절" if reason == "손절" else ("+3 ATR 목표익절" if reason == "목표익절" else reason))
    record_trade_event(
        account,
        side=reason,
        ticker=ticker,
        name=str(position["name"]),
        price=price,
        quantity=shares,
        fee_tax=sell_fee + tax,
        reason=log_reason,
        realized_pnl=realized_pnl,
        return_pct=return_pct,
    )
    del account["holdings"][ticker]
    return {"ticker": ticker, "name": str(position["name"]), "shares": shares, "price": price, "reason": log_reason}


def update_account(
    trade_date: str | date,
    candidates: pd.DataFrame,
    api: Any,
    data_path: str | Path = DEFAULT_DATA_PATH,
    ai_evaluator: Any | None = None,
    broker_executor: Any | None = None,
    enable_signal_exit: bool = False,
    held_frames: dict[str, pd.DataFrame] | None = None,
    candidate_frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Apply one close's exits, entries, and equity snapshot exactly once."""
    if isinstance(trade_date, datetime):
        parsed_date = trade_date.date()
    elif isinstance(trade_date, date):
        parsed_date = trade_date
    else:
        parsed_date = datetime.strptime(trade_date, "%Y%m%d").date()
    if parsed_date <= START_DATE:
        return load_account(data_path)
    date_key = parsed_date.strftime("%Y%m%d")
    path = Path(data_path)

    with _account_lock(path):
        account = load_account(path)
        last_date = account["last_updated_date"]
        if last_date == date_key:
            LOGGER.info("가상계좌 %s 업데이트가 이미 완료되어 생략합니다.", date_key)
            return account
        if last_date and date_key < last_date:
            raise ValueError(f"가상계좌는 과거 날짜로 갱신할 수 없습니다: {last_date} 이후 날짜를 사용하세요.")

        for ticker, position in list(account["holdings"].items()):
            prices = _ohlc_for_day(api, ticker, date_key)
            low_hit = prices["저가"] <= float(position["stop_price"])
            target_hit = prices["고가"] >= float(position["target_price"])
            closed_info: dict[str, Any] | None = None
            if low_hit:
                fill_price = (
                    prices["시가"]
                    if prices["시가"] < float(position["stop_price"])
                    else float(position["stop_price"])
                )
                closed_info = _close_position(account, ticker, position, date_key, fill_price, "손절")
            elif target_hit:
                fill_price = (
                    prices["시가"]
                    if prices["시가"] > float(position["target_price"])
                    else float(position["target_price"])
                )
                closed_info = _close_position(account, ticker, position, date_key, fill_price, "목표익절")
            else:
                sig_exit, sig_reason = (False, "")
                if enable_signal_exit and held_frames and ticker in held_frames:
                    from live_executor import evaluate_chart_sell_signal

                    sig_exit, sig_reason = evaluate_chart_sell_signal(held_frames[ticker])
                if sig_exit:
                    closed_info = _close_position(
                        account,
                        ticker,
                        position,
                        date_key,
                        prices["종가"],
                        "시그널 매도",
                        detail_reason=sig_reason,
                    )
                else:
                    position["current_price"] = prices["종가"]
            if closed_info is not None and broker_executor is not None:
                b_rec = broker_executor(
                    market="KRX",
                    symbol=ticker,
                    name=closed_info["name"],
                    side="SELL",
                    price=closed_info["price"],
                    quantity=closed_info["shares"],
                    source="KR_BOT",
                    signal_reason=closed_info["reason"],
                    idempotency_key=f"KRX:{date_key}:{ticker}:SELL",
                )
                account.setdefault("broker_orders", []).append(b_rec)
                account["broker_orders"] = account["broker_orders"][-100:]

        if not candidates.empty:
            sorted_candidates = candidates.copy()
            if "외인(억)" in sorted_candidates:
                sorted_candidates = sorted_candidates.sort_values(
                    "외인(억)", ascending=False, kind="stable"
                )
            for _, candidate in sorted_candidates.iterrows():
                if len(account["holdings"]) >= MAX_HOLDINGS:
                    break
                ticker = str(candidate["티커"]).zfill(6)
                if ticker in account["holdings"]:
                    continue
                close_price = float(candidate["현재가"])
                stop_price = float(candidate["추천손절(-2ATR)"])
                target_price = float(candidate["1차익절(+3ATR)"])
                if not all(
                    math.isfinite(value) and value > 0
                    for value in (close_price, stop_price, target_price)
                ) or not stop_price < close_price < target_price:
                    LOGGER.warning("%s: 유효하지 않은 진입 가격으로 매수를 건너뜁니다.", ticker)
                    continue

                slots_left = MAX_HOLDINGS - len(account["holdings"])
                allocation = min(
                    float(account["cash"]) / slots_left,
                    INITIAL_CAPITAL * 0.2,
                )
                shares = math.floor(allocation / (close_price * (1.0 + BUY_FEE_RATE)))
                if shares < 1:
                    continue
                notional = close_price * shares
                buy_fee = notional * BUY_FEE_RATE
                name = str(candidate.get("종목명", ticker))
                ai_kwargs: dict[str, Any] = {
                    "market": "KRX",
                    "action": "BUY",
                    "symbol": ticker,
                    "name": name,
                    "price": close_price,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "tv_score": (
                        int(candidate["3일 점수"])
                        if "3일 점수" in candidate and pd.notna(candidate["3일 점수"])
                        else None
                    ),
                    "extra_context": (
                        f"외인={candidate.get('외인(억)', 0)}억, "
                        f"기관={candidate.get('기관(억)', 0)}억, RSI={candidate.get('RSI14', '')}"
                    ),
                }
                if ai_evaluator is None:
                    ai_kwargs["allow_local_fallback"] = True
                    cand_ohlcv = (candidate_frames or {}).get(ticker)
                    if cand_ohlcv is None and held_frames:
                        cand_ohlcv = held_frames.get(ticker)
                    if cand_ohlcv is not None:
                        ai_kwargs["ohlcv"] = cand_ohlcv
                ai_check = (ai_evaluator or evaluate_trade_candidate_sync)(**ai_kwargs)
                if not ai_check.skipped:
                    account.setdefault("ai_decisions", []).append(
                        {
                            "timestamp": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                            "ticker": ticker,
                            "name": name,
                            "approved": ai_check.approved,
                            "score": ai_check.score,
                            "reason": ai_check.reason,
                            "model": ai_check.model,
                        }
                    )
                    account["ai_decisions"] = account["ai_decisions"][-100:]
                    if not ai_check.approved:
                        LOGGER.info("AI 필터 거절(%s %s): %s", ticker, name, ai_check.reason)
                        continue

                account["cash"] = round(float(account["cash"]) - notional - buy_fee, 2)
                holding_record: dict[str, Any] = {
                    "ticker": ticker,
                    "name": name,
                    "buy_date": date_key,
                    "buy_price": close_price,
                    "shares": shares,
                    "buy_fee": round(buy_fee, 2),
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "current_price": close_price,
                }
                if candidate.get("SEPA"):
                    holding_record["sepa_score"] = str(candidate["SEPA"])
                if candidate.get("ML 승률(%)") is not None and pd.notna(candidate.get("ML 승률(%)")):
                    holding_record["ml_win_prob"] = float(candidate["ML 승률(%)"])
                if candidate.get("Half-Kelly(%)") is not None and pd.notna(candidate.get("Half-Kelly(%)")):
                    holding_record["kelly_weight_pct"] = float(candidate["Half-Kelly(%)"])
                if not ai_check.skipped:
                    holding_record["ai_score"] = ai_check.score
                    holding_record["ai_reason"] = ai_check.reason
                account["holdings"][ticker] = holding_record
                entry_reason = (
                    f"스캔 통과 진입 · AI {ai_check.score}점 ({ai_check.reason})"
                    if not ai_check.skipped
                    else "스캔 통과 진입"
                )
                record_trade_event(
                    account,
                    side="매수",
                    ticker=ticker,
                    name=name,
                    price=close_price,
                    quantity=shares,
                    fee_tax=buy_fee,
                    reason=entry_reason,
                )
                if broker_executor is not None:
                    b_rec = broker_executor(
                        market="KRX",
                        symbol=ticker,
                        name=name,
                        side="BUY",
                        price=close_price,
                        quantity=shares,
                        source="KR_BOT",
                        signal_reason=entry_reason,
                        idempotency_key=f"KRX:{date_key}:{ticker}:BUY",
                    )
                    account.setdefault("broker_orders", []).append(b_rec)
                    account["broker_orders"] = account["broker_orders"][-100:]

        equity = float(account["cash"]) + sum(
            float(position["current_price"]) * int(position["shares"])
            for position in account["holdings"].values()
        )
        initial_capital = float(account["initial_capital"])
        account["history"].append(
            {
                "date": date_key,
                "equity": round(equity, 2),
                "return_pct": round((equity / initial_capital - 1.0) * 100.0, 4),
            }
        )
        account["last_updated_date"] = date_key
        _save_account(account, path)
        return account


class _KRPublicFallbackAPI:
    """Public Yahoo/Naver OHLCV adapter used automatically if KRX login fails."""

    def __init__(self, fetcher: Any | None = None) -> None:
        self._fetcher = fetcher
        self.frames: dict[str, pd.DataFrame] = {}

    def _load_frame(self, ticker: str) -> pd.DataFrame:
        code = str(ticker).zfill(6)
        if code in self.frames:
            return self.frames[code]
        fetch_fn = self._fetcher
        if fetch_fn is None:
            from live_market_tracker import fetch_live_ohlcv

            fetch_fn = fetch_live_ohlcv
        last_exc: Exception | None = None
        for suffix in (".KS", ".KQ"):
            try:
                frame = fetch_fn(f"{code}{suffix}", "일봉")
                if frame is not None and not frame.empty:
                    self.frames[code] = frame
                    return frame
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"{code} 공용 일봉 데이터를 찾지 못했습니다: {last_exc}")

    def latest_trade_date(self) -> str:
        frame = self._load_frame("005930")
        idx = pd.DatetimeIndex(frame.index)
        return idx[-1].strftime("%Y%m%d")

    def get_market_ohlcv(self, start_day: str, end_day: str, ticker: str) -> pd.DataFrame:
        del start_day
        frame = self._load_frame(ticker)
        df = frame.copy()
        idx = pd.DatetimeIndex(df.index)
        if idx.tz is not None:
            idx = idx.tz_convert(ZoneInfo("Asia/Seoul")).tz_localize(None)
        df.index = idx.normalize()
        target_ts = pd.Timestamp(datetime.strptime(end_day, "%Y%m%d"))
        eligible = df[df.index <= target_ts]
        if eligible.empty:
            eligible = df.tail(1)
        row = eligible.iloc[[-1]]
        return pd.DataFrame(
            {
                "시가": row["open"].to_numpy(dtype=float),
                "고가": row["high"].to_numpy(dtype=float),
                "저가": row["low"].to_numpy(dtype=float),
                "종가": row["close"].to_numpy(dtype=float),
            },
            index=row.index,
        )


def _adapt_fast_candidates_for_paper_bot(fast_df: pd.DataFrame) -> pd.DataFrame:
    """Adapt kr_fast_scanner output columns into paper_trader.update_account() schema."""
    if fast_df is None or fast_df.empty:
        return pd.DataFrame()
    df = fast_df.copy()
    rename_map = {
        "추천손절": "추천손절(-2ATR)",
        "3일목표가": "1차익절(+3ATR)",
        "3일 외인(억)": "외인(억)",
        "3일 기관(억)": "기관(억)",
    }
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df[src]
    if "RSI14" not in df.columns:
        df["RSI14"] = df["RSI(2)"] if "RSI(2)" in df.columns else 50.0
    if "외인(억)" not in df.columns:
        df["외인(억)"] = 0.0
    if "기관(억)" not in df.columns:
        df["기관(억)"] = 0.0
    return df


def run_daily_update(
    trade_date: str | None = None,
    data_path: str | Path = DEFAULT_DATA_PATH,
    strategy_mode: str = "swing_3d",
) -> dict[str, Any]:
    """Load local KRX credentials, scan candidates, and apply the daily update.

    Automatically falls back to public Yahoo/Naver fast 3-day scanner if KRX login fails.
    """
    from dataclasses import replace
    from dotenv import load_dotenv

    from kr_swing_scanner import (
        ScannerConfig,
        _get_stock_api,
        _require_krx_credentials,
        get_recent_business_day,
        run_scanner,
    )
    from live_executor import execute_signal_order
    from live_market_tracker import fetch_live_ohlcv

    load_dotenv(Path(__file__).with_name(".env"), override=False)

    api: Any = None
    effective_date: str | None = None
    candidates = pd.DataFrame()
    use_public_fallback = False

    try:
        _require_krx_credentials()
        api = _get_stock_api()
        effective_date = trade_date or get_recent_business_day(api)
    except Exception as exc:
        LOGGER.warning("KRX 로그인/세션 실패(%s) — 공용 실시간 스캐너(kr_fast_scanner) 폴백으로 전환합니다.", exc)
        use_public_fallback = True

    if use_public_fallback:
        fallback_api = _KRPublicFallbackAPI()
        api = fallback_api
        effective_date = trade_date or fallback_api.latest_trade_date()

    assert effective_date is not None
    parsed_date = datetime.strptime(effective_date, "%Y%m%d").date()
    if parsed_date <= START_DATE:
        LOGGER.info(
            "가상투자 시작일(%s) 이전이므로 업데이트를 생략합니다.",
            START_DATE.isoformat(),
        )
        return load_account(data_path)
    account = load_account(data_path)
    if account["last_updated_date"] == effective_date:
        LOGGER.info("가상계좌 %s 업데이트가 이미 완료되어 스캔을 생략합니다.", effective_date)
        return account

    if not use_public_fallback:
        try:
            scan_cfg = replace(
                ScannerConfig.from_environment(),
                strategy_mode=strategy_mode,
                request_delay_seconds=0.0,
            )
            candidates = run_scanner(
                scan_cfg,
                end_date=effective_date,
                send_alert=False,
            )
        except Exception as exc:
            LOGGER.warning("KRX 스캐너 실행 실패(%s) — 공용 실시간 스캐너 폴백으로 전환합니다.", exc)
            use_public_fallback = True
            api = _KRPublicFallbackAPI()

    if use_public_fallback:
        from kr_fast_scanner import KRFast3DayConfig, run_kr_fast_3day_scanner

        fast_df = run_kr_fast_3day_scanner(
            KRFast3DayConfig(min_score=55, min_rvol=0.5)
        )
        candidates = _adapt_fast_candidates_for_paper_bot(fast_df)

    held_frames: dict[str, pd.DataFrame] = {}
    if strategy_mode in {"swing_3d", "tv_modern"}:
        for held_ticker in account.get("holdings", {}):
            code = str(held_ticker).zfill(6)
            if isinstance(api, _KRPublicFallbackAPI) and code in api.frames:
                held_frames[held_ticker] = api.frames[code]
                continue
            for suffix in (".KS", ".KQ"):
                try:
                    held_frames[held_ticker] = fetch_live_ohlcv(f"{code}{suffix}", "일봉")
                    break
                except Exception:
                    continue

    candidate_frames: dict[str, pd.DataFrame] = {}
    if not candidates.empty and "티커" in candidates.columns:
        for raw_t in list(candidates["티커"].astype(str).head(8)):
            code = raw_t.zfill(6)
            if isinstance(api, _KRPublicFallbackAPI) and code in api.frames:
                candidate_frames[code] = api.frames[code]
                continue
            for suffix in (".KS", ".KQ"):
                try:
                    candidate_frames[code] = fetch_live_ohlcv(f"{code}{suffix}", "일봉")
                    break
                except Exception:
                    continue

    return update_account(
        effective_date,
        candidates,
        api,
        data_path,
        broker_executor=execute_signal_order,
        enable_signal_exit=(strategy_mode in {"swing_3d", "tv_modern"}),
        held_frames=held_frames,
        candidate_frames=candidate_frames,
    )
