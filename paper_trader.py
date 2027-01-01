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

from ai_decider import evaluate_gpt_exit_candidate_sync, evaluate_trade_candidate_sync
from trade_logging import record_trade_event
from strategy_feedback import outcome_context
import swing_lab as lab
from astra_research import reprice_buy
import time

INITIAL_CAPITAL = 10_000_000
START_DATE = date(2026, 1, 1)
MAX_HOLDINGS = 5
BUY_FEE_RATE = 0.00015
SELL_FEE_RATE = 0.00015
SELL_TAX_RATE = 0.0018
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "minhobot_paper.json"
LOGGER = logging.getLogger(__name__)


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
    account.setdefault("start_date", START_DATE.isoformat())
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
    price *= 1-position.get("paper_slip",0)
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
            "buy_fee": round(float(position.get("buy_fee") or 0.0), 2),
            "sell_price": round(price, 2),
            "shares": shares,
            "stop_price": position.get("stop_price"),
            "target_price": position.get("target_price"),
            "return_pct": round(return_pct, 4),
            "realized_pnl": round(realized_pnl, 2),
            "reason": reason,
            "learning_id": position.get("learning_id"),
            "entry_decision_id": position.get("decision_id"),
            "gpt_shadow": position.get("gpt_shadow"),
        }
    )
    lab.link_closed_trade(
        "KRX",
        position.get("learning_id"),
        {
            "sell_date": trade_date,
            "sell_price": round(price, 2),
            "realized_pnl": round(realized_pnl, 2),
            "return_pct": round(return_pct, 4),
            "reason": reason,
        },
    )
    log_reason = detail_reason or ("-2 ATR 손절" if reason == "손절" else ("+3 ATR 목표익절" if reason == "목표익절" else reason))
    record_trade_event(
        account, trade_date=trade_date,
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


def _partial_close_position(
    account: dict[str, Any],
    ticker: str,
    position: dict[str, Any],
    trade_date: str,
    price: float,
    close_price_today: float,
) -> dict[str, Any]:
    """Sell 50% at TP1 and convert remaining 50% into a breakeven+tax-protected runner."""
    orig_shares = int(position["shares"])
    sell_shares = orig_shares // 2
    rem_shares = orig_shares - sell_shares
    orig_buy_fee = float(position["buy_fee"])
    sold_buy_fee = round(orig_buy_fee * (sell_shares / orig_shares), 2)
    buy_p = float(position["buy_price"])
    buy_cost = buy_p * sell_shares + sold_buy_fee
    price *= 1-position.get("paper_slip",0)
    gross_proceeds = price * sell_shares
    sell_fee = gross_proceeds * SELL_FEE_RATE
    tax = gross_proceeds * SELL_TAX_RATE
    net_proceeds = gross_proceeds - sell_fee - tax
    realized_pnl = net_proceeds - buy_cost
    return_pct = realized_pnl / buy_cost * 100.0
    account["cash"] = round(float(account["cash"]) + net_proceeds, 2)
    reason_txt = "1차 목표 50% 분할익절 · 잔여 50% 본절+트레일링 전환"
    account["closed_trades"].append(
        {
            "ticker": ticker,
            "name": position["name"],
            "buy_date": position["buy_date"],
            "sell_date": trade_date,
            "buy_price": buy_p,
            "sell_price": round(price, 2),
            "shares": sell_shares,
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
        quantity=sell_shares,
        fee_tax=sell_fee + tax,
        reason=reason_txt,
        realized_pnl=realized_pnl,
        return_pct=return_pct,
    )
    orig_target = float(position["target_price"])
    position["shares"] = rem_shares
    position["buy_fee"] = round(max(0.0, orig_buy_fee - sold_buy_fee), 2)
    position["tp1_taken"] = True
    position["stop_price"] = round(max(float(position["stop_price"]), buy_p * 1.005), 2)
    position["target_price"] = round(buy_p + max(orig_target - buy_p, buy_p * 0.03) * 1.65, 2)
    position["current_price"] = close_price_today
    return {
        "ticker": ticker,
        "name": str(position["name"]),
        "shares": sell_shares,
        "price": price,
        "reason": reason_txt,
        "idempotency_suffix": "TP1_SELL",
    }


KR_SHORT_SWING_MAX_CALENDAR_DAYS = 7  # ~5 KRX trading days time-stop


def evaluate_kr_short_swing_exit(
    position: dict[str, Any],
    prices: dict[str, float],
    trade_date: date,
    frame: pd.DataFrame | None = None,
) -> tuple[bool, str, float | None]:
    """KRX short-term swing (2~5 trading days) defense: breakeven+tax lock, trailing, and 5-day time-stop.

    Tailored for Korean stock characteristics (foreign+inst flow rotation, 0.21% round-trip tax/fee,
    upper-wick profit givebacks).
    """
    buy_p = float(position["buy_price"])
    stop_p = float(position["stop_price"])
    close_p = float(prices["종가"])
    high_p = float(prices["고가"])
    if buy_p <= 0 or close_p <= 0:
        return False, "", None

    pnl_pct = (close_p / buy_p - 1.0) * 100.0
    peak_pct = (high_p / buy_p - 1.0) * 100.0
    best_pct = max(pnl_pct, peak_pct)

    # 1. Profit-protecting stop ratchet (protects against KRX afternoon upper-wick reversals)
    new_stop = stop_p
    if best_pct >= 5.5:
        new_stop = max(new_stop, buy_p * 1.030, close_p * 0.972)
    elif best_pct >= 3.0:
        # Breakeven + KRX sell tax & fees (~0.21%) + small buffer (+0.5%)
        new_stop = max(new_stop, buy_p * 1.005)
    updated_stop = round(new_stop, 2) if new_stop > stop_p * 1.0005 else None

    held_days = 0
    try:
        buy_dt = datetime.strptime(str(position.get("buy_date", "")), "%Y%m%d").date()
        held_days = max(0, (trade_date - buy_dt).days)
    except ValueError:
        held_days = 0

    # 2. Short-term overbought profit-taking on KRX surge
    if frame is not None and len(frame) >= 20:
        closes = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if len(closes) >= 15:
            delta = closes.diff()
            ag = delta.clip(lower=0.0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
            al = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
            rsi14 = float((100.0 - 100.0 / (1.0 + ag / al.replace(0.0, float("nan")))).iloc[-1])
            if math.isfinite(rsi14) and rsi14 >= 76.0 and pnl_pct >= 4.0:
                return True, f"한국장 단기과열 익절 (RSI14 {rsi14:.0f} · {pnl_pct:+.1f}%)", updated_stop
            sma5 = float(closes.rolling(5, min_periods=5).mean().iloc[-1])
            if held_days >= 2 and math.isfinite(sma5) and close_p < sma5 and pnl_pct <= -1.5:
                return True, f"5일선 이탈 단기방어 ({pnl_pct:+.1f}%)", updated_stop

    # 3. 5-trading-day (7 calendar days) capital-rotation time-stop for stagnant swings
    if held_days >= KR_SHORT_SWING_MAX_CALENDAR_DAYS and pnl_pct < 1.5:
        return True, f"단기스윙 시간청산 ({held_days}일 경과 · {pnl_pct:+.1f}%)", updated_stop

    return False, "", updated_stop


def _rank_kr_short_swing_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Rank KRX candidates by 3-day swing score + foreign/institution double-buy (쌍끌이) bonus."""
    df = candidates.copy()
    if "3일 점수" in df.columns:
        base_score = pd.to_numeric(df["3일 점수"], errors="coerce").fillna(50.0)
        f_flow = pd.to_numeric(df["외인(억)"], errors="coerce").fillna(0.0) if "외인(억)" in df.columns else pd.Series(0.0, index=df.index)
        i_flow = pd.to_numeric(df["기관(억)"], errors="coerce").fillna(0.0) if "기관(억)" in df.columns else pd.Series(0.0, index=df.index)
        double_buy_bonus = ((f_flow > 0) & (i_flow > 0)).astype(float) * 12.0
        flow_bonus = ((f_flow + i_flow) / 50.0).clip(-5.0, 10.0)
        df["_kr_rank"] = base_score + double_buy_bonus + flow_bonus
        return df.sort_values("_kr_rank", ascending=False, kind="stable").drop(columns=["_kr_rank"])
    if "외인(억)" in df.columns:
        return df.sort_values("외인(억)", ascending=False, kind="stable")
    return df


def update_account(
    trade_date: str | date,
    candidates: pd.DataFrame,
    api: Any,
    data_path: str | Path = DEFAULT_DATA_PATH,
    ai_evaluator: Any | None = None,
    broker_executor: Any | None = None,
    enable_signal_exit: bool = False,
    enable_partial_tp: bool = False,
    held_frames: dict[str, pd.DataFrame] | None = None,
    session: dict | None = None,
    candidate_frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Apply one close's exits, entries, and equity snapshot exactly once."""
    if isinstance(trade_date, datetime):
        parsed_date = trade_date.date()
    elif isinstance(trade_date, date):
        parsed_date = trade_date
    else:
        parsed_date = datetime.strptime(trade_date, "%Y%m%d").date()
    if parsed_date < START_DATE:
        return load_account(data_path)
    date_key = parsed_date.strftime("%Y%m%d")
    path = Path(data_path)

    with _account_lock(path):
        account = load_account(path)
        last_date = account["last_updated_date"]
        if session:
            lab.paper_only()
            broker_executor = None
            if account.get("session",{}).get("day")!=date_key:
                account["session"] = {"day":date_key,"reviewed":[]}
            book = account["session"]
            book.update(session)
        if last_date == date_key and not session:
            LOGGER.info("가상계좌 %s 업데이트가 이미 완료되어 생략합니다.", date_key)
            return account
        if last_date and date_key < last_date:
            raise ValueError(f"가상계좌는 과거 날짜로 갱신할 수 없습니다: {last_date} 이후 날짜를 사용하세요.")

        for ticker, position in list(account["holdings"].items()):
            if session:
                current = _kr_quote(ticker)
                book.setdefault("held_ticks",{})[ticker] = current.get("timestamp") if current else None
                if not current:
                    candidates = candidates.head(0)
                    continue
                prices = dict.fromkeys(["시가","고가","저가","종가"],current["close"])
            else:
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
                is_profit_stop = fill_price >= float(position["buy_price"]) * 1.003
                closed_info = _close_position(
                    account,
                    ticker,
                    position,
                    date_key,
                    fill_price,
                    "목표익절" if is_profit_stop else "손절",
                    detail_reason="단기스윙 본절/트레일링 익절" if is_profit_stop else None,
                )
            elif session and position.get("review_after",0)>time.time():
                position["current_price"] = prices["종가"]
            elif target_hit:
                fill_price = (
                    prices["시가"]
                    if prices["시가"] > float(position["target_price"])
                    else float(position["target_price"])
                )
                exit_check = evaluate_gpt_exit_candidate_sync(
                    market="KRX", symbol=ticker, name=str(position.get("name", ticker)),
                    price=fill_price, buy_price=float(position["buy_price"]),
                    exit_signal="Astra가 승인한 매수 당시 목표가 도달",
                    tv_score=position.get("tv_score"), ohlcv=(held_frames or {}).get(ticker),
                    caller_source="KR_PAPER_EXIT", feedback=outcome_context("KRX",account),
                )
                dec_px = fill_price
                recheck_ok = True
                if session:
                    position["review_after"] = time.time()+1800
                    latest = _kr_quote(ticker) if exit_check.approved else None
                    if exit_check.approved:
                        if not latest or latest["close"] < position["target_price"]:
                            recheck_ok = False
                        else:
                            prices["종가"] = fill_price = latest["close"]
                sell_rec = lab.build_decision_record(
                    market="KRX",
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
                lab.annotate(account, date_key, account.get("session", {}).get("regime", "unknown"), dec_px, market="KRX")
                if exit_check.approved and not recheck_ok:
                    continue
                if exit_check.approved and enable_partial_tp and not position.get("tp1_taken") and int(position["shares"]) >= 2:
                    closed_info = _partial_close_position(
                        account, ticker, position, date_key, fill_price, prices["종가"]
                    )
                elif exit_check.approved:
                    closed_info = _close_position(
                        account,
                        ticker,
                        position,
                        date_key,
                        fill_price,
                        "목표익절",
                        detail_reason="2차 러너 목표익절" if position.get("tp1_taken") else None,
                    )
                    lab.link_closed_trade("KRX", position.get("learning_id"), {"sell_date": date_key, "sell_price": fill_price, "exit_decision_id": sell_rec["decision_id"], "reason": "목표익절"})
                else:
                    position["current_price"] = prices["종가"]
            else:
                sig_exit, sig_reason = (False, "")
                if enable_signal_exit and (not session or position["buy_date"]!=date_key):
                    kr_frame = (held_frames or {}).get(ticker)
                    kr_exit, kr_reason, new_stop = evaluate_kr_short_swing_exit(
                        position, prices, parsed_date, kr_frame
                    )
                    if new_stop is not None:
                        position["stop_price"] = new_stop
                    if session and kr_frame is not None and sum(kr_frame.index.strftime("%Y%m%d")>=position["buy_date"])>=10:
                        sig_exit, sig_reason = True,"확정 일봉 10개 경과 · 보유 재심사"
                    elif kr_exit:
                        sig_exit, sig_reason = True, kr_reason
                    elif kr_frame is not None:
                        from live_executor import evaluate_chart_sell_signal

                        sig_exit, sig_reason = evaluate_chart_sell_signal(kr_frame)
                if sig_exit:
                    exit_check = evaluate_gpt_exit_candidate_sync(
                        market="KRX", symbol=ticker, name=str(position.get("name", ticker)),
                        price=prices["종가"], buy_price=float(position["buy_price"]),
                        exit_signal=sig_reason, tv_score=position.get("tv_score"),
                        ohlcv=kr_frame, caller_source="KR_PAPER_EXIT", feedback=outcome_context("KRX",account),
                    )
                    dec_px = prices["종가"]
                    recheck_ok = True
                    if session:
                        position["review_after"] = time.time()+1800
                        if exit_check.approved:
                            latest = _kr_quote(ticker)
                            if not latest:
                                recheck_ok = False
                            else:
                                prices["종가"] = latest["close"]
                    sell_rec = lab.build_decision_record(
                        market="KRX",
                        ticker=ticker,
                        name=str(position.get("name", ticker)),
                        action="SELL",
                        ai_decision=exit_check,
                        decision_price=dec_px,
                        entry_price=prices["종가"],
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
                    lab.annotate(account, date_key, account.get("session", {}).get("regime", "unknown"), dec_px, market="KRX")
                    if exit_check.approved and not recheck_ok:
                        continue
                    if exit_check.approved:
                        closed_info = _close_position(
                            account, ticker, position, date_key, prices["종가"],
                            "시그널 매도", detail_reason=sig_reason,
                        )
                        lab.link_closed_trade("KRX", position.get("learning_id"), {"sell_date": date_key, "sell_price": prices["종가"], "exit_decision_id": sell_rec["decision_id"], "reason": sig_reason})
                    else:
                        position["current_price"] = prices["종가"]
                else:
                    position["current_price"] = prices["종가"]
            if closed_info is not None and broker_executor is not None:
                idem_suffix = str(closed_info.get("idempotency_suffix") or "SELL")
                b_rec = broker_executor(
                    market="KRX",
                    symbol=ticker,
                    name=closed_info["name"],
                    side="SELL",
                    price=closed_info["price"],
                    quantity=closed_info["shares"],
                    source="KR_BOT",
                    signal_reason=closed_info["reason"],
                    idempotency_key=f"KRX:{date_key}:{ticker}:{idem_suffix}",
                )
                account.setdefault("broker_orders", []).append(b_rec)
                account["broker_orders"] = account["broker_orders"][-100:]

        if not candidates.empty:
            sorted_candidates = candidates if session else _rank_kr_short_swing_candidates(candidates)
            attempts = 0
            funnel = book.setdefault("funnel",{}) if session else {}
            previous = book.setdefault("buy_checks",{}) if session else {}
            for _, candidate in sorted_candidates.iterrows():
                if session and attempts>=5:
                    break
                if len(account["holdings"]) >= MAX_HOLDINGS:
                    break
                ticker = str(candidate["티커"]).zfill(6)
                if ticker in account["holdings"]:
                    continue
                if session:
                    if any(r.get("ticker")==ticker and r.get("sell_date")==date_key for r in account["closed_trades"]):
                        continue
                    last_review = previous.get(ticker)
                    if last_review and (last_review["count"]>=2 or time.time()-last_review["at"]<5400):
                        funnel[ticker] = "이전 판정 유지"
                        lab.record_candidate_event(market="KRX", day=date_key, ticker=ticker, name=str(candidate.get("종목명", ticker)), stage="pre_astra", status="rereview_wait", reason="재심사 대기(이전 판정 유지)")
                        continue
                    if ticker in book["reviewed"] and not last_review:
                        continue
                    q = session["tape"].get(ticker) if "tape" in session else _kr_quote(ticker)
                    if not q or ("timestamp" in q and not 0<=time.time()-q["timestamp"]<=90):
                        funnel[ticker] = "시세 미확인"
                        lab.record_candidate_event(market="KRX", day=date_key, ticker=ticker, name=str(candidate.get("종목명", ticker)), stage="pre_astra", status="stale_quote", reason="장중 실시간 시세 미확인/지연")
                        continue
                    close_price = q["close"]
                else:
                    close_price = float(candidate["현재가"])
                stop_price = float(candidate["추천손절(-2ATR)"])
                target_price = float(candidate["1차익절(+3ATR)"])
                if not all(
                    math.isfinite(value) and value > 0
                    for value in (close_price, stop_price, target_price)
                ) or not stop_price < close_price < target_price:
                    if session:
                        funnel[ticker] = "시세가 손절·목표 범위 밖"
                        lab.record_candidate_event(market="KRX", day=date_key, ticker=ticker, name=str(candidate.get("종목명", ticker)), stage="pre_astra", status="invalid_levels", reason="시세가 손절·목표 범위 밖", price=close_price if math.isfinite(close_price) else None, stop=stop_price if math.isfinite(stop_price) else None, target=target_price if math.isfinite(target_price) else None)
                    LOGGER.warning("%s: 유효하지 않은 진입 가격으로 매수를 건너뜁니다.", ticker)
                    continue

                ratio = (target_price-close_price)/(close_price-stop_price)
                if session:
                    if ratio<1.15:
                        funnel[ticker] = "손익비 미달"
                        continue
                    if last_review and (close_price>=last_review["price"]*.99 or ratio<last_review["ratio"]+.25):
                        funnel[ticker] = "가격·손익비 개선 대기"
                        continue
                slots_left = MAX_HOLDINGS - len(account["holdings"])
                allocation = min(
                    float(account["cash"]) / slots_left,
                    INITIAL_CAPITAL * 0.2,
                )
                group = lab.group_for("KRX",ticker,candidate)
                state_name = account.get("session",{}).get("regime","unknown")
                if session:
                    allocation = lab.allowance(account,"KRX",date_key,ticker,close_price,stop_price,
                                               allocation,state_name,group)
                    allocation *= float(candidate.get("_risk_scale",1))
                    if allocation<=0:
                        funnel[ticker] = "리스크 한도"
                        continue
                shares = math.floor(allocation / (close_price * (1.0 + BUY_FEE_RATE)))
                if shares < 1:
                    if session:
                        funnel[ticker] = "모의 주문 수량 부족"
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
                    "deep_analysis": True,
                    "caller_source": "KR_PAPER_BOT",
                }
                if ai_evaluator is None:
                    ai_kwargs["feedback"] = outcome_context("KRX",account)
                    cand_ohlcv = (candidate_frames or {}).get(ticker)
                    if cand_ohlcv is None and held_frames:
                        cand_ohlcv = held_frames.get(ticker)
                    if cand_ohlcv is None or cand_ohlcv.empty or pd.Timestamp(cand_ohlcv.index[-1]).strftime("%Y%m%d") != (session["signal_day"] if session else date_key):
                        if session:
                            funnel[ticker] = "확정 일봉 누락"
                        continue
                    last = cand_ohlcv.iloc[-1]
                    observed = float(last.get("close",last.get("종가",0)))
                    if not math.isfinite(observed) or abs(observed-close_price) > close_price * (0.04 if session else 0.002):
                        if session:
                            funnel[ticker] = "확정봉 대비 가격 괴리"
                        continue
                    ai_kwargs["ohlcv"] = cand_ohlcv
                if session:
                    ai_kwargs["regime"] = state_name
                    ai_kwargs["extra_context"] = f"시장={lab.STYLES[state_name]} · " + ai_kwargs["extra_context"]
                    if q.get("volume"):
                        ai_kwargs["extra_context"] += f" · 키움 장중 누적 거래량 {q['volume']:.0f}주"
                        flow = q.get("flow")
                        if flow:
                            ai_kwargs["extra_context"] += (f" · 잠정 수급 {flow['as_of']} (일자 미제공, 참고용) "
                                f"외인 {flow['foreign']} 기관 {flow['institution']}")
                decision_price = close_price
                ai_check = (ai_evaluator or evaluate_trade_candidate_sync)(**ai_kwargs)
                if session:
                    status = ((ai_check.details or {}).get("gpt_primary") or {}).get("status")
                    attempts += 1
                    if status=="ok":
                        if ticker not in book["reviewed"]:
                            book["reviewed"].append(ticker)
                        previous[ticker] = dict(count=(last_review or {}).get("count",0)+1,at=time.time(),
                                                price=close_price,ratio=ratio)
                    funnel[ticker] = "Astra 심사 완료" if status=="ok" else "Astra 심사 보류"
                    if ai_check.approved:
                        px,cap = lab.quote_fill("KRX",_kr_quote(ticker),"BUY",allocation)
                        revised = reprice_buy(px,close_price,stop_price,target_price,cap,BUY_FEE_RATE,0)
                        if revised:
                            close_price,shares,notional,buy_fee = revised
                            shares = int(shares)
                        else:
                            ai_check = type(ai_check)(False,ai_check.score,"시세 재확인 실패 · 미체결",ai_check.model,False,ai_check.details)
                cand_tv_score = int(candidate["3일 점수"]) if candidate.get("3일 점수") is not None and pd.notna(candidate.get("3일 점수")) else None
                cand_tv_tags = str(candidate.get("추천 사유") or "")
                cand_ml_prob = float(candidate["ML 승률(%)"]) if candidate.get("ML 승률(%)") is not None and pd.notna(candidate.get("ML 승률(%)")) else None
                learn_id = f"KRX:{ticker}:{date_key}:{close_price:.4f}" if (not ai_check.skipped and ai_check.approved) else None
                buy_rec = lab.build_decision_record(
                    market="KRX",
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
                    tv_tags=cand_tv_tags,
                    ml_win_prob=cand_ml_prob,
                )
                account.setdefault("ai_decisions", []).append(buy_rec)
                lab.annotate(account, date_key, state_name, decision_price, market="KRX")
                if not ai_check.skipped:
                    if session and status=="limit":
                        break
                    if not ai_check.approved:
                        LOGGER.info("AI 필터 거절(%s %s): %s", ticker, name, ai_check.reason)
                        continue
                else:
                    LOGGER.warning("Astra 판정이 생략되어 KRX 신규 진입을 보류합니다: %s", ticker)
                    continue

                account["cash"] = round(float(account["cash"]) - notional - buy_fee, 2)
                holding_record: dict[str, Any] = {
                    "ticker": ticker,
                    "name": name,
                    "buy_date": date_key,
                    "buy_price": close_price,
                    "entry_price": decision_price,
                    "shares": shares,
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
                if cand_tv_tags:
                    holding_record["tv_tags"] = cand_tv_tags
                if candidate.get("SEPA"):
                    holding_record["sepa_score"] = str(candidate["SEPA"])
                if cand_ml_prob is not None:
                    holding_record["ml_win_prob"] = cand_ml_prob
                if candidate.get("Half-Kelly(%)") is not None and pd.notna(candidate.get("Half-Kelly(%)")):
                    holding_record["kelly_weight_pct"] = float(candidate["Half-Kelly(%)"])
                if not ai_check.skipped:
                    holding_record["ai_score"] = ai_check.score
                    holding_record["ai_reason"] = ai_check.reason
                    holding_record["gpt_shadow"] = buy_rec.get("gpt_shadow")
                    holding_record["gemini_advisory"] = buy_rec.get("gemini_advisory")
                    holding_record["local_quant"] = buy_rec.get("local_quant")
                    holding_record["learning_id"] = learn_id
                if session:
                    holding_record.update(risk_group=group,regime=state_name,paper_slip=lab.COST["KRX"][2])
                account["holdings"][ticker] = holding_record
                lab.link_fill("KRX", buy_rec["decision_id"], learn_id, {"fill_status": "filled", "trade_date": date_key, "fill_price": close_price, "quantity": shares, "buy_fee": round(buy_fee, 2)})
                entry_reason = (
                    f"스캔 통과 진입 · AI {ai_check.score}점 ({ai_check.reason})"
                    if not ai_check.skipped
                    else "스캔 통과 진입"
                )
                record_trade_event(
                    account, trade_date=date_key,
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

        if session:
            book["quotes_seen"] = {}
            for k,v in account["holdings"].items():
                ts = book.get("held_ticks",{}).get(k)
                book["quotes_seen"][k] = (f"{v['current_price']:,.0f}원 · {datetime.fromtimestamp(ts,ZoneInfo('Asia/Seoul')):%H:%M:%S}"
                                          if ts else "신규 편입 또는 시세 미확인")
            if book.get("scan_state")=="정상" and not book.get("selection",{}).get("eligible"):
                book["scan_note"]="매수 검토 가능 후보 없음"
            else:
                book["scan_note"] = ("후보별 최근 상태 · "+" · ".join(f"{reason} {n}개" for reason,n in
                __import__("collections").Counter(book.get("funnel",{}).values()).items())) if book.get("funnel") else "확정 일봉 후보 대기"
        equity = float(account["cash"]) + sum(
            float(position["current_price"]) * int(position["shares"])
            for position in account["holdings"].values()
        )
        initial_capital = float(account["initial_capital"])
        if account["history"] and account["history"][-1]["date"]==date_key:
            account["history"].pop()
        account["history"].append(
            {
                "date": date_key,
                "equity": round(equity, 2),
                "return_pct": round((equity / initial_capital - 1.0) * 100.0, 4),
            }
        )
        account["last_updated_date"] = date_key
        if session:
            lab.mark(account)
        _save_account(account, path)
        if session:
            lab.archive("KRX",account,date_key)
        return account


def run_daily_update(
    trade_date: str | None = None,
    data_path: str | Path = DEFAULT_DATA_PATH,
    strategy_mode: str = "swing_3d",
) -> dict[str, Any]:
    """Prepare confirmed Kiwoom bars or check the local paper portfolio."""
    from dataclasses import replace
    from dotenv import load_dotenv

    from kr_swing_scanner import (
        ScannerConfig,
        _get_stock_api,
        get_recent_business_day,
        run_scanner,
    )

    load_dotenv(Path(__file__).with_name(".env"), override=False)

    lab.paper_only()
    tz = ZoneInfo("Asia/Seoul")
    now = datetime.now(tz)
    queue = Path(data_path).with_name("kr_swing_signals.json")
    from session_watch import regular
    if now.weekday()>=5 or (now.strftime("%Y%m%d") in {"20261231","20270101"}):
        return load_account(data_path)
    if regular("KRX",now):
        return _kr_session(data_path,queue,now)
    if now.date().isoformat()=="2027-01-04" and now.hour==9:
        return load_account(data_path)
    if now.hour < 16 and not 6<=now.hour<9:
        return load_account(data_path)

    api = _get_stock_api()
    effective_date = trade_date or get_recent_business_day(api)
    parsed_date = datetime.strptime(effective_date,"%Y%m%d").date()
    account = load_account(data_path)
    if parsed_date < START_DATE or not (parsed_date==now.date() if now.hour>=16 else 0<(now.date()-parsed_date).days<=5):
        return account
    cfg = replace(ScannerConfig.from_environment(),strategy_mode=strategy_mode,request_delay_seconds=0.0)
    candidates = run_scanner(cfg,end_date=effective_date,send_alert=False)
    symbols = set(account["holdings"])
    if not candidates.empty:
        candidates = _rank_kr_short_swing_candidates(candidates).head(18)
        symbols.update(candidates["티커"].astype(str).str.zfill(6))
    frames = {}
    for code in sorted(symbols):
        try:
            frames[code] = api.kr_daily(code,effective_date).to_json(orient="split",date_format="iso")
        except RuntimeError:
            if code in account["holdings"]:
                raise
            LOGGER.warning("Kiwoom daily frame missing %s",code)
    if symbols and not frames:
        raise RuntimeError("키움 일봉 전체 누락")
    index = api.index(end=effective_date)
    if index.index[-1].date()!=parsed_date:
        raise RuntimeError("키움 코스피 기준일 확인 필요")
    state = lab.regime(index)
    _save_account(dict(day=effective_date,regime=state,benchmark="^KS11",frames=frames,
                       source="KIWOOM",prepared_for=now.strftime("%Y%m%d") if now.hour<9 else None,
                       candidates=json.loads(candidates.to_json(orient="records"))),queue)
    LOGGER.info("KRX next session prepared %s: %s candidates, %s frames, %s",effective_date,len(candidates),len(frames),state)
    return account


def _kr_quote(ticker):
    from kiwoom_market import market
    try:
        return market().kr_quote(ticker)
    except Exception as exc:
        LOGGER.warning("Kiwoom KR quote unavailable %s (%s)",ticker,type(exc).__name__)
        return None


def _kr_session(data_path,queue,now):
    from io import StringIO
    account = load_account(data_path)
    book = account.get("session",{})
    from session_watch import regular
    scan = regular("KRX",now,entry=True)
    if not scan and not account["holdings"]:
        return account
    KST=ZoneInfo("Asia/Seoul")
    session = dict(checked=now.isoformat(),source="KIWOOM",regime=book.get("regime","unknown"))
    frames, candidates = {},pd.DataFrame()
    session["scan_state"] = "신규 진입 종료" if not scan else "신호 파일 없음"
    if scan and queue.is_file():
        try:
            payload = json.loads(queue.read_text(encoding="utf-8"))
            day = datetime.strptime(payload["day"],"%Y%m%d").date()
            session["scan_state"] = "기준일 또는 데이터 출처 불일치"
            if payload.get("source")=="KIWOOM" and 0 < (now.date()-day).days <= 5 and payload.get("prepared_for") in (None,now.strftime("%Y%m%d")):
                frames = {k:pd.read_json(StringIO(v),orient="split") for k,v in payload["frames"].items()}
                for df in frames.values():
                    df.index = pd.to_datetime(df.index)
                session.update(scan_state="정상",selection=dict(total=0,with_bars=0,eligible=0,held=0),
                               signal_day=payload["day"],regime=payload["regime"],benchmark=payload.get("benchmark"),last_scan=now.timestamp())
                prior = set(book.get("reviewed",[])) if book.get("day")==now.strftime("%Y%m%d") else set()
                df = pd.DataFrame(payload["candidates"])
                if not df.empty:
                    df["티커"] = df["티커"].astype(str).str.zfill(6)
                    available = df[df["티커"].isin(set(frames)-set(account["holdings"]))]
                    candidates = lab.rank(available,frames,session["regime"],"티커")
                    session["selection"] = dict(total=len(df),with_bars=int(df["티커"].isin(frames).sum()),
                        held=int(df["티커"].isin(account["holdings"]).sum()),eligible=len(candidates))
                    if not candidates.empty:
                        # Previously reviewed candidates come after the rest of the list.
                        prior = set(book.get("reviewed",[])) if book.get("day")==now.strftime("%Y%m%d") else set()
                        reviewed = candidates["티커"].isin(prior)
                        candidates = pd.concat([candidates[~reviewed],candidates[reviewed]])
        except (OSError,ValueError,KeyError,TypeError):
            session["scan_state"]="신호 파일 해석 실패"
            frames,candidates = {},pd.DataFrame()
            LOGGER.warning("KRX cached signals unavailable")
    from kiwoom_market import market,number,fresh_time
    feed = {}
    session.update(tape=feed,flow_state="잠정 수급 대기")
    if not candidates.empty:
        codes = candidates["티커"].tolist()
        try:
            provider = market()
            quotes = provider.kr_snapshots(codes)
            for t,r in quotes.items():
                try:
                    ts = fresh_time(r["dt"],r["cntr_tm"],datetime.now(KST),"090000","152000",90)
                    px,vol = number(r["cur_prc"]),number(r["trde_qty"])
                    if px and vol:
                        feed[t]=dict(close=px,volume=vol,timestamp=ts)
                except (ValueError,RuntimeError,KeyError):
                    continue
            if not feed:
                session["scan_state"]="시세 지연 또는 거래 공백"
            for t in list(feed):
                try:
                    flow=provider.provisional_flow(t,datetime.now(KST))
                    if flow is not None:
                        feed[t]["flow"]=flow
                except Exception as exc:
                    LOGGER.warning("Kiwoom flow %s %s",t,type(exc).__name__)
                    break
            session["flow_state"]=f"장중 잠정 {sum('flow' in v for v in feed.values())}/{len(feed)} · 미확인 시 마감 수급만 사용"
        except Exception as exc:
            session["scan_state"]="시세 조회 오류 · "+type(exc).__name__
            LOGGER.warning("Kiwoom snapshot unavailable %s", type(exc).__name__)
    return update_account(now.date(),candidates,None,data_path,enable_signal_exit=bool(frames),
                          enable_partial_tp=True,held_frames=frames,candidate_frames=frames,session=session)
