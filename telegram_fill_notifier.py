"""Independent read-only Telegram paper fill notifier with persistent SQLite queue.

Watches confirmed paper BUY/SELL fills in KRX, US, and UPBIT paper ledgers without
modifying any trading, learning, or risk-management logic. Uses the free Telegram
Bot API only, allows only positive personal chat IDs, never sends historical fills
on first boot, and never logs or persists bot tokens.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import sqlite3
import sys
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from unified_home_image import render_unified_home_image

LOGGER = logging.getLogger("minho.telegram_notifier")
KST = ZoneInfo("Asia/Seoul")

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "telegram_notifier.sqlite3"
DEFAULT_LEDGER_FILES: dict[str, str] = {
    "KRX": "minhobot_paper.json",
    "US": "us_paper.json",
    "UPBIT": "upbit_paper.json",
}
MARKET_LABELS: dict[str, str] = {
    "KRX": "한국주식",
    "US": "미국주식",
    "UPBIT": "코인",
}
MARKET_ICONS: dict[str, str] = {
    "KRX": "🇰🇷",
    "US": "🇺🇸",
    "UPBIT": "🪙",
}

BUY_SIDES = {"매수", "BUY"}
SELL_KEYWORDS = ("매도", "손절", "익절", "청산", "SELL")

ACCOUNT_STATUS_COMMANDS = {"계좌현황", "/계좌현황", "/status", "/account"}
TRADE_COMMAND_FIRST_TOKENS = {
    "/buy",
    "/sell",
    "/order",
    "/trade",
    "/close",
    "buy",
    "sell",
    "order",
    "trade",
    "매수",
    "매도",
    "주문",
    "청산",
    "손절",
    "익절",
}
TRADE_COMMAND_PREFIXES = ("매수", "매도", "주문", "청산", "손절", "익절")
TRADE_REJECT_MESSAGE = (
    "[MinhoView | 읽기 전용 안내]\n"
    "매매·주문 명령은 지원하지 않습니다.\n"
    "모의계좌 조회는 '계좌현황' 메시지를 보내주세요."
)
COMMAND_OFFSET_META_KEY = "telegram_update_offset"
TELEGRAM_MAX_MESSAGE_CHARS = 3900

POLL_INTERVAL_SECONDS = 2.0
MAX_DELIVERY_ATTEMPTS = 5
BACKOFF_SCHEDULE_SECONDS: tuple[int, ...] = (5, 15, 45, 120, 300)
HTTP_TIMEOUT_SECONDS = 10.0

_TOKEN_REDACT_RE = re.compile(r"bot\d+:[A-Za-z0-9_\-]{10,}")
_TOKEN_FORMAT_RE = re.compile(r"^\d+:[A-Za-z0-9_\-]{20,}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deliveries (
    fill_id TEXT PRIMARY KEY,
    market TEXT NOT NULL,
    direction TEXT NOT NULL,
    ticker TEXT NOT NULL,
    event_ts TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    sent_at REAL,
    telegram_message_id INTEGER,
    last_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_deliveries_status_next
    ON deliveries(status, next_attempt_at);
CREATE TABLE IF NOT EXISTS group_deliveries (
    fill_id TEXT PRIMARY KEY,
    market TEXT NOT NULL,
    direction TEXT NOT NULL,
    ticker TEXT NOT NULL,
    event_ts TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    sent_at REAL,
    telegram_message_id INTEGER,
    last_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_group_deliveries_status_next
    ON group_deliveries(status, next_attempt_at);
"""


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


def sanitize_text(value: Any, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Strip any accidentally echoed Telegram bot tokens or configured secrets from error/log text."""
    text = _TOKEN_REDACT_RE.sub("bot[REDACTED]", str(value or "").strip())
    for secret in extra_secrets:
        s = str(secret or "").strip()
        if s and len(s) >= 6:
            text = text.replace(s, "[REDACTED]")
    env_tok = os.getenv("TELEGRAM_TOKEN", "").strip()
    if env_tok and len(env_tok) >= 10:
        text = text.replace(env_tok, "[REDACTED]")
    for env_key in ("TELEGRAM_CHAT_ID", "TELEGRAM_GROUP_CHAT_ID"):
        val = os.getenv(env_key, "").strip()
        if val and len(val) >= 6:
            text = text.replace(val, "[REDACTED]")
    if len(text) > 220:
        return text[:217] + "..."
    return text


def validate_telegram_group_config(token: str | None, group_chat_id: str | None) -> tuple[bool, str]:
    """Validate Telegram bot token and approved private group/supergroup (negative integer) chat ID."""
    tok = str(token or "").strip()
    gid = str(group_chat_id or "").strip()
    if not tok:
        return False, "TELEGRAM_TOKEN 미설정"
    if not _TOKEN_FORMAT_RE.match(tok):
        return False, "TELEGRAM_TOKEN 형식 오류"
    if not gid:
        return False, "TELEGRAM_GROUP_CHAT_ID 미설정"
    if not re.fullmatch(r"-\d+", gid) or int(gid) >= 0:
        return False, "TELEGRAM_GROUP_CHAT_ID는 음의 정수 그룹 채팅 ID여야 합니다"
    return True, "OK"


def validate_telegram_config(token: str | None, chat_id: str | None) -> tuple[bool, str]:
    """Validate Telegram bot token format and ensure personal (positive integer) chat ID only."""
    tok = str(token or "").strip()
    cid = str(chat_id or "").strip()
    if not tok:
        return False, "TELEGRAM_TOKEN 미설정"
    if not _TOKEN_FORMAT_RE.match(tok):
        return False, "TELEGRAM_TOKEN 형식 오류"
    if not cid:
        return False, "TELEGRAM_CHAT_ID 미설정"
    if cid.startswith("-"):
        return False, "그룹/채널 ID 금지 (개인 채팅 ID만 허용)"
    if not cid.isdigit() or int(cid) <= 0:
        return False, "TELEGRAM_CHAT_ID는 양의 정수 개인 채팅 ID여야 합니다"
    return True, "OK"


def classify_fill_side(side: Any) -> str | None:
    """Classify a trade_logs entry side into BUY, SELL, or None (ignore non-fills)."""
    raw = str(side or "").strip()
    if not raw:
        return None
    up = raw.upper()
    if raw in BUY_SIDES or up in BUY_SIDES:
        return "BUY"
    if any(kw in raw or kw in up for kw in SELL_KEYWORDS):
        return "SELL"
    return None


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _format_kst_time(raw_ts: Any) -> str:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) and raw_ts > 0:
        return datetime.fromtimestamp(float(raw_ts), tz=KST).strftime("%y.%m.%d %H:%M KST")
    if not raw_ts or not isinstance(raw_ts, str):
        return "미확인"
    cleaned = raw_ts.strip()
    if not cleaned:
        return "미확인"
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        if len(cleaned) == 8 and cleaned.isdigit():
            try:
                dt = datetime.strptime(cleaned, "%Y%m%d")
                return dt.strftime("%y.%m.%d")
            except ValueError:
                return "미확인"
        return "미확인"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    else:
        dt = dt.astimezone(KST)
    return dt.strftime("%y.%m.%d %H:%M KST")


def _format_money(value: float | None, market: str, *, allow_sub_krw: bool = False) -> str:
    if value is None:
        return "미확인"
    neg = value < 0
    abs_val = abs(value)
    sign = "-" if neg else ""
    if market == "US":
        return f"{sign}${abs_val:,.2f}"
    # KRX and UPBIT use KRW
    if allow_sub_krw and market == "UPBIT" and 0 < abs_val < 100.0:
        formatted = f"{abs_val:,.4f}".rstrip("0").rstrip(".")
        return f"{sign}{formatted}원"
    if allow_sub_krw and market == "UPBIT" and 0 < abs_val < 1000.0 and not math.isclose(abs_val, round(abs_val)):
        formatted = f"{abs_val:,.2f}".rstrip("0").rstrip(".")
        return f"{sign}{formatted}원"
    return f"{sign}{round(abs_val):,}원"


def _format_quantity(value: float | None, market: str) -> str:
    if value is None or value <= 0:
        return "미확인"
    unit = "개" if market == "UPBIT" else "주"
    if market == "UPBIT":
        txt = f"{value:,.8f}".rstrip("0").rstrip(".")
        return f"{txt}{unit}"
    if math.isclose(value, round(value), abs_tol=1e-6):
        return f"{int(round(value)):,}{unit}"
    txt = f"{value:,.4f}".rstrip("0").rstrip(".")
    return f"{txt}{unit}"


def _format_return_pct(value: float | None) -> str:
    if value is None:
        return "미확인"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f}%"


def _display_symbol(market: str, event: dict[str, Any]) -> str:
    ticker = str(event.get("ticker") or "").strip()
    name = str(event.get("name") or "").strip()
    if not ticker and not name:
        return "미확인"
    if market == "KRX":
        if ticker and name and name != ticker:
            return f"{ticker} {name}"
        return ticker or name
    return ticker or name


def compute_fill_id(market: str, event: dict[str, Any], occurrence: int = 0) -> str:
    """Create a deterministic SHA-256 fill identifier for idempotent deduplication."""
    payload = [
        market,
        str(event.get("timestamp") or ""),
        str(event.get("trade_date") or ""),
        str(event.get("side") or ""),
        str(event.get("ticker") or ""),
        _finite_float(event.get("fill_price")),
        _finite_float(event.get("quantity")),
        _finite_float(event.get("amount")),
        _finite_float(event.get("fee_tax")),
        _finite_float(event.get("realized_pnl")),
        _finite_float(event.get("return_pct")),
        int(occurrence),
    ]
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def format_fill_message(market: str, event: dict[str, Any], direction: str) -> str:
    """Format a confirmed paper BUY/SELL fill into the exact Telegram notification text."""
    market_label = MARKET_LABELS.get(market, market)
    action_label = "모의 매수" if direction == "BUY" else "모의 매도"
    when_txt = _format_kst_time(event.get("timestamp"))
    symbol_txt = _display_symbol(market, event)

    fill_price = _finite_float(event.get("fill_price"))
    quantity = _finite_float(event.get("quantity"))
    amount = _finite_float(event.get("amount"))
    if amount is None and fill_price is not None and quantity is not None:
        amount = fill_price * quantity

    price_txt = _format_money(fill_price, market, allow_sub_krw=True)
    qty_txt = _format_quantity(quantity, market)
    amount_txt = _format_money(amount, market, allow_sub_krw=False)

    lines = [
        f"[{market_label} | {action_label}]",
        when_txt,
        f"{symbol_txt} | {price_txt} × {qty_txt}",
    ]
    if direction == "BUY":
        lines.append(f"매수금액 {amount_txt}")
    else:
        pnl = _finite_float(event.get("realized_pnl"))
        ret = _finite_float(event.get("return_pct"))
        lines.append(f"매도금액 {amount_txt}")
        lines.append(f"실현손익 {_format_money(pnl, market, allow_sub_krw=False)}")
        lines.append(f"수익률 {_format_return_pct(ret)}")
    return "\n".join(lines)


def _format_kst_time_full_year(raw_ts: Any) -> str:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) and raw_ts > 0:
        return datetime.fromtimestamp(float(raw_ts), tz=KST).strftime("%Y.%m.%d %H:%M KST")
    if not raw_ts or not isinstance(raw_ts, str):
        return "미확인"
    cleaned = raw_ts.strip()
    if not cleaned:
        return "미확인"
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return "미확인"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    else:
        dt = dt.astimezone(KST)
    return dt.strftime("%Y.%m.%d %H:%M KST")


def format_group_fill_message(
    market: str,
    event: dict[str, Any],
    direction: str,
    ledger: dict[str, Any] | None = None,
) -> str:
    """Format a confirmed paper BUY/SELL fill for the approved private group (mock account data only)."""
    market_label = MARKET_LABELS.get(market, market)
    action_label = "모의매수" if direction == "BUY" else "모의매도"
    when_txt = _format_kst_time_full_year(event.get("timestamp"))
    symbol_txt = _display_symbol(market, event)

    fill_price = _finite_float(event.get("fill_price"))
    quantity = _finite_float(event.get("quantity"))
    amount = _finite_float(event.get("amount"))
    if amount is None and fill_price is not None and quantity is not None:
        amount = fill_price * quantity

    price_txt = _format_money(fill_price, market, allow_sub_krw=True)
    qty_txt = _format_quantity(quantity, market)
    amount_txt = _format_money(amount, market, allow_sub_krw=False)

    acct_summary = summarize_paper_account(market, ledger) if isinstance(ledger, dict) else None
    cash_val = acct_summary["cash"] if acct_summary and acct_summary["available"] else None
    cum_ret = acct_summary["cumulative_return_pct"] if acct_summary and acct_summary["available"] else None

    lines = [
        f"[민호뷰 | {market_label} | {action_label}]",
        when_txt,
        f"{symbol_txt} | {price_txt} × {qty_txt}",
    ]
    if direction == "BUY":
        lines.append(f"매수금액: {amount_txt}")
    else:
        pnl = _finite_float(event.get("realized_pnl"))
        ret = _finite_float(event.get("return_pct"))
        lines.append(f"매도금액: {amount_txt}")
        lines.append(f"실현손익: {_format_money(pnl, market, allow_sub_krw=False)}")
        lines.append(f"수익률: {_format_return_pct(ret)}")
    lines.append(f"현금잔고: {_format_money(cash_val, market, allow_sub_krw=False)}")
    lines.append(f"계좌 누적수익률: {_format_return_pct(cum_ret)}")
    return "\n".join(lines)


def format_group_test_message(now: datetime | None = None) -> str:
    """Format an explicit, clearly labeled test push message for the approved private group."""
    ts = (now or datetime.now(KST)).astimezone(KST).strftime("%Y.%m.%d %H:%M KST")
    return "\n".join(
        [
            "[테스트 | 민호뷰 모의매매 그룹 알림]",
            ts,
            "한국·미국·코인 모의매매 체결 공유 그룹 연결 테스트입니다.",
            "실제 주문 및 실계좌와 무관한 모의투자 전용 알림입니다.",
        ]
    )


def format_test_message(now: datetime | None = None) -> str:
    """Format an explicit, clearly labeled test push message (never resembles a real fill)."""
    ts = (now or datetime.now(KST)).astimezone(KST).strftime("%y.%m.%d %H:%M KST")
    return "\n".join(
        [
            "[테스트 | MinhoView 텔레그램 알림]",
            ts,
            "한국·미국·코인 모의 체결 알림 연결 테스트입니다.",
            "실제 주문 및 매매 동작과 무관한 연결 확인 메시지입니다.",
        ]
    )


def _extract_quote_updated_at(ledger: dict[str, Any] | None) -> str:
    if not isinstance(ledger, dict):
        return "미확인"
    session = ledger.get("session") if isinstance(ledger.get("session"), dict) else {}
    for candidate in (
        session.get("quotes_at"),
        session.get("checked"),
        session.get("last_scan"),
        ledger.get("last_updated_date"),
    ):
        formatted = _format_kst_time(candidate)
        if formatted != "미확인":
            return formatted
    return "미확인"


def _display_holding_symbol(ticker: str, holding: dict[str, Any]) -> str:
    tk = str(holding.get("ticker") or ticker or "").strip()
    name = str(holding.get("name") or "").strip()
    if tk and name and name != tk:
        return f"{tk} {name}"
    return tk or name or "미확인"


def summarize_paper_account(market: str, ledger: dict[str, Any] | None) -> dict[str, Any]:
    """Read-only summary of one paper trading account ledger (no AI calls, no writes)."""
    if not isinstance(ledger, dict):
        return {
            "market": market,
            "available": False,
            "quote_updated_at": "미확인",
            "cash": None,
            "equity": None,
            "cumulative_return_pct": None,
            "holdings": [],
        }

    cash = _finite_float(ledger.get("cash"))
    initial_capital = _finite_float(ledger.get("initial_capital"))
    holdings_raw = ledger.get("holdings") if isinstance(ledger.get("holdings"), dict) else {}

    holdings_list: list[dict[str, Any]] = []
    holdings_value = 0.0
    all_holdings_priced = True

    for raw_ticker, pos in holdings_raw.items():
        if not isinstance(pos, dict):
            continue
        shares = _finite_float(pos.get("shares"))
        if shares is None or shares <= 0:
            continue
        buy_price = _finite_float(pos.get("buy_price"))
        current_price = _finite_float(pos.get("current_price"))
        if current_price is not None and current_price > 0:
            valuation: float | None = shares * current_price
            holdings_value += valuation
            pnl_pct = (
                ((current_price / buy_price) - 1.0) * 100.0
                if (buy_price is not None and buy_price > 0)
                else None
            )
        else:
            valuation = None
            pnl_pct = None
            all_holdings_priced = False
        holdings_list.append(
            {
                "ticker": str(pos.get("ticker") or raw_ticker),
                "symbol": _display_holding_symbol(str(raw_ticker), pos),
                "shares": shares,
                "buy_price": buy_price,
                "current_price": current_price,
                "valuation": valuation,
                "pnl_pct": pnl_pct,
            }
        )

    holdings_list.sort(
        key=lambda item: (
            item["valuation"] is None,
            -(item["valuation"] or 0.0),
            item["ticker"],
        )
    )

    if cash is not None and all_holdings_priced:
        equity: float | None = cash + holdings_value
    else:
        equity = None

    cumulative_return_pct: float | None = None
    if equity is not None and initial_capital is not None and initial_capital > 0:
        cumulative_return_pct = ((equity / initial_capital) - 1.0) * 100.0

    return {
        "market": market,
        "available": True,
        "quote_updated_at": _extract_quote_updated_at(ledger),
        "cash": cash,
        "equity": equity,
        "cumulative_return_pct": cumulative_return_pct,
        "holdings": holdings_list,
    }


def _trend_icon(value: float | None) -> str:
    if value is None:
        return "❔"
    if value > 0:
        return "🔴▲"
    if value < 0:
        return "🔵▼"
    return "➖"


def format_account_status_message(
    ledgers: dict[str, dict[str, Any] | None],
    *,
    now: datetime | None = None,
) -> str:
    """Format a clean, mobile-friendly read-only paper-account status card across all 3 markets."""
    queried_at = (now or datetime.now(KST)).astimezone(KST).strftime("%y.%m.%d %H:%M KST")
    divider = "━━━━━━━━━━━━━━━━━━"
    lines = [
        "📊 민호뷰 모의투자 계좌현황",
        f"🕒 {queried_at} · 모의투자(읽기 전용)",
        divider,
    ]
    for market in ("KRX", "US", "UPBIT"):
        icon = MARKET_ICONS.get(market, "📌")
        label = MARKET_LABELS.get(market, market)
        summary = summarize_paper_account(market, ledgers.get(market))
        lines.append("")
        lines.append(f"{icon} {label} (모의)")
        if not summary["available"]:
            lines.append("⚠️ 장부 상태: 미확인")
            continue
        lines.append(f"⏱ 시세갱신: {summary['quote_updated_at']}")
        ret_val = summary["cumulative_return_pct"]
        ret_txt = _format_return_pct(ret_val)
        eq_txt = _format_money(summary["equity"], market, allow_sub_krw=False)
        cash_txt = _format_money(summary["cash"], market, allow_sub_krw=False)
        lines.append(f"{_trend_icon(ret_val)} 누적수익률: {ret_txt}")
        lines.append(f"💰 평가자산: {eq_txt} · 현금: {cash_txt}")
        holdings = summary["holdings"]
        if not holdings:
            lines.append("📌 보유종목: 없음")
        else:
            lines.append(f"📌 보유종목 ({len(holdings)})")
            last_idx = len(holdings) - 1
            for idx, item in enumerate(holdings):
                branch = "└" if idx == last_idx else "├"
                indent = " " if idx == last_idx else "│"
                qty_txt = _format_quantity(item["shares"], market)
                avg_txt = _format_money(item["buy_price"], market, allow_sub_krw=True)
                cur_txt = _format_money(item["current_price"], market, allow_sub_krw=True)
                pnl_val = item["pnl_pct"]
                pnl_txt = _format_return_pct(pnl_val)
                pnl_badge = f"{_trend_icon(pnl_val)} {pnl_txt}" if pnl_val is not None else pnl_txt
                lines.append(f"  {branch} {item['symbol']} · {qty_txt}")
                lines.append(f"  {indent}  평단 {avg_txt} → 현재가 {cur_txt} ({pnl_badge})")
    lines.append("")
    lines.append(divider)
    lines.append("💡 조회: /status · /account · 계좌현황")
    return "\n".join(lines)


def split_telegram_message(text: str, max_chars: int = TELEGRAM_MAX_MESSAGE_CHARS) -> list[str]:
    """Split a long Telegram message cleanly along line boundaries."""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        add_len = len(line) + (1 if buf else 0)
        if buf and cur_len + add_len > max_chars:
            chunks.append("\n".join(buf))
            buf = [line]
            cur_len = len(line)
        else:
            buf.append(line)
            cur_len += add_len
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def classify_incoming_command(text: Any) -> str | None:
    """Classify an authorized message into read-only status, rejected trade, or ignore."""
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    # Allow optional leading @bot mention (e.g. "@MMASTRA_bot 계좌현황" or "@MMASTRA_bot /status")
    cleaned = re.sub(r"^@[A-Za-z0-9_]+\s+", "", raw).strip()
    if not cleaned:
        return None
    compact = re.sub(r"\s+", "", cleaned)
    lower_compact = compact.lower()
    if lower_compact in ACCOUNT_STATUS_COMMANDS:
        return "account_status"
    # Support Telegram group slash commands with @BotUsername suffix (e.g. "/status@MMASTRA_bot")
    if lower_compact.startswith("/"):
        slash_cmd = re.sub(r"@[a-z0-9_]+$", "", lower_compact)
        if slash_cmd in ACCOUNT_STATUS_COMMANDS:
            return "account_status"
    first_token = cleaned.split()[0].lower()
    first_token_base = re.sub(r"@[a-z0-9_]+$", "", first_token) if first_token.startswith("/") else first_token
    if first_token_base in TRADE_COMMAND_FIRST_TOKENS or any(compact.startswith(p) for p in TRADE_COMMAND_PREFIXES):
        return "trade_rejected"
    return None


def is_authorized_group_message(update: Any, allowed_group_chat_id: str) -> dict[str, Any] | None:
    """Return the message dict only if it came from the single registered approved group chat."""
    gid_str = str(allowed_group_chat_id or "").strip()
    if not re.fullmatch(r"-\d+", gid_str) or int(gid_str) >= 0:
        return None
    if not isinstance(update, dict):
        return None
    msg = update.get("message")
    if not isinstance(msg, dict):
        return None
    chat = msg.get("chat")
    if not isinstance(chat, dict):
        return None
    if chat.get("type") not in {"group", "supergroup"}:
        return None
    chat_id = chat.get("id")
    if isinstance(chat_id, bool) or not isinstance(chat_id, int) or chat_id >= 0:
        return None
    if str(chat_id) != gid_str:
        return None
    sender = msg.get("from")
    if isinstance(sender, dict) and sender.get("is_bot") is True:
        return None
    return msg


def is_authorized_private_message(update: Any, allowed_chat_id: str) -> dict[str, Any] | None:
    """Return the message dict only if it came from the single registered personal private chat."""
    cid_str = str(allowed_chat_id or "").strip()
    if not cid_str.isdigit() or int(cid_str) <= 0:
        return None
    if not isinstance(update, dict):
        return None
    msg = update.get("message")
    if not isinstance(msg, dict):
        return None
    chat = msg.get("chat")
    if not isinstance(chat, dict):
        return None
    if chat.get("type") != "private":
        return None
    chat_id = chat.get("id")
    if isinstance(chat_id, bool) or not isinstance(chat_id, int) or chat_id <= 0:
        return None
    if str(chat_id) != cid_str:
        return None
    sender = msg.get("from")
    if isinstance(sender, dict) and sender.get("is_bot") is True:
        return None
    return msg


def fetch_telegram_updates(
    token: str,
    offset: int | None = None,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> list[dict[str, Any]] | None:
    """Non-blocking Telegram getUpdates poll (returns None on transport/API error)."""
    tok = str(token or "").strip()
    if not _TOKEN_FORMAT_RE.match(tok):
        return None
    url = f"https://api.telegram.org/bot{tok}/getUpdates"
    payload: dict[str, Any] = {
        "limit": 50,
        "timeout": 0,
        "allowed_updates": ["message"],
    }
    if offset is not None:
        payload["offset"] = int(offset)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    opener = build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(262144)
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and data.get("ok") is True and isinstance(data.get("result"), list):
                return [item for item in data["result"] if isinstance(item, dict)]
            return None
    except Exception as exc:
        LOGGER.warning("텔레그램 수신 확인 실패(%s): %s", type(exc).__name__, sanitize_text(exc))
        return None


def _post_telegram_message(
    token: str,
    chat_id_int: int,
    text: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> tuple[str, int | None, int | None, str]:
    """Low-level Telegram sendMessage POST (caller must validate personal vs group chat_id first)."""
    url = f"https://api.telegram.org/bot{token.strip()}/sendMessage"
    body = json.dumps(
        {
            "chat_id": chat_id_int,
            "text": text,
            "disable_web_page_preview": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    opener = build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(65536)
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and data.get("ok") is True:
                msg_id = (data.get("result") or {}).get("message_id")
                return "sent", int(msg_id) if isinstance(msg_id, int) else None, None, "ok"
            desc = sanitize_text((data or {}).get("description") if isinstance(data, dict) else "invalid_response")
            return "failed", None, None, f"telegram_not_ok:{desc}"
    except HTTPError as exc:
        code = int(exc.code)
        retry_after: int | None = None
        desc = f"HTTP {code}"
        try:
            err_body = json.loads(exc.read(16384).decode("utf-8", errors="ignore"))
            if isinstance(err_body, dict):
                if err_body.get("description"):
                    desc = f"HTTP {code}: {sanitize_text(err_body['description'])}"
                ra = (err_body.get("parameters") or {}).get("retry_after")
                if isinstance(ra, (int, float)) and ra > 0:
                    retry_after = int(math.ceil(ra))
        except Exception:
            pass
        if retry_after is None and exc.headers:
            hdr_ra = exc.headers.get("Retry-After", "").strip()
            if hdr_ra.isdigit():
                retry_after = int(hdr_ra)
        if code == 429 or code >= 500:
            return "retry", None, retry_after, desc
        return "failed", None, None, desc
    except (TimeoutError, socket.timeout):
        return "uncertain", None, None, "timeout_after_request"
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return "uncertain", None, None, "timeout_after_request"
        return "retry", None, None, f"network_error:{sanitize_text(type(exc.reason).__name__)}"
    except Exception as exc:
        return "uncertain", None, None, f"unexpected:{sanitize_text(type(exc).__name__)}"


def send_telegram_bot_message(
    token: str,
    chat_id: str,
    text: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> tuple[str, int | None, int | None, str]:
    """Send one message to the operator's personal chat (positive integer chat_id only)."""
    ok_cfg, cfg_reason = validate_telegram_config(token, chat_id)
    if not ok_cfg:
        return "failed", None, None, cfg_reason
    return _post_telegram_message(token, int(chat_id.strip()), text, timeout=timeout)


def send_telegram_group_message(
    token: str,
    group_chat_id: str,
    text: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> tuple[str, int | None, int | None, str]:
    """Send one message to the approved private group chat (negative integer chat_id only)."""
    ok_cfg, cfg_reason = validate_telegram_group_config(token, group_chat_id)
    if not ok_cfg:
        return "failed", None, None, cfg_reason
    return _post_telegram_message(token, int(group_chat_id.strip()), text, timeout=timeout)


def _encode_multipart_photo(
    chat_id_int: int,
    photo_bytes: bytes,
    *,
    caption: str = "",
    filename: str = "minhoview_home.png",
) -> tuple[bytes, str]:
    boundary = f"----MinhoViewBoundary{int(time.time() * 1000)}"
    parts: list[bytes] = []

    def _add_field(name: str, value: str) -> None:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )

    _add_field("chat_id", str(chat_id_int))
    if caption:
        _add_field("caption", caption[:1000])
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="photo"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
    )
    parts.append(photo_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _post_telegram_photo(
    token: str,
    chat_id_int: int,
    photo_bytes: bytes,
    *,
    caption: str = "",
    filename: str = "minhoview_home.png",
    timeout: float = 20.0,
) -> tuple[str, int | None, int | None, str]:
    """Low-level Telegram sendPhoto POST (caller must validate personal vs approved group chat_id first)."""
    if not isinstance(photo_bytes, (bytes, bytearray)) or len(photo_bytes) < 100 or not bytes(photo_bytes).startswith(b"\x89PNG"):
        return "failed", None, None, "invalid_png_payload"
    url = f"https://api.telegram.org/bot{token.strip()}/sendPhoto"
    body, content_type = _encode_multipart_photo(
        chat_id_int,
        bytes(photo_bytes),
        caption=caption,
        filename=filename,
    )
    req = Request(
        url,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    opener = build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(65536)
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and data.get("ok") is True:
                msg_id = (data.get("result") or {}).get("message_id")
                return "sent", int(msg_id) if isinstance(msg_id, int) else None, None, "ok"
            desc = sanitize_text((data or {}).get("description") if isinstance(data, dict) else "invalid_response")
            return "failed", None, None, f"telegram_not_ok:{desc}"
    except HTTPError as exc:
        code = int(exc.code)
        retry_after: int | None = None
        desc = f"HTTP {code}"
        try:
            err_body = json.loads(exc.read(16384).decode("utf-8", errors="ignore"))
            if isinstance(err_body, dict):
                if err_body.get("description"):
                    desc = f"HTTP {code}: {sanitize_text(err_body['description'])}"
                ra = (err_body.get("parameters") or {}).get("retry_after")
                if isinstance(ra, (int, float)) and ra > 0:
                    retry_after = int(math.ceil(ra))
        except Exception:
            pass
        if code == 429 or code >= 500:
            return "retry", None, retry_after, desc
        return "failed", None, None, desc
    except (TimeoutError, socket.timeout):
        return "uncertain", None, None, "timeout_after_request"
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return "uncertain", None, None, "timeout_after_request"
        return "retry", None, None, f"network_error:{sanitize_text(type(exc.reason).__name__)}"
    except Exception as exc:
        return "uncertain", None, None, f"unexpected:{sanitize_text(type(exc.reason).__name__)}"


def send_telegram_bot_photo(
    token: str,
    chat_id: str,
    photo_bytes: bytes,
    *,
    caption: str = "",
    timeout: float = 20.0,
) -> tuple[str, int | None, int | None, str]:
    """Send one PNG image to the operator's personal chat (positive integer chat_id only)."""
    ok_cfg, cfg_reason = validate_telegram_config(token, chat_id)
    if not ok_cfg:
        return "failed", None, None, cfg_reason
    return _post_telegram_photo(token, int(chat_id.strip()), photo_bytes, caption=caption, timeout=timeout)


def send_telegram_group_photo(
    token: str,
    group_chat_id: str,
    photo_bytes: bytes,
    *,
    caption: str = "",
    timeout: float = 20.0,
) -> tuple[str, int | None, int | None, str]:
    """Send one PNG image to the approved private group chat (negative integer chat_id only)."""
    ok_cfg, cfg_reason = validate_telegram_group_config(token, group_chat_id)
    if not ok_cfg:
        return "failed", None, None, cfg_reason
    return _post_telegram_photo(token, int(group_chat_id.strip()), photo_bytes, caption=caption, timeout=timeout)


def format_home_image_caption(now: datetime | None = None, *, scheduled: bool = False) -> str:
    """Short non-admin caption paired with the shared unified home PNG snapshot."""
    ts = (now or datetime.now(KST)).astimezone(KST).strftime("%Y.%m.%d %H:%M KST")
    prefix = "📊 민호뷰 09시 정기 모의투자 현황" if scheduled else "📊 민호뷰 모의투자 계좌현황"
    return f"{prefix}\n🕒 {ts} · 한국·미국·코인 모의투자(읽기 전용)"


class TelegramFillNotifier:
    """Persistent, idempotent watcher that sends Telegram alerts for new confirmed paper fills."""

    def __init__(
        self,
        *,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        db_path: str | Path | None = None,
        ledger_files: dict[str, str] | None = None,
        token: str | None = None,
        chat_id: str | None = None,
        group_chat_id: str | None = None,
        sender: Callable[[str, str, str], tuple[str, int | None, int | None, str]] = send_telegram_bot_message,
        group_sender: Callable[[str, str, str], tuple[str, int | None, int | None, str]] | None = None,
        photo_sender: Callable[..., tuple[str, int | None, int | None, str]] | None = None,
        group_photo_sender: Callable[..., tuple[str, int | None, int | None, str]] | None = None,
        image_renderer: Callable[..., bytes] | None = None,
        update_fetcher: Callable[[str, int | None], list[dict[str, Any]] | None] = fetch_telegram_updates,
        clock: Callable[[], float] = time.time,
        max_attempts: int = MAX_DELIVERY_ATTEMPTS,
    ) -> None:
        self.data_dir = Path(data_dir)
        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            env_db = os.getenv("TELEGRAM_NOTIFIER_DB_PATH", "").strip()
            self.db_path = Path(env_db) if env_db else DEFAULT_DB_PATH
        self.ledger_files = dict(ledger_files or DEFAULT_LEDGER_FILES)
        self._token_override = token
        self._chat_id_override = chat_id
        self._group_chat_id_override = group_chat_id
        self.sender = sender
        self.group_sender = (
            group_sender
            if group_sender is not None
            else (send_telegram_group_message if sender is send_telegram_bot_message else sender)
        )
        # In production (real Telegram sender), default to real sendPhoto; in legacy text-only unit tests
        # that inject only a custom text `sender` without `photo_sender`, keep photo_sender=None for fallback.
        if photo_sender is not None:
            self.photo_sender: Callable[..., tuple[str, int | None, int | None, str]] | None = photo_sender
        elif sender is send_telegram_bot_message:
            self.photo_sender = send_telegram_bot_photo
        else:
            self.photo_sender = None

        if group_photo_sender is not None:
            self.group_photo_sender: Callable[..., tuple[str, int | None, int | None, str]] | None = group_photo_sender
        elif self.group_sender is send_telegram_group_message:
            self.group_photo_sender = send_telegram_group_photo
        else:
            self.group_photo_sender = None

        self.image_renderer: Callable[..., bytes] = image_renderer or render_unified_home_image
        self.update_fetcher = update_fetcher
        self.clock = clock
        self.max_attempts = max(1, int(max_attempts))
        self._ledger_fingerprints: dict[str, tuple[int, int]] = {}
        self._cmd_consecutive_errors: int = 0
        self._cmd_backoff_until: float = 0.0
        self._init_db()

    def _credentials(self) -> tuple[str, str]:
        tok = self._token_override if self._token_override is not None else os.getenv("TELEGRAM_TOKEN", "")
        cid = self._chat_id_override if self._chat_id_override is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        return tok.strip(), cid.strip()

    def _group_credentials(self) -> tuple[str, str]:
        tok = self._token_override if self._token_override is not None else os.getenv("TELEGRAM_TOKEN", "")
        gid = (
            self._group_chat_id_override
            if self._group_chat_id_override is not None
            else os.getenv("TELEGRAM_GROUP_CHAT_ID", "")
        )
        return tok.strip(), gid.strip()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)
        if os.name != "nt" and self.db_path.exists():
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    def recover_interrupted(self) -> int:
        """Mark any in-flight 'sending' rows from a prior crash as 'uncertain' (never double-send)."""
        with closing(self._connect()) as db, db:
            cur1 = db.execute(
                """UPDATE deliveries
                   SET status='uncertain', last_error='process_interrupted_during_send'
                   WHERE status='sending'"""
            )
            cur2 = db.execute(
                """UPDATE group_deliveries
                   SET status='uncertain', last_error='process_interrupted_during_send'
                   WHERE status='sending'"""
            )
            return int(cur1.rowcount) + int(cur2.rowcount)

    def _read_ledger(self, market: str) -> dict[str, Any] | None:
        path = self.data_dir / self.ledger_files[market]
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("%s 장부 읽기 보류(%s)", market, type(exc).__name__)
            return None
        return data if isinstance(data, dict) else None

    def _read_trade_logs(self, market: str) -> list[dict[str, Any]] | None:
        path = self.data_dir / self.ledger_files[market]
        if not path.is_file():
            return []
        data = self._read_ledger(market)
        if data is None:
            return None
        logs = data.get("trade_logs")
        if not isinstance(logs, list):
            return []
        return [item for item in logs if isinstance(item, dict)]

    def build_account_status_message(self, *, now: datetime | None = None) -> str:
        """Build a read-only 3-market paper account status report from existing ledgers."""
        ledgers = {market: self._read_ledger(market) for market in self.ledger_files}
        dt = now if now is not None else datetime.fromtimestamp(self.clock(), tz=KST)
        return format_account_status_message(ledgers, now=dt)

    def build_unified_home_image(
        self,
        *,
        now: datetime | None = None,
        output_path: str | Path | None = None,
    ) -> tuple[bytes | None, str]:
        """Generate the shared 3-market unified home PNG (returns (None, reason) on failure for text fallback)."""
        ledgers = {market: self._read_ledger(market) for market in self.ledger_files}
        dt = now if now is not None else datetime.fromtimestamp(self.clock(), tz=KST)
        try:
            if output_path is not None:
                data = self.image_renderer(ledgers, now=dt, output_path=output_path)
            else:
                data = self.image_renderer(ledgers, now=dt)
            if not isinstance(data, (bytes, bytearray)) or len(data) < 100 or not bytes(data).startswith(b"\x89PNG"):
                return None, "invalid_png_output"
            return bytes(data), "ok"
        except Exception as exc:
            err = sanitize_text(f"{type(exc).__name__}: {exc}")
            LOGGER.warning("통합홈 이미지 생성 실패 — 텍스트 응답으로 대체: %s", err)
            return None, err

    def _send_home_or_text(
        self,
        *,
        target: str,
        token: str,
        chat_id: str,
        png_bytes: bytes | None,
        fallback_text: str,
        caption: str,
    ) -> tuple[bool, str, str]:
        """Send shared unified home PNG to an already-validated personal or group chat; fall back to text on failure."""
        photo_fn = self.photo_sender if target == "personal" else self.group_photo_sender
        text_fn = self.sender if target == "personal" else self.group_sender

        if photo_fn is not None and png_bytes is not None:
            try:
                outcome, msg_id, _, detail = photo_fn(token, chat_id, png_bytes, caption=caption)
                if outcome == "sent":
                    return True, "photo", f"sent (message_id={msg_id})"
                LOGGER.warning("통합홈 이미지 발송 실패(%s: %s) — 텍스트 대체 발송", target, sanitize_text(detail))
            except Exception as exc:
                LOGGER.warning("통합홈 이미지 발송 예외(%s: %s) — 텍스트 대체 발송", target, type(exc).__name__)

        all_ok = True
        last_detail = "ok"
        for chunk in split_telegram_message(fallback_text):
            outcome, msg_id, _, detail = text_fn(token, chat_id, chunk)
            if outcome != "sent":
                all_ok = False
                last_detail = sanitize_text(detail)
            else:
                last_detail = f"sent (message_id={msg_id})"
        return all_ok, "text_fallback", last_detail

    def send_scheduled_home_snapshot(
        self,
        *,
        force: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Send the 09:00 KST unified home image to approved personal and group chats (deduped per day, text fallback)."""
        dt = (now if now is not None else datetime.fromtimestamp(self.clock(), tz=KST)).astimezone(KST)
        day_key = dt.strftime("%Y%m%d")
        result: dict[str, Any] = {
            "day": day_key,
            "personal": {"sent": False, "mode": "skipped", "detail": "not_configured"},
            "group": {"sent": False, "mode": "skipped", "detail": "not_configured"},
            "image_ok": False,
        }

        token, chat_id = self._credentials()
        p_ok, p_reason = validate_telegram_config(token, chat_id)
        g_token, group_chat_id = self._group_credentials()
        g_ok, g_reason = validate_telegram_group_config(g_token, group_chat_id)

        if not p_ok:
            result["personal"]["detail"] = p_reason
        if not g_ok:
            result["group"]["detail"] = g_reason

        p_meta_key = f"daily_home_snapshot:personal:{day_key}"
        g_meta_key = f"daily_home_snapshot:group:{day_key}"
        with closing(self._connect()) as db:
            p_already = db.execute("SELECT value FROM meta WHERE key=?", (p_meta_key,)).fetchone() is not None
            g_already = db.execute("SELECT value FROM meta WHERE key=?", (g_meta_key,)).fetchone() is not None

        need_p = p_ok and (force or not p_already)
        need_g = g_ok and (force or not g_already)
        if p_ok and not need_p:
            result["personal"]["detail"] = "already_sent_today"
        if g_ok and not need_g:
            result["group"]["detail"] = "already_sent_today"
        if not need_p and not need_g:
            return result

        png_bytes, img_detail = self.build_unified_home_image(now=dt)
        result["image_ok"] = png_bytes is not None
        if png_bytes is None:
            result["image_error"] = img_detail
        fallback_text = self.build_account_status_message(now=dt)
        caption = format_home_image_caption(dt, scheduled=True)

        if need_p:
            try:
                ok_send, mode, detail = self._send_home_or_text(
                    target="personal",
                    token=token,
                    chat_id=chat_id,
                    png_bytes=png_bytes,
                    fallback_text=fallback_text,
                    caption=caption,
                )
                result["personal"] = {"sent": ok_send, "mode": mode, "detail": detail}
                if ok_send:
                    with closing(self._connect()) as db, db:
                        db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (p_meta_key, dt.isoformat()))
            except Exception as exc:
                result["personal"] = {"sent": False, "mode": "error", "detail": sanitize_text(type(exc).__name__)}

        if need_g:
            try:
                ok_send, mode, detail = self._send_home_or_text(
                    target="group",
                    token=g_token,
                    chat_id=group_chat_id,
                    png_bytes=png_bytes,
                    fallback_text=fallback_text,
                    caption=caption,
                )
                result["group"] = {"sent": ok_send, "mode": mode, "detail": detail}
                if ok_send:
                    with closing(self._connect()) as db, db:
                        db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (g_meta_key, dt.isoformat()))
            except Exception as exc:
                LOGGER.warning("09시 그룹 통합홈 발송 격리 오류(%s): %s", type(exc).__name__, sanitize_text(exc))
                result["group"] = {"sent": False, "mode": "error", "detail": sanitize_text(type(exc).__name__)}

        return result

    def poll_commands(self) -> dict[str, int]:
        """Poll incoming Telegram messages and answer read-only mock account status for registered personal/group chats."""
        counts = {
            "seeded": 0,
            "replied": 0,
            "group_replied": 0,
            "rejected_trade": 0,
            "ignored": 0,
            "unauthorized": 0,
            "errors": 0,
            "skipped_backoff": 0,
        }
        token, chat_id = self._credentials()
        cfg_ok, _ = validate_telegram_config(token, chat_id)
        if not cfg_ok:
            return counts
        g_token, group_chat_id = self._group_credentials()
        group_ok, _ = validate_telegram_group_config(g_token, group_chat_id)

        now = self.clock()
        if now < self._cmd_backoff_until:
            counts["skipped_backoff"] += 1
            return counts

        with closing(self._connect()) as db:
            row = db.execute("SELECT value FROM meta WHERE key=?", (COMMAND_OFFSET_META_KEY,)).fetchone()
        stored_offset = int(row["value"]) if (row is not None and str(row["value"]).isdigit()) else None

        updates = self.update_fetcher(token, stored_offset)
        if updates is None:
            self._cmd_consecutive_errors += 1
            delay = min(300.0, 5.0 * (2 ** (self._cmd_consecutive_errors - 1)))
            self._cmd_backoff_until = now + delay
            counts["errors"] += 1
            return counts
        self._cmd_consecutive_errors = 0
        self._cmd_backoff_until = 0.0

        max_update_id: int | None = None
        for upd in updates:
            uid = upd.get("update_id")
            if isinstance(uid, int) and not isinstance(uid, bool):
                if max_update_id is None or uid > max_update_id:
                    max_update_id = uid

        # First run: advance offset past any historical messages without replying
        if stored_offset is None:
            next_offset = (max_update_id + 1) if max_update_id is not None else 0
            with closing(self._connect()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                    (COMMAND_OFFSET_META_KEY, str(next_offset)),
                )
            counts["seeded"] = len(updates)
            return counts

        if not updates:
            return counts

        next_offset = max(stored_offset, (max_update_id + 1) if max_update_id is not None else stored_offset)
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                (COMMAND_OFFSET_META_KEY, str(next_offset)),
            )

        need_account_status = False
        need_trade_reject = False
        need_group_status = False
        for upd in updates:
            msg = is_authorized_private_message(upd, chat_id)
            if msg is not None:
                cmd = classify_incoming_command(msg.get("text"))
                if cmd == "account_status":
                    need_account_status = True
                elif cmd == "trade_rejected":
                    need_trade_reject = True
                else:
                    counts["ignored"] += 1
                continue
            if group_ok:
                g_msg = is_authorized_group_message(upd, group_chat_id)
                if g_msg is not None:
                    cmd = classify_incoming_command(g_msg.get("text"))
                    if cmd == "account_status":
                        need_group_status = True
                    else:
                        # Group trade/setting commands and casual chat are silently ignored (read-only)
                        counts["ignored"] += 1
                    continue
            counts["unauthorized"] += 1

        report_text: str | None = None
        report_png: bytes | None = None
        report_caption = ""
        if need_account_status or need_group_status:
            req_dt = datetime.fromtimestamp(self.clock(), tz=KST)
            report_text = self.build_account_status_message(now=req_dt)
            report_caption = format_home_image_caption(req_dt, scheduled=False)
            if (need_account_status and self.photo_sender is not None) or (need_group_status and self.group_photo_sender is not None):
                report_png, _ = self.build_unified_home_image(now=req_dt)

        if need_account_status and report_text is not None:
            ok_send, _mode, _detail = self._send_home_or_text(
                target="personal",
                token=token,
                chat_id=chat_id,
                png_bytes=report_png,
                fallback_text=report_text,
                caption=report_caption,
            )
            if ok_send:
                counts["replied"] += 1
            else:
                counts["errors"] += 1

        if need_trade_reject:
            outcome, _, _, _ = self.sender(token, chat_id, TRADE_REJECT_MESSAGE)
            if outcome == "sent":
                counts["rejected_trade"] += 1
            else:
                counts["errors"] += 1

        if need_group_status and group_ok and report_text is not None:
            try:
                g_ok_send, _g_mode, _g_detail = self._send_home_or_text(
                    target="group",
                    token=g_token,
                    chat_id=group_chat_id,
                    png_bytes=report_png,
                    fallback_text=report_text,
                    caption=report_caption,
                )
                if g_ok_send:
                    counts["replied"] += 1
                    counts["group_replied"] += 1
                else:
                    counts["errors"] += 1
            except Exception as exc:
                LOGGER.warning("그룹 계좌현황 응답 격리 오류(%s): %s", type(exc).__name__, sanitize_text(exc))
                counts["errors"] += 1

        return counts

    def _extract_fills(self, market: str, logs: list[dict[str, Any]]) -> list[tuple[str, str, dict[str, Any]]]:
        seen_base: dict[str, int] = {}
        extracted: list[tuple[str, str, dict[str, Any]]] = []
        for event in logs:
            direction = classify_fill_side(event.get("side"))
            if direction is None:
                continue
            base_sig = compute_fill_id(market, event, occurrence=0)
            occ = seen_base.get(base_sig, 0)
            seen_base[base_sig] = occ + 1
            fill_id = base_sig if occ == 0 else compute_fill_id(market, event, occurrence=occ)
            extracted.append((fill_id, direction, event))
        return extracted

    def scan_ledgers(self) -> dict[str, int]:
        """Scan all 3 paper ledgers read-only with (mtime_ns, size) cache. First run seeds baseline without sending."""
        now = self.clock()
        seeded_count = 0
        queued_count = 0
        group_seeded = 0
        group_queued = 0
        token_g, group_cid = self._group_credentials()
        group_enabled, _ = validate_telegram_group_config(token_g, group_cid)

        with closing(self._connect()) as db, db:
            for market in self.ledger_files:
                meta_key = f"seeded:{market}"
                group_meta_key = f"seeded_group:{market}"
                already_seeded = db.execute("SELECT value FROM meta WHERE key=?", (meta_key,)).fetchone() is not None
                already_seeded_group = (
                    db.execute("SELECT value FROM meta WHERE key=?", (group_meta_key,)).fetchone() is not None
                )
                path = self.data_dir / self.ledger_files[market]
                fingerprint: tuple[int, int] | None = None
                try:
                    st = path.stat()
                    fingerprint = (int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    fingerprint = (-1, -1)
                if (
                    already_seeded
                    and (not group_enabled or already_seeded_group)
                    and self._ledger_fingerprints.get(market) == fingerprint
                ):
                    continue
                logs = self._read_trade_logs(market)
                if logs is None:
                    continue
                ledger_data = self._read_ledger(market) if group_enabled else None
                fills = self._extract_fills(market, logs)
                target_status = "pending" if already_seeded else "seeded"
                group_target_status = "pending" if already_seeded_group else "seeded"
                for fill_id, direction, event in fills:
                    msg = format_fill_message(market, event, direction)
                    cur = db.execute(
                        """INSERT OR IGNORE INTO deliveries
                           (fill_id, market, direction, ticker, event_ts, message, status, attempts, next_attempt_at, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                        (
                            fill_id,
                            market,
                            direction,
                            str(event.get("ticker") or ""),
                            str(event.get("timestamp") or ""),
                            msg,
                            target_status,
                            now,
                            now,
                        ),
                    )
                    if cur.rowcount:
                        if target_status == "seeded":
                            seeded_count += 1
                        else:
                            queued_count += 1
                    if group_enabled:
                        g_msg = format_group_fill_message(market, event, direction, ledger=ledger_data)
                        g_cur = db.execute(
                            """INSERT OR IGNORE INTO group_deliveries
                               (fill_id, market, direction, ticker, event_ts, message, status, attempts, next_attempt_at, created_at)
                               VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                            (
                                fill_id,
                                market,
                                direction,
                                str(event.get("ticker") or ""),
                                str(event.get("timestamp") or ""),
                                g_msg,
                                group_target_status,
                                now,
                                now,
                            ),
                        )
                        if g_cur.rowcount:
                            if group_target_status == "seeded":
                                group_seeded += 1
                            else:
                                group_queued += 1
                if not already_seeded:
                    db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (meta_key, str(now)))
                if group_enabled and not already_seeded_group:
                    db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (group_meta_key, str(now)))
                self._ledger_fingerprints[market] = fingerprint
        return {
            "seeded": seeded_count,
            "queued": queued_count,
            "group_seeded": group_seeded,
            "group_queued": group_queued,
        }

    def _dispatch_table(
        self,
        table: str,
        *,
        token: str,
        target_chat_id: str,
        cfg_ok: bool,
        cfg_reason: str,
        sender_fn: Callable[[str, str, str], tuple[str, int | None, int | None, str]],
        max_batch: int = 10,
    ) -> dict[str, int]:
        assert table in ("deliveries", "group_deliveries")
        counts = {"sent": 0, "retry": 0, "uncertain": 0, "failed": 0, "skipped_config": 0}
        now = self.clock()

        with closing(self._connect()) as db:
            due_rows = db.execute(
                f"""SELECT fill_id, message, attempts FROM {table}
                    WHERE status IN ('pending', 'retry') AND next_attempt_at <= ?
                    ORDER BY created_at ASC, rowid ASC LIMIT ?""",
                (now, max_batch),
            ).fetchall()

        if not due_rows:
            return counts

        if not cfg_ok:
            with closing(self._connect()) as db, db:
                for row in due_rows:
                    db.execute(
                        f"""UPDATE {table}
                            SET status='retry', next_attempt_at=?, last_error=?
                            WHERE fill_id=? AND status IN ('pending', 'retry')""",
                        (now + 60.0, sanitize_text(cfg_reason), row["fill_id"]),
                    )
                    counts["skipped_config"] += 1
            return counts

        for row in due_rows:
            fill_id = row["fill_id"]
            with closing(self._connect()) as db, db:
                cur = db.execute(
                    f"""UPDATE {table}
                        SET status='sending', attempts=attempts+1
                        WHERE fill_id=? AND status IN ('pending', 'retry')""",
                    (fill_id,),
                )
                if not cur.rowcount:
                    continue
                attempt_num = int(row["attempts"]) + 1

            try:
                outcome, msg_id, retry_after, detail = sender_fn(token, target_chat_id, row["message"])
            except Exception as exc:
                outcome, msg_id, retry_after, detail = "uncertain", None, None, f"sender_exception:{type(exc).__name__}"
            done_ts = self.clock()
            safe_detail = sanitize_text(detail)

            with closing(self._connect()) as db, db:
                if outcome == "sent":
                    db.execute(
                        f"""UPDATE {table}
                            SET status='sent', sent_at=?, telegram_message_id=?, last_error=NULL
                            WHERE fill_id=?""",
                        (done_ts, msg_id, fill_id),
                    )
                    counts["sent"] += 1
                elif outcome == "uncertain":
                    db.execute(
                        f"""UPDATE {table}
                            SET status='uncertain', last_error=?
                            WHERE fill_id=?""",
                        (safe_detail, fill_id),
                    )
                    counts["uncertain"] += 1
                elif outcome == "retry" and attempt_num < self.max_attempts:
                    delay = (
                        float(retry_after)
                        if retry_after is not None and retry_after > 0
                        else float(BACKOFF_SCHEDULE_SECONDS[min(attempt_num - 1, len(BACKOFF_SCHEDULE_SECONDS) - 1)])
                    )
                    db.execute(
                        f"""UPDATE {table}
                            SET status='retry', next_attempt_at=?, last_error=?
                            WHERE fill_id=?""",
                        (done_ts + delay, safe_detail, fill_id),
                    )
                    counts["retry"] += 1
                else:
                    db.execute(
                        f"""UPDATE {table}
                            SET status='failed', last_error=?
                            WHERE fill_id=?""",
                        (safe_detail, fill_id),
                    )
                    counts["failed"] += 1
        return counts

    def dispatch_due(self, *, max_batch: int = 10) -> dict[str, int]:
        """Deliver personal and group fill notifications independently (group errors never impact personal)."""
        token, chat_id = self._credentials()
        cfg_ok, cfg_reason = validate_telegram_config(token, chat_id)
        personal = self._dispatch_table(
            "deliveries",
            token=token,
            target_chat_id=chat_id,
            cfg_ok=cfg_ok,
            cfg_reason=cfg_reason,
            sender_fn=self.sender,
            max_batch=max_batch,
        )
        # Isolated group dispatch: never affects personal notification delivery
        g_counts = {"sent": 0, "retry": 0, "uncertain": 0, "failed": 0, "skipped_config": 0}
        try:
            g_tok, g_cid = self._group_credentials()
            g_ok, g_reason = validate_telegram_group_config(g_tok, g_cid)
            g_counts = self._dispatch_table(
                "group_deliveries",
                token=g_tok,
                target_chat_id=g_cid,
                cfg_ok=g_ok,
                cfg_reason=g_reason,
                sender_fn=self.group_sender,
                max_batch=max_batch,
            )
        except Exception as exc:
            LOGGER.warning("그룹 체결 알림 발송 격리 오류(%s): %s", type(exc).__name__, sanitize_text(exc))
            g_counts["failed"] += 1
        return {
            **personal,
            "group_sent": g_counts["sent"],
            "group_retry": g_counts["retry"],
            "group_uncertain": g_counts["uncertain"],
            "group_failed": g_counts["failed"],
            "group_skipped_config": g_counts["skipped_config"],
        }

    def step(self) -> dict[str, Any]:
        scanned = self.scan_ledgers()
        dispatched = self.dispatch_due()
        return {"scanned": scanned, "dispatched": dispatched}

    def status_summary(self) -> dict[str, Any]:
        token, chat_id = self._credentials()
        cfg_ok, cfg_reason = validate_telegram_config(token, chat_id)
        g_tok, g_cid = self._group_credentials()
        g_ok, g_reason = validate_telegram_group_config(g_tok, g_cid)
        with closing(self._connect()) as db:
            by_status = dict(db.execute("SELECT status, count(*) FROM deliveries GROUP BY status").fetchall())
            by_market = dict(db.execute("SELECT market, count(*) FROM deliveries GROUP BY market").fetchall())
            seeded = [r[0] for r in db.execute("SELECT key FROM meta WHERE key LIKE 'seeded:%' ORDER BY key").fetchall()]
            g_by_status = dict(db.execute("SELECT status, count(*) FROM group_deliveries GROUP BY status").fetchall())
            g_seeded = [r[0] for r in db.execute("SELECT key FROM meta WHERE key LIKE 'seeded_group:%' ORDER BY key").fetchall()]
        return {
            "config_ready": cfg_ok,
            "config_status": cfg_reason,
            "seeded_markets": seeded,
            "by_status": by_status,
            "by_market": by_market,
            "group_config_ready": g_ok,
            "group_config_status": g_reason,
            "group_seeded_markets": g_seeded,
            "group_by_status": g_by_status,
        }

    def send_test(self) -> tuple[bool, str]:
        token, chat_id = self._credentials()
        cfg_ok, cfg_reason = validate_telegram_config(token, chat_id)
        if not cfg_ok:
            return False, cfg_reason
        outcome, msg_id, _, detail = self.sender(token, chat_id, format_test_message())
        if outcome == "sent":
            return True, f"sent (message_id={msg_id})"
        return False, f"{outcome}: {sanitize_text(detail)}"

    def send_group_test(self) -> tuple[bool, str]:
        token, group_cid = self._group_credentials()
        cfg_ok, cfg_reason = validate_telegram_group_config(token, group_cid)
        if not cfg_ok:
            return False, cfg_reason
        outcome, msg_id, _, detail = self.group_sender(token, group_cid, format_group_test_message())
        if outcome == "sent":
            return True, f"sent (message_id={msg_id})"
        return False, f"{outcome}: {sanitize_text(detail)}"


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT_DIR / ".env", override=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="MinhoView independent Telegram paper fill notifier")
    parser.add_argument("--once", action="store_true", help="Run one scan+dispatch cycle and exit.")
    parser.add_argument("--send-test", action="store_true", help="Send one clearly labeled test message to personal chat and exit.")
    parser.add_argument("--send-group-test", action="store_true", help="Send one clearly labeled test message to approved group chat and exit.")
    parser.add_argument("--status", action="store_true", help="Print sanitized notifier status JSON and exit.")
    parser.add_argument("--account-status", action="store_true", help="Print read-only 3-market paper account status and exit.")
    parser.add_argument("--send-home-snapshot", action="store_true", help="Send the shared unified home image (09:00 auto-push) to approved personal/group chats.")
    parser.add_argument("--force", action="store_true", help="Bypass daily dedup guard when running --send-home-snapshot.")
    parser.add_argument("--preview-home-image", type=str, default="", help="Render shared unified home PNG to this local path without sending.")
    parser.add_argument("--interval", type=float, default=POLL_INTERVAL_SECONDS, help="Polling interval in seconds.")
    args = parser.parse_args(argv)

    notifier = TelegramFillNotifier()
    recovered = notifier.recover_interrupted()
    if recovered:
        LOGGER.warning("이전 비정상 종료로 전송 불확실 상태 전환: %d건", recovered)

    if args.status:
        print(json.dumps(notifier.status_summary(), ensure_ascii=False))
        return 0

    if args.account_status:
        print(notifier.build_account_status_message())
        return 0

    if args.preview_home_image:
        png_bytes, detail = notifier.build_unified_home_image(output_path=args.preview_home_image)
        print(json.dumps({"ok": png_bytes is not None, "bytes": len(png_bytes or b""), "detail": detail}, ensure_ascii=False))
        return 0 if png_bytes is not None else 1

    if args.send_home_snapshot:
        snap_res = notifier.send_scheduled_home_snapshot(force=bool(args.force))
        print(json.dumps(snap_res, ensure_ascii=False))
        any_ok = bool(snap_res["personal"]["sent"] or snap_res["group"]["sent"])
        already = (
            snap_res["personal"]["detail"] in {"already_sent_today", "not_configured"}
            and snap_res["group"]["detail"] in {"already_sent_today", "not_configured"}
        )
        return 0 if (any_ok or already) else 1

    if args.send_test:
        ok, msg = notifier.send_test()
        print(json.dumps({"ok": ok, "detail": msg}, ensure_ascii=False))
        return 0 if ok else 1

    if args.send_group_test:
        ok, msg = notifier.send_group_test()
        print(json.dumps({"ok": ok, "detail": msg}, ensure_ascii=False))
        return 0 if ok else 1

    if args.once:
        res = notifier.step()
        print(json.dumps(res, ensure_ascii=False))
        return 0

    stop_flag = {"stop": False}

    def _handle_stop(*_args: Any) -> None:
        stop_flag["stop"] = True

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_stop)

    st = notifier.status_summary()
    LOGGER.info(
        "MinhoView 텔레그램 체결 알림 서비스 시작: personal=%s (%s), group=%s (%s), poll=%.1fs",
        st["config_ready"],
        st["config_status"],
        st["group_config_ready"],
        st["group_config_status"],
        max(0.5, float(args.interval)),
    )
    poll_sec = max(0.5, float(args.interval))
    while not stop_flag["stop"]:
        try:
            res = notifier.step()
            sc, dp = res["scanned"], res["dispatched"]
            if (
                sc["seeded"] or sc["queued"] or dp["sent"] or dp["uncertain"] or dp["failed"]
                or sc["group_seeded"] or sc["group_queued"] or dp["group_sent"] or dp["group_uncertain"] or dp["group_failed"]
            ):
                LOGGER.info(
                    "체결 알림 주기 처리: personal(seeded=%d queued=%d sent=%d retry=%d uncertain=%d failed=%d) "
                    "group(seeded=%d queued=%d sent=%d retry=%d uncertain=%d failed=%d)",
                    sc["seeded"], sc["queued"], dp["sent"], dp["retry"], dp["uncertain"], dp["failed"],
                    sc["group_seeded"], sc["group_queued"], dp["group_sent"], dp["group_retry"], dp["group_uncertain"], dp["group_failed"],
                )
        except Exception as exc:
            LOGGER.warning("체결 알림 주기 오류(%s): %s", type(exc).__name__, sanitize_text(exc))
        try:
            cmd_res = notifier.poll_commands()
            if cmd_res["seeded"] or cmd_res["replied"] or cmd_res["rejected_trade"] or cmd_res["unauthorized"]:
                LOGGER.info(
                    "텔레그램 수신 처리: seeded=%d replied=%d rejected_trade=%d ignored=%d unauthorized=%d errors=%d",
                    cmd_res["seeded"],
                    cmd_res["replied"],
                    cmd_res["rejected_trade"],
                    cmd_res["ignored"],
                    cmd_res["unauthorized"],
                    cmd_res["errors"],
                )
        except Exception as exc:
            LOGGER.warning("텔레그램 수신 주기 오류(%s): %s", type(exc).__name__, sanitize_text(exc))
        time.sleep(poll_sec)
    LOGGER.info("MinhoView 텔레그램 체결 알림 서비스 정상 종료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
