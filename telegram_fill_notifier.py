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

BUY_SIDES = {"매수", "BUY"}
SELL_KEYWORDS = ("매도", "손절", "익절", "청산", "SELL")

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
"""


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


def sanitize_text(value: Any) -> str:
    """Strip any accidentally echoed Telegram bot tokens from error/log text."""
    text = _TOKEN_REDACT_RE.sub("bot[REDACTED]", str(value or "").strip())
    if len(text) > 220:
        return text[:217] + "..."
    return text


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
    if not raw_ts or not isinstance(raw_ts, str):
        return "미확인"
    try:
        dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
    except ValueError:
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


def send_telegram_bot_message(
    token: str,
    chat_id: str,
    text: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> tuple[str, int | None, int | None, str]:
    """Send one message via free Telegram Bot API.

    Returns ``(outcome, message_id, retry_after_sec, detail)`` where outcome is one of:
      - ``"sent"``: confirmed HTTP 200 and ``ok: true``
      - ``"retry"``: HTTP 429 / 5xx / pre-delivery connection failure
      - ``"uncertain"``: timeout or unreadable response after request transmission
      - ``"failed"``: invalid config or permanent HTTP 4xx
    """
    ok_cfg, cfg_reason = validate_telegram_config(token, chat_id)
    if not ok_cfg:
        return "failed", None, None, cfg_reason

    url = f"https://api.telegram.org/bot{token.strip()}/sendMessage"
    body = json.dumps(
        {
            "chat_id": int(chat_id.strip()),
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


class TelegramFillNotifier:
    """Persistent, idempotent watcher that sends Telegram alerts for new confirmed paper fills."""

    def __init__(
        self,
        *,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        db_path: str | Path = DEFAULT_DB_PATH,
        ledger_files: dict[str, str] | None = None,
        token: str | None = None,
        chat_id: str | None = None,
        sender: Callable[[str, str, str], tuple[str, int | None, int | None, str]] = send_telegram_bot_message,
        clock: Callable[[], float] = time.time,
        max_attempts: int = MAX_DELIVERY_ATTEMPTS,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.db_path = Path(db_path)
        self.ledger_files = dict(ledger_files or DEFAULT_LEDGER_FILES)
        self._token_override = token
        self._chat_id_override = chat_id
        self.sender = sender
        self.clock = clock
        self.max_attempts = max(1, int(max_attempts))
        self._init_db()

    def _credentials(self) -> tuple[str, str]:
        tok = self._token_override if self._token_override is not None else os.getenv("TELEGRAM_TOKEN", "")
        cid = self._chat_id_override if self._chat_id_override is not None else os.getenv("TELEGRAM_CHAT_ID", "")
        return tok.strip(), cid.strip()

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
            cur = db.execute(
                """UPDATE deliveries
                   SET status='uncertain', last_error='process_interrupted_during_send'
                   WHERE status='sending'"""
            )
            return int(cur.rowcount)

    def _read_trade_logs(self, market: str) -> list[dict[str, Any]] | None:
        path = self.data_dir / self.ledger_files[market]
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("%s 장부 읽기 보류(%s)", market, type(exc).__name__)
            return None
        logs = data.get("trade_logs") if isinstance(data, dict) else None
        if not isinstance(logs, list):
            return []
        return [item for item in logs if isinstance(item, dict)]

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
        """Scan all 3 paper ledgers read-only. First run seeds baseline without sending."""
        now = self.clock()
        seeded_count = 0
        queued_count = 0
        with closing(self._connect()) as db, db:
            for market in self.ledger_files:
                logs = self._read_trade_logs(market)
                if logs is None:
                    continue
                fills = self._extract_fills(market, logs)
                meta_key = f"seeded:{market}"
                already_seeded = db.execute("SELECT value FROM meta WHERE key=?", (meta_key,)).fetchone() is not None
                target_status = "pending" if already_seeded else "seeded"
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
                if not already_seeded:
                    db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (meta_key, str(now)))
        return {"seeded": seeded_count, "queued": queued_count}

    def dispatch_due(self, *, max_batch: int = 10) -> dict[str, int]:
        """Deliver due pending/retry fill notifications safely with backoff and uncertain tracking."""
        counts = {"sent": 0, "retry": 0, "uncertain": 0, "failed": 0, "skipped_config": 0}
        token, chat_id = self._credentials()
        cfg_ok, cfg_reason = validate_telegram_config(token, chat_id)
        now = self.clock()

        with closing(self._connect()) as db:
            due_rows = db.execute(
                """SELECT fill_id, message, attempts FROM deliveries
                   WHERE status IN ('pending', 'retry') AND next_attempt_at <= ?
                   ORDER BY created_at ASC, rowid ASC LIMIT ?""",
                (now, max_batch),
            ).fetchall()

        if not due_rows:
            return counts

        if not cfg_ok:
            # Keep pending fills safely queued until valid credentials are supplied; record sanitized reason
            with closing(self._connect()) as db, db:
                for row in due_rows:
                    db.execute(
                        """UPDATE deliveries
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
                    """UPDATE deliveries
                       SET status='sending', attempts=attempts+1
                       WHERE fill_id=? AND status IN ('pending', 'retry')""",
                    (fill_id,),
                )
                if not cur.rowcount:
                    continue
                attempt_num = int(row["attempts"]) + 1

            outcome, msg_id, retry_after, detail = self.sender(token, chat_id, row["message"])
            done_ts = self.clock()
            safe_detail = sanitize_text(detail)

            with closing(self._connect()) as db, db:
                if outcome == "sent":
                    db.execute(
                        """UPDATE deliveries
                           SET status='sent', sent_at=?, telegram_message_id=?, last_error=NULL
                           WHERE fill_id=?""",
                        (done_ts, msg_id, fill_id),
                    )
                    counts["sent"] += 1
                elif outcome == "uncertain":
                    db.execute(
                        """UPDATE deliveries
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
                        """UPDATE deliveries
                           SET status='retry', next_attempt_at=?, last_error=?
                           WHERE fill_id=?""",
                        (done_ts + delay, safe_detail, fill_id),
                    )
                    counts["retry"] += 1
                else:
                    db.execute(
                        """UPDATE deliveries
                           SET status='failed', last_error=?
                           WHERE fill_id=?""",
                        (safe_detail, fill_id),
                    )
                    counts["failed"] += 1
        return counts

    def step(self) -> dict[str, Any]:
        scanned = self.scan_ledgers()
        dispatched = self.dispatch_due()
        return {"scanned": scanned, "dispatched": dispatched}

    def status_summary(self) -> dict[str, Any]:
        token, chat_id = self._credentials()
        cfg_ok, cfg_reason = validate_telegram_config(token, chat_id)
        with closing(self._connect()) as db:
            by_status = dict(db.execute("SELECT status, count(*) FROM deliveries GROUP BY status").fetchall())
            by_market = dict(db.execute("SELECT market, count(*) FROM deliveries GROUP BY market").fetchall())
            seeded = [r[0] for r in db.execute("SELECT key FROM meta WHERE key LIKE 'seeded:%' ORDER BY key").fetchall()]
        return {
            "config_ready": cfg_ok,
            "config_status": cfg_reason,
            "seeded_markets": seeded,
            "by_status": by_status,
            "by_market": by_market,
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


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT_DIR / ".env", override=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="MinhoView independent Telegram paper fill notifier")
    parser.add_argument("--once", action="store_true", help="Run one scan+dispatch cycle and exit.")
    parser.add_argument("--send-test", action="store_true", help="Send one clearly labeled test message and exit.")
    parser.add_argument("--status", action="store_true", help="Print sanitized notifier status JSON and exit.")
    parser.add_argument("--interval", type=float, default=POLL_INTERVAL_SECONDS, help="Polling interval in seconds.")
    args = parser.parse_args(argv)

    notifier = TelegramFillNotifier()
    recovered = notifier.recover_interrupted()
    if recovered:
        LOGGER.warning("이전 비정상 종료로 전송 불확실 상태 전환: %d건", recovered)

    if args.status:
        print(json.dumps(notifier.status_summary(), ensure_ascii=False))
        return 0

    if args.send_test:
        ok, msg = notifier.send_test()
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
        "MinhoView 텔레그램 체결 알림 서비스 시작: config_ready=%s (%s), poll=%.1fs",
        st["config_ready"],
        st["config_status"],
        max(0.5, float(args.interval)),
    )
    poll_sec = max(0.5, float(args.interval))
    while not stop_flag["stop"]:
        try:
            res = notifier.step()
            sc, dp = res["scanned"], res["dispatched"]
            if sc["seeded"] or sc["queued"] or dp["sent"] or dp["uncertain"] or dp["failed"]:
                LOGGER.info(
                    "체결 알림 주기 처리: seeded=%d queued=%d sent=%d retry=%d uncertain=%d failed=%d",
                    sc["seeded"],
                    sc["queued"],
                    dp["sent"],
                    dp["retry"],
                    dp["uncertain"],
                    dp["failed"],
                )
        except Exception as exc:
            LOGGER.warning("체결 알림 주기 오류(%s): %s", type(exc).__name__, sanitize_text(exc))
        time.sleep(poll_sec)
    LOGGER.info("MinhoView 텔레그램 체결 알림 서비스 정상 종료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
