"""Unit tests for the independent Telegram paper fill notifier (synthetic fixtures only)."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import pytest

import paper_trader
import telegram_fill_notifier as tfn
import upbit_paper_trader
import us_paper_trader


VALID_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"
VALID_CHAT_ID = "987654321"


@pytest.fixture(autouse=True)
def _isolate_telegram_env(monkeypatch):
    """Prevent real .env Telegram credentials loaded by earlier tests from leaking into unit tests."""
    for key in ("TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_GROUP_CHAT_ID", "TELEGRAM_NOTIFIER_DB_PATH"):
        monkeypatch.delenv(key, raising=False)


def _write_ledger(data_dir: Path, market: str, payload: dict) -> Path:
    path = data_dir / tfn.DEFAULT_LEDGER_FILES[market]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_format_us_krx_upbit_buy_and_sell_messages_and_missing_values():
    us_buy = tfn.format_fill_message(
        "US",
        {
            "timestamp": "2027-01-25T23:35:00+09:00",
            "side": "매수",
            "ticker": "TSLA",
            "name": "테슬라",
            "fill_price": 420.0,
            "quantity": 5.0,
            "amount": 2100.0,
            "fee_tax": 1.47,
        },
        "BUY",
    )
    assert us_buy == (
        "[미국주식 | 모의 매수]\n"
        "27.01.25 23:35 KST\n"
        "TSLA | $420.00 × 5주\n"
        "매수금액 $2,100.00"
    )

    us_sell = tfn.format_fill_message(
        "US",
        {
            "timestamp": "2027-01-30T23:40:00+09:00",
            "side": "목표익절",
            "ticker": "TSLA",
            "name": "테슬라",
            "fill_price": 450.0,
            "quantity": 5.0,
            "amount": 2250.0,
            "fee_tax": 1.58,
            "realized_pnl": 150.0,
            "return_pct": 7.1429,
        },
        "SELL",
    )
    assert us_sell == (
        "[미국주식 | 모의 매도]\n"
        "27.01.30 23:40 KST\n"
        "TSLA | $450.00 × 5주\n"
        "매도금액 $2,250.00\n"
        "실현손익 $150.00\n"
        "수익률 +7.14%"
    )

    kr_sell = tfn.format_fill_message(
        "KRX",
        {
            "timestamp": "2027-01-26T14:20:00+09:00",
            "side": "손절",
            "ticker": "005930",
            "name": "삼성전자",
            "fill_price": 68500.0,
            "quantity": 10.0,
            "amount": 685000.0,
            "fee_tax": 1336.0,
            "realized_pnl": -16441.0,
            "return_pct": -2.3484,
        },
        "SELL",
    )
    assert "[한국주식 | 모의 매도]" in kr_sell
    assert "005930 삼성전자 | 68,500원 × 10주" in kr_sell
    assert "매도금액 685,000원" in kr_sell
    assert "실현손익 -16,441원" in kr_sell
    assert "수익률 -2.35%" in kr_sell

    coin_buy = tfn.format_fill_message(
        "UPBIT",
        {
            "timestamp": "2027-01-27T09:05:12+09:00",
            "side": "매수",
            "ticker": "KRW-BTC",
            "name": "비트코인",
            "fill_price": 100_000_000.0,
            "quantity": 0.0123456,
            "amount": 1_234_560.0,
        },
        "BUY",
    )
    assert "[코인 | 모의 매수]" in coin_buy
    assert "KRW-BTC | 100,000,000원 × 0.0123456개" in coin_buy
    assert "매수금액 1,234,560원" in coin_buy

    coin_small_price = tfn.format_fill_message(
        "UPBIT",
        {
            "timestamp": "2027-01-27T09:05:12+09:00",
            "side": "매수",
            "ticker": "KRW-CKB",
            "fill_price": 1.68,
            "quantity": 1000.5,
            "amount": 1680.84,
        },
        "BUY",
    )
    assert "KRW-CKB | 1.68원 × 1,000.5개" in coin_small_price

    # Missing / non-finite fields render explicitly as 미확인
    missing_sell = tfn.format_fill_message(
        "US",
        {"timestamp": "invalid", "side": "손절", "ticker": "NVDA", "fill_price": float("nan")},
        "SELL",
    )
    assert "미확인" in missing_sell
    assert "실현손익 미확인" in missing_sell
    assert "수익률 미확인" in missing_sell


def test_real_ledger_fee_deducted_sell_pnl_matches_all_three_markets():
    # KRX: verify actual fee + tax deducted realized_pnl & return_pct flow into notification text
    kr_acct = paper_trader.new_account()
    kr_acct["holdings"]["005930"] = {
        "name": "삼성전자",
        "buy_date": "20270102",
        "buy_price": 70_000.0,
        "shares": 10,
        "buy_fee": 105.0,
        "stop_price": 65_000.0,
        "target_price": 80_000.0,
    }
    paper_trader._close_position(kr_acct, "005930", kr_acct["holdings"]["005930"], "20270105", 75_000.0, "목표익절")
    kr_ev = kr_acct["trade_logs"][-1]
    expected_kr_pnl = 750_000.0 * (1.0 - paper_trader.SELL_FEE_RATE - paper_trader.SELL_TAX_RATE) - (700_000.0 + 105.0)
    assert kr_ev["realized_pnl"] == pytest.approx(round(expected_kr_pnl, 2))
    kr_msg = tfn.format_fill_message("KRX", kr_ev, "SELL")
    assert f"실현손익 {round(expected_kr_pnl):,}원" in kr_msg

    # US: fee-deducted realized PnL
    us_acct = us_paper_trader.new_account()
    us_acct["holdings"]["TSLA"] = {
        "name": "테슬라",
        "buy_date": "20270102",
        "buy_price": 400.0,
        "shares": 5.0,
        "buy_fee": 1.4,
        "stop_price": 370.0,
        "target_price": 460.0,
    }
    us_paper_trader._close_position(us_acct, "TSLA", us_acct["holdings"]["TSLA"], "20270108", 440.0, "목표익절")
    us_ev = us_acct["trade_logs"][-1]
    expected_us_pnl = 2200.0 * (1.0 - us_paper_trader.SELL_FEE_RATE) - (2000.0 + 1.4)
    assert us_ev["realized_pnl"] == pytest.approx(round(expected_us_pnl, 2))
    us_msg = tfn.format_fill_message("US", us_ev, "SELL")
    assert f"실현손익 ${expected_us_pnl:,.2f}" in us_msg

    # UPBIT: fee-deducted realized PnL with decimal quantity
    up_acct = upbit_paper_trader.new_account()
    up_acct["holdings"]["KRW-BTC"] = {
        "name": "비트코인",
        "buy_date": "20270102",
        "buy_price": 100_000_000.0,
        "shares": 0.01,
        "buy_fee": 500.0,
        "stop_price": 95_000_000.0,
        "target_price": 110_000_000.0,
    }
    upbit_paper_trader._close_position(up_acct, "KRW-BTC", up_acct["holdings"]["KRW-BTC"], "20270104", 105_000_000.0, "목표익절")
    up_ev = up_acct["trade_logs"][-1]
    expected_up_pnl = 1_050_000.0 * (1.0 - upbit_paper_trader.SELL_FEE_RATE) - (1_000_000.0 + 500.0)
    assert up_ev["realized_pnl"] == pytest.approx(round(expected_up_pnl, 2))
    up_msg = tfn.format_fill_message("UPBIT", up_ev, "SELL")
    assert f"실현손익 {round(expected_up_pnl):,}원" in up_msg
    assert "0.01개" in up_msg


def test_first_boot_seeds_without_sending_then_sends_only_new_fills_and_dedups_across_restarts(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = tmp_path / "notifier.sqlite3"
    sent_messages: list[str] = []

    def fake_send(token: str, chat_id: str, text: str):
        sent_messages.append(text)
        return "sent", 100 + len(sent_messages), None, "ok"

    # Existing historical fills + AI decisions (candidates/holds must NEVER be notified)
    _write_ledger(
        data_dir,
        "KRX",
        {
            "trade_logs": [
                {
                    "timestamp": "2026-12-30T09:58:09+09:00",
                    "side": "매수",
                    "ticker": "009420",
                    "name": "한올바이오파마",
                    "fill_price": 61743.0,
                    "quantity": 5.0,
                    "amount": 308715.0,
                    "fee_tax": 46.0,
                }
            ],
            "ai_decisions": [
                {"timestamp": "2026-12-30T09:55:00+09:00", "ticker": "005930", "action": "BUY", "approved": False}
            ],
        },
    )
    _write_ledger(data_dir, "US", {"trade_logs": [], "ai_decisions": [{"ticker": "NVDA", "approved": True}]})
    _write_ledger(data_dir, "UPBIT", {"trade_logs": []})

    now = [1_798_800_000.0]
    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        sender=fake_send,
        clock=lambda: now[0],
    )

    # First boot: seed existing fills without sending any Telegram push!
    r0 = notifier.step()
    assert r0["scanned"]["seeded"] == 1
    assert r0["scanned"]["queued"] == 0
    assert sent_messages == []

    # Add ONLY AI decision (not a fill) -> still zero notifications
    _write_ledger(
        data_dir,
        "UPBIT",
        {
            "trade_logs": [],
            "ai_decisions": [{"timestamp": "2027-01-01T14:00:00+09:00", "ticker": "KRW-BTC", "approved": True}],
        },
    )
    assert notifier.step()["scanned"]["queued"] == 0
    assert sent_messages == []

    # Append 3 new confirmed fills across KRX, US, UPBIT
    _write_ledger(
        data_dir,
        "KRX",
        {
            "trade_logs": [
                {
                    "timestamp": "2026-12-30T09:58:09+09:00",
                    "side": "매수",
                    "ticker": "009420",
                    "name": "한올바이오파마",
                    "fill_price": 61743.0,
                    "quantity": 5.0,
                    "amount": 308715.0,
                    "fee_tax": 46.0,
                },
                {
                    "timestamp": "2027-01-02T10:15:00+09:00",
                    "side": "분할익절",
                    "ticker": "009420",
                    "name": "한올바이오파마",
                    "fill_price": 68000.0,
                    "quantity": 2.0,
                    "amount": 136000.0,
                    "fee_tax": 285.0,
                    "realized_pnl": 12210.0,
                    "return_pct": 9.89,
                },
            ]
        },
    )
    _write_ledger(
        data_dir,
        "US",
        {
            "trade_logs": [
                {
                    "timestamp": "2027-01-02T23:35:00+09:00",
                    "side": "매수",
                    "ticker": "TSLA",
                    "name": "테슬라",
                    "fill_price": 420.0,
                    "quantity": 5.0,
                    "amount": 2100.0,
                    "fee_tax": 1.47,
                }
            ]
        },
    )
    _write_ledger(
        data_dir,
        "UPBIT",
        {
            "trade_logs": [
                {
                    "timestamp": "2027-01-02T09:06:00+09:00",
                    "side": "매수",
                    "ticker": "KRW-ETH",
                    "name": "이더리움",
                    "fill_price": 4_500_000.0,
                    "quantity": 0.22222222,
                    "amount": 1_000_000.0,
                    "fee_tax": 500.0,
                }
            ]
        },
    )

    r1 = notifier.step()
    assert r1["scanned"]["queued"] == 3
    assert r1["dispatched"]["sent"] == 3
    assert len(sent_messages) == 3
    assert any("[한국주식 | 모의 매도]" in m for m in sent_messages)
    assert any("[미국주식 | 모의 매수]" in m for m in sent_messages)
    assert any("[코인 | 모의 매수]" in m for m in sent_messages)

    # Restart notifier with same DB -> ZERO duplicates sent!
    notifier_restarted = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        sender=fake_send,
        clock=lambda: now[0] + 10.0,
    )
    r2 = notifier_restarted.step()
    assert r2["scanned"]["seeded"] == 0
    assert r2["scanned"]["queued"] == 0
    assert r2["dispatched"]["sent"] == 0
    assert len(sent_messages) == 3


def test_retry_429_backoff_uncertain_crash_recovery_and_credential_guards(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = tmp_path / "notifier.sqlite3"
    for m in tfn.DEFAULT_LEDGER_FILES:
        _write_ledger(data_dir, m, {"trade_logs": []})

    now = [1_798_900_000.0]
    responses = [
        ("retry", None, 12, "HTTP 429: Too Many Requests"),
        ("sent", 777, None, "ok"),
    ]
    calls = []

    def flaky_send(token: str, chat_id: str, text: str):
        calls.append(text)
        return responses.pop(0)

    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        sender=flaky_send,
        clock=lambda: now[0],
        max_attempts=3,
    )
    notifier.step()  # seed empty baseline

    # New fill hits HTTP 429 with retry_after=12s
    _write_ledger(
        data_dir,
        "US",
        {
            "trade_logs": [
                {
                    "timestamp": "2027-01-03T23:35:00+09:00",
                    "side": "매수",
                    "ticker": "AAPL",
                    "fill_price": 230.0,
                    "quantity": 2.0,
                    "amount": 460.0,
                }
            ]
        },
    )
    r_429 = notifier.step()
    assert r_429["dispatched"]["retry"] == 1
    assert len(calls) == 1

    # Before 12s passes -> must wait, no call
    now[0] += 5.0
    assert notifier.step()["dispatched"]["sent"] == 0
    assert len(calls) == 1

    # After 12s passes -> retries and succeeds
    now[0] += 10.0
    assert notifier.step()["dispatched"]["sent"] == 1
    assert len(calls) == 2

    # Uncertain timeout must NEVER auto-retry (prevents duplicate spam)
    uncertain_calls = []

    def timeout_send(token: str, chat_id: str, text: str):
        uncertain_calls.append(text)
        return "uncertain", None, None, "timeout_after_request"

    notifier.sender = timeout_send
    _write_ledger(
        data_dir,
        "UPBIT",
        {
            "trade_logs": [
                {
                    "timestamp": "2027-01-03T09:10:00+09:00",
                    "side": "매수",
                    "ticker": "KRW-SOL",
                    "fill_price": 250_000.0,
                    "quantity": 0.4,
                    "amount": 100_000.0,
                }
            ]
        },
    )
    r_unc = notifier.step()
    assert r_unc["dispatched"]["uncertain"] == 1
    now[0] += 600.0
    notifier.step()
    assert len(uncertain_calls) == 1  # never re-sent

    # Simulate crash mid-send ('sending' left in DB) -> recover_interrupted marks 'uncertain'
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """INSERT INTO deliveries
               (fill_id, market, direction, ticker, event_ts, message, status, attempts, next_attempt_at, created_at)
               VALUES ('crash-1', 'KRX', 'BUY', '005930', '2027-01-03T10:00:00+09:00', 'msg', 'sending', 1, 0, 1)"""
        )
    assert notifier.recover_interrupted() == 1
    assert notifier.status_summary()["by_status"].get("uncertain", 0) == 2

    # Credential validation: reject missing token, missing chat_id, and negative group/channel chat_id
    assert tfn.validate_telegram_config("", VALID_CHAT_ID)[0] is False
    assert tfn.validate_telegram_config(VALID_TOKEN, "")[0] is False
    assert tfn.validate_telegram_config(VALID_TOKEN, "-1001234567890")[0] is False
    assert tfn.validate_telegram_config(VALID_TOKEN, VALID_CHAT_ID)[0] is True

    # Missing keys do not crash notifier and preserve queued fills
    no_key_notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=tmp_path / "nokey.sqlite3",
        token="",
        chat_id="",
        clock=lambda: now[0],
    )
    no_key_notifier.step()  # seed
    _write_ledger(
        data_dir,
        "KRX",
        {
            "trade_logs": [
                {
                    "timestamp": "2027-01-03T11:00:00+09:00",
                    "side": "매수",
                    "ticker": "000660",
                    "name": "SK하이닉스",
                    "fill_price": 200_000.0,
                    "quantity": 1.0,
                    "amount": 200_000.0,
                }
            ]
        },
    )
    res_nk = no_key_notifier.step()
    assert res_nk["dispatched"]["skipped_config"] == 1
    assert no_key_notifier.send_test()[0] is False

    # Token redaction & explicit test message label
    redacted = tfn.sanitize_text(f"error calling https://api.telegram.org/bot{VALID_TOKEN}/sendMessage")
    assert VALID_TOKEN not in redacted
    assert "bot[REDACTED]" in redacted
    assert "테스트" in tfn.format_test_message()


def test_format_account_status_all_three_markets_and_missing_fields():
    ledgers = {
        "KRX": {
            "initial_capital": 10_000_000.0,
            "cash": 9_216_834.79,
            "holdings": {
                "010120": {
                    "ticker": "010120",
                    "name": "LS ELECTRIC",
                    "shares": 2,
                    "buy_price": 156_509.48,
                    "current_price": 156_700.0,
                },
                "009420": {
                    "ticker": "009420",
                    "name": "한올바이오파마",
                    "shares": 5,
                    "buy_price": 61_743.19,
                    "current_price": 62_400.0,
                },
            },
            "session": {"checked": "2026-12-31T11:57:03+09:00"},
        },
        "US": {
            "initial_capital": 10_000.0,
            "cash": 6_000.0446,
            "holdings": {
                "MA": {
                    "ticker": "MA",
                    "name": "마스터카드",
                    "shares": 2.9182,
                    "buy_price": 684.86,
                    "current_price": 664.335,
                },
                "AMZN": {
                    "ticker": "AMZN",
                    "name": "아마존",
                    "shares": 7.3249,
                    "buy_price": 272.85,
                    "current_price": 269.97,
                },
            },
            "session": {
                "checked": "2026-12-31T15:59:05-05:00",
                "quotes_at": 1798750758.93,
            },
        },
        "UPBIT": {
            "initial_capital": 10_000_000.0,
            "cash": 9_000_000.0,
            "holdings": {
                "KRW-BTC": {
                    "ticker": "KRW-BTC",
                    "name": "비트코인",
                    "shares": 0.0123456,
                    "buy_price": 100_000_000.0,
                    "current_price": 105_000_000.0,
                }
            },
            "session": {"checked": "2027-01-01T14:33:04+09:00"},
        },
    }

    now = datetime.fromisoformat("2027-01-01T14:35:00+09:00")
    msg = tfn.format_account_status_message(ledgers, now=now)

    assert "📊 민호뷰 모의투자 계좌현황" in msg
    assert "🕒 27.01.01 14:35 KST · 모의투자(읽기 전용)" in msg

    # KRX: cash 9,216,834.79 + 313,400 + 312,000 = 9,842,234.79 (-1.58%)
    assert "🇰🇷 한국주식 (모의)" in msg
    assert "⏱ 시세갱신: 26.12.31 11:57 KST" in msg
    assert "🔵▼ 누적수익률: -1.58%" in msg
    assert "💰 평가자산: 9,842,235원 · 현금: 9,216,835원" in msg
    assert "├ 010120 LS ELECTRIC · 2주" in msg
    assert "평단 156,509원 → 현재가 156,700원 (🔴▲ +0.12%)" in msg
    assert "└ 009420 한올바이오파마 · 5주" in msg
    assert "평단 61,743원 → 현재가 62,400원 (🔴▲ +1.06%)" in msg

    # US: cash 6000.0446 + 1938.662397 + 1977.503253 = 9916.21025 (-0.84%)
    assert "🇺🇸 미국주식 (모의)" in msg
    assert "⏱ 시세갱신: 27.01.01 05:59 KST" in msg
    assert "🔵▼ 누적수익률: -0.84%" in msg
    assert "💰 평가자산: $9,916.21 · 현금: $6,000.04" in msg
    assert "├ AMZN 아마존 · 7.3249주" in msg
    assert "평단 $272.85 → 현재가 $269.97 (🔵▼ -1.06%)" in msg
    assert "└ MA 마스터카드 · 2.9182주" in msg
    assert "평단 $684.86 → 현재가 $664.34 (🔵▼ -3.00%)" in msg

    # UPBIT: cash 9,000,000 + 0.0123456 * 105,000,000 = 10,296,288 (+2.96%)
    assert "🪙 코인 (모의)" in msg
    assert "⏱ 시세갱신: 27.01.01 14:33 KST" in msg
    assert "🔴▲ 누적수익률: +2.96%" in msg
    assert "💰 평가자산: 10,296,288원 · 현금: 9,000,000원" in msg
    assert "└ KRW-BTC 비트코인 · 0.0123456개" in msg
    assert "평단 100,000,000원 → 현재가 105,000,000원 (🔴▲ +5.00%)" in msg

    # Missing current_price and missing ledger render explicitly as 미확인
    partial_msg = tfn.format_account_status_message(
        {
            "KRX": {
                "initial_capital": 10_000_000.0,
                "cash": 5_000_000.0,
                "holdings": {"005930": {"name": "삼성전자", "shares": 10, "buy_price": 70_000.0}},
            },
            "US": None,
            "UPBIT": {"initial_capital": 10_000_000.0, "cash": 10_000_000.0, "holdings": {}},
        },
        now=now,
    )
    assert "평가자산: 미확인" in partial_msg
    assert "현재가 미확인 (미확인)" in partial_msg
    assert "장부 상태: 미확인" in partial_msg
    assert "보유종목: 없음" in partial_msg

    # Splitting long messages preserves all lines within max_chars
    long_text = "\n".join(f"line-{i:03d}-" + ("x" * 40) for i in range(120))
    chunks = tfn.split_telegram_message(long_text, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    assert "\n".join(chunks) == long_text


def test_poll_commands_authorization_first_boot_seed_read_only_and_trade_rejection(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = tmp_path / "notifier.sqlite3"

    kr_path = _write_ledger(
        data_dir,
        "KRX",
        {
            "initial_capital": 10_000_000.0,
            "cash": 10_000_000.0,
            "holdings": {},
            "trade_logs": [],
            "session": {"checked": "2027-01-01T14:00:00+09:00"},
        },
    )
    us_path = _write_ledger(
        data_dir,
        "US",
        {
            "initial_capital": 10_000.0,
            "cash": 10_000.0,
            "holdings": {},
            "trade_logs": [],
            "session": {"checked": "2027-01-01T05:59:00+09:00"},
        },
    )
    up_path = _write_ledger(
        data_dir,
        "UPBIT",
        {
            "initial_capital": 10_000_000.0,
            "cash": 10_000_000.0,
            "holdings": {},
            "trade_logs": [],
            "session": {"checked": "2027-01-01T14:30:00+09:00"},
        },
    )
    snapshots_before = {p: p.read_bytes() for p in (kr_path, us_path, up_path)}

    sent: list[tuple[str, str]] = []
    seen_offsets: list[int | None] = []
    batches: list[list[dict]] = [
        # Batch 1 (first boot): historical '계좌현황' must be seeded, NOT answered
        [
            {
                "update_id": 10,
                "message": {
                    "chat": {"id": int(VALID_CHAT_ID), "type": "private"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": False},
                    "text": "계좌현황",
                },
            }
        ],
        # Batch 2: unauthorized users/groups/bots must be ignored with 0 replies
        [
            {
                "update_id": 11,
                "message": {
                    "chat": {"id": 111222333, "type": "private"},
                    "from": {"id": 111222333, "is_bot": False},
                    "text": "계좌현황",
                },
            },
            {
                "update_id": 12,
                "message": {
                    "chat": {"id": -100999888, "type": "supergroup"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": False},
                    "text": "계좌현황",
                },
            },
            {
                "update_id": 13,
                "message": {
                    "chat": {"id": int(VALID_CHAT_ID), "type": "private"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": True},
                    "text": "계좌현황",
                },
            },
        ],
        # Batch 3: authorized '계좌현황' + casual message
        [
            {
                "update_id": 14,
                "message": {
                    "chat": {"id": int(VALID_CHAT_ID), "type": "private"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": False},
                    "text": "안녕",
                },
            },
            {
                "update_id": 15,
                "message": {
                    "chat": {"id": int(VALID_CHAT_ID), "type": "private"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": False},
                    "text": " 계좌 현황 ",
                },
            },
        ],
        # Batch 4: authorized trading commands -> explicit refusal, zero ledger write
        [
            {
                "update_id": 16,
                "message": {
                    "chat": {"id": int(VALID_CHAT_ID), "type": "private"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": False},
                    "text": "매수 삼성전자 10주",
                },
            },
            {
                "update_id": 17,
                "message": {
                    "chat": {"id": int(VALID_CHAT_ID), "type": "private"},
                    "from": {"id": int(VALID_CHAT_ID), "is_bot": False},
                    "text": "/sell TSLA",
                },
            },
        ],
        # Batch 5 (after restart): empty
        [],
    ]

    def fake_send(token: str, chat_id: str, text: str):
        sent.append((chat_id, text))
        return "sent", 500 + len(sent), None, "ok"

    def fake_fetch(token: str, offset: int | None):
        seen_offsets.append(offset)
        return batches.pop(0) if batches else []

    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        sender=fake_send,
        update_fetcher=fake_fetch,
        clock=lambda: 1_798_781_700.0,
    )

    # First boot seeds offset=11 without replying
    r0 = notifier.poll_commands()
    assert r0["seeded"] == 1
    assert r0["replied"] == 0
    assert sent == []
    assert seen_offsets == [None]

    # Unauthorized chats get zero replies
    r1 = notifier.poll_commands()
    assert r1["unauthorized"] == 3
    assert r1["replied"] == 0
    assert sent == []
    assert seen_offsets[-1] == 11

    # Authorized '계좌 현황' gets 3-market paper status reply; '안녕' ignored
    r2 = notifier.poll_commands()
    assert r2["replied"] == 1
    assert r2["ignored"] == 1
    assert len(sent) == 1
    assert sent[0][0] == VALID_CHAT_ID
    assert "📊 민호뷰 모의투자 계좌현황" in sent[0][1]
    assert "🇰🇷 한국주식 (모의)" in sent[0][1]
    assert "🇺🇸 미국주식 (모의)" in sent[0][1]
    assert "🪙 코인 (모의)" in sent[0][1]

    # Trading commands are rejected (deduped to 1 notice per batch)
    r3 = notifier.poll_commands()
    assert r3["rejected_trade"] == 1
    assert len(sent) == 2
    assert "매매·주문 명령은 지원하지 않습니다" in sent[1][1]

    # Restart preserves persisted offset=18 and does not re-reply
    restarted = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        sender=fake_send,
        update_fetcher=fake_fetch,
        clock=lambda: 1_798_781_710.0,
    )
    r4 = restarted.poll_commands()
    assert seen_offsets[-1] == 18
    assert r4["seeded"] == 0
    assert r4["replied"] == 0
    assert len(sent) == 2

    # Strictly read-only: ledger files untouched byte-for-byte
    for p, before in snapshots_before.items():
        assert p.read_bytes() == before

    # Existing fill alerts continue operating unaffected alongside command polling
    restarted.step()  # seed fills
    _write_ledger(
        data_dir,
        "UPBIT",
        {
            "initial_capital": 10_000_000.0,
            "cash": 9_000_000.0,
            "holdings": {},
            "trade_logs": [
                {
                    "timestamp": "2027-01-02T09:05:00+09:00",
                    "side": "매수",
                    "ticker": "KRW-BTC",
                    "fill_price": 100_000_000.0,
                    "quantity": 0.01,
                    "amount": 1_000_000.0,
                }
            ],
        },
    )
    r_fill = restarted.step()
    assert r_fill["dispatched"]["sent"] == 1
    assert "[코인 | 모의 매수]" in sent[-1][1]


def test_group_fill_message_format_all_3_markets_and_missing_values():
    us_ledger = {
        "initial_capital": 10_000.0,
        "cash": 7_900.0,
        "holdings": {"TSLA": {"shares": 5.0, "buy_price": 420.0, "current_price": 470.6}},
    }
    us_buy = tfn.format_group_fill_message(
        "US",
        {
            "timestamp": "2027-01-25T23:45:00+09:00",
            "side": "매수",
            "ticker": "TSLA",
            "name": "테슬라",
            "fill_price": 420.0,
            "quantity": 5.0,
            "amount": 2100.0,
        },
        "BUY",
        ledger=us_ledger,
    )
    assert us_buy == (
        "[민호뷰 | 미국주식 | 모의매수]\n"
        "2027.01.25 23:45 KST\n"
        "TSLA | $420.00 × 5주\n"
        "매수금액: $2,100.00\n"
        "현금잔고: $7,900.00\n"
        "계좌 누적수익률: +2.53%"
    )

    us_sell_ledger = {"initial_capital": 10_000.0, "cash": 10_150.0, "holdings": {}}
    us_sell = tfn.format_group_fill_message(
        "US",
        {
            "timestamp": "2027-01-30T23:40:00+09:00",
            "side": "목표익절",
            "ticker": "TSLA",
            "fill_price": 450.0,
            "quantity": 5.0,
            "amount": 2250.0,
            "realized_pnl": 150.0,
            "return_pct": 7.1429,
        },
        "SELL",
        ledger=us_sell_ledger,
    )
    assert "[민호뷰 | 미국주식 | 모의매도]" in us_sell
    assert "매도금액: $2,250.00" in us_sell
    assert "실현손익: $150.00" in us_sell
    assert "수익률: +7.14%" in us_sell
    assert "현금잔고: $10,150.00" in us_sell
    assert "계좌 누적수익률: +1.50%" in us_sell

    kr_buy = tfn.format_group_fill_message(
        "KRX",
        {
            "timestamp": "2027-01-26T14:20:00+09:00",
            "side": "매수",
            "ticker": "005930",
            "name": "삼성전자",
            "fill_price": 70_000.0,
            "quantity": 10.0,
            "amount": 700_000.0,
        },
        "BUY",
        ledger={"initial_capital": 10_000_000.0, "cash": 9_300_000.0, "holdings": {"005930": {"shares": 10, "buy_price": 70_000.0, "current_price": 70_000.0}}},
    )
    assert "[민호뷰 | 한국주식 | 모의매수]" in kr_buy
    assert "005930 삼성전자 | 70,000원 × 10주" in kr_buy
    assert "현금잔고: 9,300,000원" in kr_buy

    coin_buy = tfn.format_group_fill_message(
        "UPBIT",
        {
            "timestamp": "2027-01-27T09:05:00+09:00",
            "side": "매수",
            "ticker": "KRW-BTC",
            "fill_price": 100_000_000.0,
            "quantity": 0.0123456,
            "amount": 1_234_560.0,
        },
        "BUY",
        ledger={"initial_capital": 10_000_000.0, "cash": 8_765_440.0, "holdings": {"KRW-BTC": {"shares": 0.0123456, "buy_price": 100_000_000.0, "current_price": 100_000_000.0}}},
    )
    assert "[민호뷰 | 코인 | 모의매수]" in coin_buy
    assert "KRW-BTC | 100,000,000원 × 0.0123456개" in coin_buy

    # Missing ledger or NaN fields render strictly as 미확인 (never fabricated)
    missing = tfn.format_group_fill_message(
        "US",
        {"timestamp": "bad", "side": "손절", "ticker": "NVDA", "fill_price": float("nan")},
        "SELL",
        ledger=None,
    )
    assert "현금잔고: 미확인" in missing
    assert "계좌 누적수익률: 미확인" in missing
    assert "실현손익: 미확인" in missing
    assert "테스트" in tfn.format_group_test_message()
    assert "모의" in tfn.format_group_test_message()


def test_dual_personal_and_group_delivery_fault_isolation_and_command_blocking(tmp_path, monkeypatch):
    VALID_GROUP_ID = "-1001234567890"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = tmp_path / "notifier.sqlite3"

    # Initial historical fill (must NEVER be sent to either personal or newly attached group)
    _write_ledger(
        data_dir,
        "KRX",
        {
            "initial_capital": 10_000_000.0,
            "cash": 9_300_000.0,
            "holdings": {"005930": {"shares": 10, "buy_price": 70_000.0, "current_price": 70_000.0}},
            "trade_logs": [
                {
                    "timestamp": "2026-12-30T10:00:00+09:00",
                    "side": "매수",
                    "ticker": "005930",
                    "name": "삼성전자",
                    "fill_price": 70_000.0,
                    "quantity": 10.0,
                    "amount": 700_000.0,
                }
            ],
        },
    )
    _write_ledger(data_dir, "US", {"initial_capital": 10_000.0, "cash": 10_000.0, "holdings": {}, "trade_logs": []})
    _write_ledger(data_dir, "UPBIT", {"initial_capital": 10_000_000.0, "cash": 10_000_000.0, "holdings": {}, "trade_logs": []})

    personal_sent: list[tuple[str, str]] = []
    group_sent: list[tuple[str, str]] = []
    group_outcomes = [
        ("retry", None, 10, "HTTP 429: Too Many Requests"),
        ("sent", 901, None, "ok"),
    ]

    def fake_personal_send(token: str, chat_id: str, text: str):
        personal_sent.append((chat_id, text))
        return "sent", 100 + len(personal_sent), None, "ok"

    def fake_group_send(token: str, chat_id: str, text: str):
        outcome = group_outcomes.pop(0) if group_outcomes else ("sent", 999, None, "ok")
        if outcome[0] == "sent":
            group_sent.append((chat_id, text))
        return outcome

    now = [1_798_900_000.0]
    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        group_chat_id=VALID_GROUP_ID,
        sender=fake_personal_send,
        group_sender=fake_group_send,
        clock=lambda: now[0],
    )

    # 1) First boot seeds BOTH personal and group without sending historical fill
    r0 = notifier.step()
    assert r0["scanned"]["seeded"] == 1
    assert r0["scanned"]["group_seeded"] == 1
    assert personal_sent == []
    assert group_sent == []

    # 2) New US fill: personal succeeds immediately while group hits 429 retry (independent!)
    _write_ledger(
        data_dir,
        "US",
        {
            "initial_capital": 10_000.0,
            "cash": 7_900.0,
            "holdings": {"TSLA": {"shares": 5.0, "buy_price": 420.0, "current_price": 420.0}},
            "trade_logs": [
                {
                    "timestamp": "2027-01-25T23:45:00+09:00",
                    "side": "매수",
                    "ticker": "TSLA",
                    "fill_price": 420.0,
                    "quantity": 5.0,
                    "amount": 2100.0,
                }
            ],
        },
    )
    r1 = notifier.step()
    assert r1["dispatched"]["sent"] == 1
    assert r1["dispatched"]["group_retry"] == 1
    assert len(personal_sent) == 1 and "[미국주식 | 모의 매수]" in personal_sent[0][1]
    assert len(group_sent) == 0

    # After 12s, ONLY group retries and succeeds; personal is NOT duplicated!
    now[0] += 12.0
    r2 = notifier.step()
    assert r2["dispatched"]["sent"] == 0
    assert r2["dispatched"]["group_sent"] == 1
    assert len(personal_sent) == 1
    assert len(group_sent) == 1
    assert group_sent[0][0] == VALID_GROUP_ID
    assert "[민호뷰 | 미국주식 | 모의매수]" in group_sent[0][1]
    assert "현금잔고: $7,900.00" in group_sent[0][1]

    # 3) Group sender crash exception must NEVER affect personal notification delivery
    notifier.group_sender = lambda *_a: (_ for _ in ()).throw(RuntimeError("group socket boom"))
    _write_ledger(
        data_dir,
        "UPBIT",
        {
            "initial_capital": 10_000_000.0,
            "cash": 9_000_000.0,
            "holdings": {"KRW-BTC": {"shares": 0.01, "buy_price": 100_000_000.0, "current_price": 100_000_000.0}},
            "trade_logs": [
                {
                    "timestamp": "2027-01-26T09:05:00+09:00",
                    "side": "매수",
                    "ticker": "KRW-BTC",
                    "fill_price": 100_000_000.0,
                    "quantity": 0.01,
                    "amount": 1_000_000.0,
                }
            ],
        },
    )
    r3 = notifier.step()
    assert r3["dispatched"]["sent"] == 1
    assert r3["dispatched"]["group_uncertain"] == 1
    assert len(personal_sent) == 2

    # 4) Restart preserves both personal & group state (zero duplicates) + recovers sending->uncertain in group_deliveries
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """INSERT INTO group_deliveries
               (fill_id, market, direction, ticker, event_ts, message, status, attempts, next_attempt_at, created_at)
               VALUES ('g-crash-1', 'US', 'BUY', 'NVDA', '2027-01-26T23:40:00+09:00', 'msg', 'sending', 1, 0, 1)"""
        )
    restarted = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        group_chat_id=VALID_GROUP_ID,
        sender=fake_personal_send,
        group_sender=fake_group_send,
        clock=lambda: now[0] + 5.0,
    )
    assert restarted.recover_interrupted() == 1
    r4 = restarted.step()
    assert r4["dispatched"]["sent"] == 0
    assert r4["dispatched"]["group_sent"] == 0

    # 5) Approved group allows read-only mock account status (/status, /account, 계좌현황) while blocking trade/settings/unapproved groups
    assert tfn.validate_telegram_group_config(VALID_TOKEN, VALID_CHAT_ID)[0] is False
    assert tfn.validate_telegram_group_config(VALID_TOKEN, "")[0] is False
    assert tfn.validate_telegram_group_config(VALID_TOKEN, VALID_GROUP_ID)[0] is True

    monkeypatch.setenv("TELEGRAM_GROUP_CHAT_ID", VALID_GROUP_ID)
    assert VALID_GROUP_ID not in tfn.sanitize_text(f"err chat={VALID_GROUP_ID}")

    # Command classification checks for slash commands, bot mentions, and Korean queries
    assert tfn.classify_incoming_command("/status") == "account_status"
    assert tfn.classify_incoming_command("/status@MMASTRA_bot") == "account_status"
    assert tfn.classify_incoming_command("/ACCOUNT@MMASTRA_bot") == "account_status"
    assert tfn.classify_incoming_command("계좌현황") == "account_status"
    assert tfn.classify_incoming_command("/계좌현황@MMASTRA_bot") == "account_status"
    assert tfn.classify_incoming_command("@MMASTRA_bot 계좌 현황") == "account_status"
    assert tfn.classify_incoming_command("/buy@MMASTRA_bot TSLA") == "trade_rejected"

    group_sent_before = len(group_sent)
    personal_sent_before = len(personal_sent)
    batches = [
        [],  # first boot seed offset
        [
            {"update_id": 21, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": 444555, "is_bot": False}, "text": "/status@MMASTRA_bot"}},
            {"update_id": 22, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": int(VALID_CHAT_ID), "is_bot": False}, "text": "계좌현황"}},
            {"update_id": 23, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": int(VALID_CHAT_ID), "is_bot": False}, "text": "매수 삼성전자"}},
            {"update_id": 24, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": 444555, "is_bot": False}, "text": "안녕"}},
            {"update_id": 25, "message": {"chat": {"id": -1009999999999, "type": "supergroup"}, "from": {"id": 555, "is_bot": False}, "text": "/status"}},
            {"update_id": 26, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": 999, "is_bot": True}, "text": "/status"}},
        ],
        [
            {"update_id": 27, "message": {"chat": {"id": int(VALID_CHAT_ID), "type": "private"}, "from": {"id": int(VALID_CHAT_ID), "is_bot": False}, "text": "계좌현황"}},
            {"update_id": 28, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "group"}, "from": {"id": 444555, "is_bot": False}, "text": "/account"}},
        ],
    ]
    restarted.update_fetcher = lambda _t, _o: batches.pop(0) if batches else []
    restarted.poll_commands()  # seed offset
    cmd_res = restarted.poll_commands()
    assert cmd_res["group_replied"] == 1
    assert cmd_res["replied"] == 1
    assert cmd_res["ignored"] == 2  # trade command + casual chat in approved group silently ignored
    assert cmd_res["unauthorized"] == 2  # unregistered group + bot sender blocked
    assert cmd_res["rejected_trade"] == 0
    assert len(group_sent) == group_sent_before + 1
    assert group_sent[-1][0] == VALID_GROUP_ID
    assert "📊 민호뷰 모의투자 계좌현황" in group_sent[-1][1]
    assert len(personal_sent) == personal_sent_before  # personal chat untouched

    # Group reply failure must NEVER block personal status reply in the same batch
    restarted.group_sender = lambda *_a: (_ for _ in ()).throw(RuntimeError("group reply error"))
    cmd_res2 = restarted.poll_commands()
    assert cmd_res2["replied"] == 1
    assert cmd_res2["group_replied"] == 0
    assert cmd_res2["errors"] == 1
    assert len(personal_sent) == personal_sent_before + 1
    restarted.group_sender = fake_group_send

    # 6) Group test message sends cleanly ONLY when group_chat_id is valid negative ID
    ok_g, detail_g = restarted.send_group_test()
    assert ok_g is True
    assert "sent" in detail_g


