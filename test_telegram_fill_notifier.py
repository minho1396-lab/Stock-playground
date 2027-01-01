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
