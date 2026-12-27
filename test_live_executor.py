"""Tests for persistent idempotent broker execution and signal-driven bot buy/sell."""

from __future__ import annotations

import pandas as pd

from live_executor import (
    execute_signal_order,
    get_execution_status,
    set_ui_kill_switch,
)
from upbit_paper_trader import update_account as update_upbit_account
from us_paper_trader import update_account as update_us_account


def test_execute_signal_order_dry_run_idempotency_and_daily_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setenv("MAX_ORDER_KRW", "200000")
    monkeypatch.setenv("MAX_ORDER_USD", "200")
    monkeypatch.setenv("DAILY_MAX_ORDER_COUNT", "2")
    ledger_path = tmp_path / "ledger.json"

    # 1. Valid KRX DRY RUN buy — auto-scales 10 shares @ 80,000 -> 2 shares (160,000 <= 200,000)
    r1 = execute_signal_order(
        market="KRX",
        symbol="005930",
        name="삼성전자",
        side="BUY",
        price=80_000.0,
        quantity=10,
        source="KR_BOT",
        idempotency_key="KRX:20261227:005930:BUY",
        ledger_path=ledger_path,
    )
    assert r1["accepted"] is True
    assert r1["dry_run"] is True
    assert r1["quantity"] == 2
    assert r1["notional"] == 160_000.0

    # 2. Exact duplicate idempotency key must be blocked without consuming daily count
    dup = execute_signal_order(
        market="KRX",
        symbol="005930",
        name="삼성전자",
        side="BUY",
        price=80_000.0,
        quantity=2,
        source="KR_BOT",
        idempotency_key="KRX:20261227:005930:BUY",
        ledger_path=ledger_path,
    )
    assert dup["accepted"] is False
    assert dup.get("duplicate") is True

    # 3. Second distinct order (Upbit) passes and scales to 200,000 KRW cap
    r2 = execute_signal_order(
        market="UPBIT",
        symbol="KRW-BTC",
        name="비트코인",
        side="BUY",
        price=100_000_000.0,
        krw_amount=500_000.0,
        source="UPBIT_BOT",
        idempotency_key="UPBIT:20261227:KRW-BTC:BUY",
        ledger_path=ledger_path,
    )
    assert r2["accepted"] is True
    assert r2["notional"] == 200_000.0

    # 4. Third order exceeds persistent daily limit (2) and is safely rejected
    r3 = execute_signal_order(
        market="US",
        symbol="NVDA",
        name="엔비디아",
        side="BUY",
        price=140.0,
        quantity=1,
        source="US_BOT",
        idempotency_key="US:20261227:NVDA:BUY",
        ledger_path=ledger_path,
    )
    assert r3["accepted"] is False
    assert "한도" in r3["message"]


def test_ui_kill_switch_blocks_all_orders_persistently(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    ledger_path = tmp_path / "ledger.json"

    set_ui_kill_switch(True, ledger_path=ledger_path)
    st = get_execution_status(ledger_path=ledger_path)
    assert st["kill_switch"] is True
    assert st["ui_kill_switch"] is True

    blocked = execute_signal_order(
        market="US",
        symbol="AAPL",
        name="애플",
        side="BUY",
        price=150.0,
        quantity=1,
        source="CHART_SIGNAL",
        ledger_path=ledger_path,
    )
    assert blocked["accepted"] is False
    assert "킬스위치" in blocked["message"]

    set_ui_kill_switch(False, ledger_path=ledger_path)
    ok = execute_signal_order(
        market="US",
        symbol="AAPL",
        name="애플",
        side="BUY",
        price=150.0,
        quantity=1,
        source="CHART_SIGNAL",
        ledger_path=ledger_path,
    )
    assert ok["accepted"] is True


def test_bots_forward_buy_and_sell_to_broker_executor(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_ENABLED", "false")
    monkeypatch.setenv("LIVE_TRADING", "false")
    ledger_path = tmp_path / "ledger.json"

    def _exec(**kwargs):
        return execute_signal_order(ledger_path=ledger_path, **kwargs)

    # 1. US Bot BUY -> forwards BUY to KIS executor and records broker_orders
    us_path = tmp_path / "us.json"
    us_cands = pd.DataFrame(
        [
            {
                "ticker": "NVDA",
                "name": "엔비디아",
                "current_price": 140.0,
                "stop_price": 128.0,
                "target_price": 165.0,
                "dollar_volume": 1e9,
            }
        ]
    )
    us_acct = update_us_account(
        "20261216",
        us_cands,
        {},
        data_path=us_path,
        broker_executor=_exec,
    )
    assert "NVDA" in us_acct["holdings"]
    assert len(us_acct["broker_orders"]) == 1
    assert us_acct["broker_orders"][0]["side"] == "BUY"
    assert us_acct["broker_orders"][0]["broker"] == "KIS"

    # 2. Next day target hit -> forwards SELL to KIS executor
    us_acct2 = update_us_account(
        "20261217",
        pd.DataFrame(),
        {"NVDA": {"open": 166.0, "high": 168.0, "low": 164.0, "close": 167.0}},
        data_path=us_path,
        broker_executor=_exec,
    )
    assert "NVDA" not in us_acct2["holdings"]
    assert len(us_acct2["broker_orders"]) == 2
    assert us_acct2["broker_orders"][-1]["side"] == "SELL"

    # 3. Upbit Coin Bot BUY -> forwards BUY to Upbit executor
    coin_path = tmp_path / "coin.json"
    coin_cands = pd.DataFrame(
        [
            {
                "ticker": "KRW-SOL",
                "name": "솔라나",
                "current_price": 200_000.0,
                "stop_price": 185_000.0,
                "target_price": 230_000.0,
                "turnover_24h": 5e10,
            }
        ]
    )
    coin_acct = update_upbit_account(
        "20261216",
        coin_cands,
        {},
        data_path=coin_path,
        broker_executor=_exec,
    )
    assert "KRW-SOL" in coin_acct["holdings"]
    assert coin_acct["broker_orders"][-1]["broker"] == "UPBIT"
    assert coin_acct["broker_orders"][-1]["side"] == "BUY"


def test_scalp_mode_bypasses_daily_5_order_cap_without_consuming_stock_quota(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setenv("DAILY_MAX_ORDER_COUNT", "2")
    monkeypatch.setenv("SCALP_UNLIMITED_DAILY_ORDERS", "true")
    monkeypatch.setenv("MAX_ORDER_KRW", "200000")
    ledger_path = tmp_path / "scalp_ledger.json"

    # Execute 8 scalping orders (way past DAILY_MAX_ORDER_COUNT=2) — all must succeed!
    for idx in range(8):
        rec = execute_signal_order(
            market="UPBIT",
            symbol="KRW-SOL",
            name="솔라나",
            side="BUY" if idx % 2 == 0 else "SELL",
            price=200_000.0,
            quantity=0.5,
            krw_amount=100_000.0 if idx % 2 == 0 else None,
            source="UPBIT_SCALP_BOT",
            idempotency_key=f"UPBIT:20261227_11{idx:02d}:KRW-SOL:{'BUY' if idx % 2 == 0 else 'SELL'}",
            ledger_path=ledger_path,
        )
        assert rec["accepted"] is True

    # Stock daily quota remains untouched (0/2 used), while scalp counter tracks 8!
    st = get_execution_status(ledger_path=ledger_path)
    assert st["scalp_orders_used"] == 8
    assert st["daily_orders_used"] == 0

    # Kill-switch STILL blocks scalping immediately!
    set_ui_kill_switch(True, ledger_path=ledger_path)
    blocked = execute_signal_order(
        market="UPBIT",
        symbol="KRW-SOL",
        name="솔라나",
        side="BUY",
        price=200_000.0,
        krw_amount=100_000.0,
        source="UPBIT_SCALP_BOT",
        idempotency_key="UPBIT:20261227_1200:KRW-SOL:BUY",
        ledger_path=ledger_path,
    )
    assert blocked["accepted"] is False
    assert "킬스위치" in blocked["message"]
