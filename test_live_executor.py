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
    from ai_decider import AIDecision
    for module in ("us_paper_trader","upbit_paper_trader"):
        for name in ("evaluate_trade_candidate_sync","evaluate_gpt_exit_candidate_sync"):
            monkeypatch.setattr(module+"."+name,lambda **k:AIDecision(True,85,"fixture","mock-astra"))
    monkeypatch.setenv("AI_ENABLED", "false")
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.delenv("STOCK_BROKER", raising=False)
    ledger_path = tmp_path / "ledger.json"

    def _exec(**kwargs):
        return execute_signal_order(ledger_path=ledger_path, **kwargs)

    # 1. US Bot BUY -> forwards BUY to Kiwoom REST executor by default and records broker_orders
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
    assert us_acct["broker_orders"][0]["broker"] == "KIWOOM"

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


def test_execute_signal_order_switches_between_kiwoom_and_kis(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setenv("DAILY_MAX_ORDER_COUNT", "10")
    ledger_path = tmp_path / "switch_ledger.json"

    # Default (unset or STOCK_BROKER=kiwoom) routes KRX & US to KIWOOM
    monkeypatch.delenv("STOCK_BROKER", raising=False)
    kr_kw = execute_signal_order(
        market="KRX",
        symbol="005930",
        name="삼성전자",
        side="BUY",
        price=80_000.0,
        quantity=1,
        source="KR_BOT",
        ledger_path=ledger_path,
    )
    assert kr_kw["accepted"] is True
    assert kr_kw["broker"] == "KIWOOM"

    # Setting STOCK_BROKER=kis switches cleanly back to KIS with zero code edits
    monkeypatch.setenv("STOCK_BROKER", "kis")
    us_kis = execute_signal_order(
        market="US",
        symbol="NVDA",
        name="엔비디아",
        side="BUY",
        price=140.0,
        quantity=1,
        source="US_BOT",
        ledger_path=ledger_path,
    )
    assert us_kis["accepted"] is True
    assert us_kis["broker"] == "KIS"
    st = get_execution_status(ledger_path=ledger_path)
    assert st["stock_broker"] == "KIS"


def test_security_circuit_breakers_notional_cap_burst_autokill_and_live_lock(monkeypatch, tmp_path):
    # 1. Daily cumulative KRW notional cap stops runaway scalping volume even when count is unlimited
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setenv("SCALP_UNLIMITED_DAILY_ORDERS", "true")
    monkeypatch.setenv("MAX_ORDER_KRW", "200000")
    monkeypatch.setenv("DAILY_MAX_NOTIONAL_KRW", "350000")
    monkeypatch.setenv("MAX_ORDERS_PER_10MIN", "10")
    notional_ledger = tmp_path / "notional.json"

    r1 = execute_signal_order(
        market="UPBIT",
        symbol="KRW-BTC",
        name="비트코인",
        side="BUY",
        price=100_000_000.0,
        krw_amount=200_000.0,
        source="UPBIT_SCALP_BOT",
        ledger_path=notional_ledger,
    )
    assert r1["accepted"] is True

    r2 = execute_signal_order(
        market="UPBIT",
        symbol="KRW-ETH",
        name="이더리움",
        side="BUY",
        price=4_000_000.0,
        krw_amount=200_000.0,
        source="UPBIT_SCALP_BOT",
        ledger_path=notional_ledger,
    )
    assert r2["accepted"] is False
    assert "일일 누적 원화 주문 한도" in r2["message"]

    # 2. Rolling 10-minute burst limiter stops rapid loops
    monkeypatch.setenv("DAILY_MAX_NOTIONAL_KRW", "5000000")
    monkeypatch.setenv("MAX_ORDERS_PER_10MIN", "2")
    burst_ledger = tmp_path / "burst.json"
    for idx in range(2):
        ok = execute_signal_order(
            market="UPBIT",
            symbol="KRW-SOL",
            name="솔라나",
            side="BUY",
            price=200_000.0,
            krw_amount=50_000.0,
            source="UPBIT_SCALP_BOT",
            ledger_path=burst_ledger,
        )
        assert ok["accepted"] is True
    burst_blocked = execute_signal_order(
        market="UPBIT",
        symbol="KRW-SOL",
        name="솔라나",
        side="BUY",
        price=200_000.0,
        krw_amount=50_000.0,
        source="UPBIT_SCALP_BOT",
        ledger_path=burst_ledger,
    )
    assert burst_blocked["accepted"] is False
    assert "10분 폭주 방지" in burst_blocked["message"]

    # 3. LIVE_TRADING=true blocks manual UI CHART_SIGNAL orders if dashboard password/PIN are unset
    monkeypatch.setenv("LIVE_TRADING", "true")
    monkeypatch.setenv("LIVE_TRADING_REQUIRE_DASHBOARD_LOCK", "true")
    monkeypatch.delenv("APP_ACCESS_PASSWORD", raising=False)
    monkeypatch.delenv("APP_ADMIN_PIN", raising=False)
    monkeypatch.setenv("MAX_ORDERS_PER_10MIN", "10")
    lock_ledger = tmp_path / "lock_guard.json"

    ui_blocked = execute_signal_order(
        market="KRX",
        symbol="005930",
        name="삼성전자",
        side="BUY",
        price=80_000.0,
        quantity=1,
        source="CHART_SIGNAL",
        ledger_path=lock_ledger,
    )
    assert ui_blocked["accepted"] is False
    assert "보안 잠금 미설정" in ui_blocked["message"]

    # 4. Consecutive live broker API failures automatically engage persistent kill switch
    monkeypatch.setenv("MAX_CONSECUTIVE_ORDER_ERRORS", "2")
    err_ledger = tmp_path / "autokill.json"

    class _FailingKiwoom:
        is_paper = True
        guard = None

        def submit_kr_order(self, **kwargs):
            raise RuntimeError("Simulated 403/500 exchange error")

    fail1 = execute_signal_order(
        market="KRX",
        symbol="005930",
        name="삼성전자",
        side="BUY",
        price=80_000.0,
        quantity=1,
        source="KR_BOT",
        ledger_path=err_ledger,
        kiwoom_adapter=_FailingKiwoom(),
    )
    assert fail1["accepted"] is False
    assert get_execution_status(ledger_path=err_ledger)["kill_switch"] is False

    fail2 = execute_signal_order(
        market="KRX",
        symbol="005930",
        name="삼성전자",
        side="BUY",
        price=80_000.0,
        quantity=1,
        source="KR_BOT",
        ledger_path=err_ledger,
        kiwoom_adapter=_FailingKiwoom(),
    )
    assert fail2["accepted"] is False
    assert fail2.get("auto_kill_triggered") is True
    assert get_execution_status(ledger_path=err_ledger)["kill_switch"] is True
