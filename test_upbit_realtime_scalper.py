"""Unit tests for the 24/7 Hybrid Real-Time WebSocket Upbit Scalper & Dual Gemini AI filter."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ai_decider import (
    AIDecision,
    SCALP_AI_MODE_PER_TRADE,
    SCALP_AI_MODE_REGIME_CACHE,
    evaluate_crypto_regime_sync,
    load_cached_crypto_regime,
    resolve_scalp_ai_mode,
)
from upbit_paper_trader import KST, load_account, new_account, _save_account
from upbit_realtime_scalper import (
    LiveMarketStore,
    evaluate_realtime_tick_exit,
    find_hybrid_scalp_candidate,
    get_effective_scalp_ai_mode,
    load_realtime_status,
    process_realtime_entries,
    process_realtime_exits,
    save_realtime_status,
    set_scalp_ai_mode,
)


def _make_1m_breakout_frame(n: int = 120, base: float = 10_000.0) -> pd.DataFrame:
    """Create a realistic 1-minute OHLCV frame with uptrend + breakout on the last closed bar."""
    end_ts = datetime(2026, 12, 27, 20, 0, tzinfo=KST)
    idx = pd.date_range(end=end_ts, periods=n, freq="1min")
    prices = [base]
    for i in range(1, n):
        # Gentle bullish oscillation with ~0.25% bar volatility so 1m ATR clears fee+spread floor
        step = 0.0008 + (0.0018 if i % 2 == 0 else -0.0010)
        prices.append(prices[-1] * (1.0 + step))
    closes = np.asarray(prices, dtype=float)
    opens = closes * (1.0 - 0.0012)
    highs = closes * 1.0025
    lows = opens * 0.9980
    vols = np.full(n, 1000.0)

    # Realistic short pullback (brings RSI7 down to ~50-65) then crisp bullish breakout on last 1m bar
    closes[-5] = closes[-6] * 0.996
    opens[-5] = closes[-6]
    closes[-4] = closes[-5] * 0.9965
    opens[-4] = closes[-5]
    closes[-3] = closes[-4] * 0.997
    opens[-3] = closes[-4]
    closes[-2] = closes[-3] * 1.0005
    opens[-2] = closes[-3]
    closes[-1] = closes[-2] * 1.0050
    opens[-1] = closes[-2] * 1.0002
    highs[-1] = closes[-1] * 1.0006
    lows[-1] = opens[-1] * 0.9994
    vols[-1] = 2400.0  # Strong 2.4x RVOL

    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


def test_live_market_store_ingests_ticker_orderbook_and_trade_strength() -> None:
    store = LiveMarketStore()
    now_t = 1_700_000_100.0

    store.ingest_ws_message(
        {
            "type": "ticker",
            "code": "KRW-SOL",
            "trade_price": 250_000.0,
            "acc_trade_price_24h": 150_000_000_000.0,
            "signed_change_rate": 0.032,
        },
        now_epoch=now_t,
    )
    store.ingest_ws_message(
        {
            "type": "orderbook",
            "code": "KRW-SOL",
            "orderbook_units": [
                {"ask_price": 250_100.0, "bid_price": 250_000.0, "ask_size": 10.0, "bid_size": 25.0},
                {"ask_price": 250_200.0, "bid_price": 249_900.0, "ask_size": 12.0, "bid_size": 20.0},
            ],
        },
        now_epoch=now_t,
    )
    # Stale trade (>30s old) should be pruned automatically
    store.ingest_ws_message(
        {"type": "trade", "code": "KRW-SOL", "trade_price": 249_500.0, "trade_volume": 50.0, "ask_bid": "ASK"},
        now_epoch=now_t - 45.0,
    )
    # Active 30s aggressive buy trades
    store.ingest_ws_message(
        {"type": "trade", "code": "KRW-SOL", "trade_price": 250_100.0, "trade_volume": 8.0, "ask_bid": "BID"},
        now_epoch=now_t - 5.0,
    )
    store.ingest_ws_message(
        {"type": "trade", "code": "KRW-SOL", "trade_price": 250_100.0, "trade_volume": 2.0, "ask_bid": "ASK"},
        now_epoch=now_t - 2.0,
    )

    st = store.get("KRW-SOL")
    assert st is not None
    assert st.best_bid == 250_000.0
    assert st.best_ask == 250_100.0
    assert st.spread_pct == pytest.approx(0.04, abs=0.005)
    assert st.orderbook_imbalance is not None and st.orderbook_imbalance > 2.0
    buy_ratio, strength_pct, cnt, _ = st.buy_pressure_stats(now_epoch=now_t)
    assert cnt == 2
    assert buy_ratio == pytest.approx(0.8, abs=0.01)
    assert strength_pct == pytest.approx(400.0, abs=1.0)


def test_realtime_tick_exit_instant_stop_target_and_4stage_trailing() -> None:
    now = datetime(2026, 12, 27, 20, 30, tzinfo=KST)
    base_pos = {
        "ticker": "KRW-XRP",
        "name": "리플",
        "buy_date": "20261227",
        "entry_ts": (now - timedelta(minutes=10)).isoformat(timespec="seconds"),
        "buy_price": 1000.0,
        "peak_price": 1000.0,
        "shares": 1000.0,
        "buy_fee": 500.0,
        "stop_price": 990.0,
        "target_price": 1040.0,
        "current_price": 1000.0,
        "mode": "scalp_hybrid",
    }

    # 1. Instant stop-loss
    ex, side, reason, _, _ = evaluate_realtime_tick_exit(base_pos, 989.5, now_ts=now)
    assert ex is True and side == "손절" and "1초 칼손절" in reason

    # 2. Instant target profit
    ex, side, reason, _, _ = evaluate_realtime_tick_exit(base_pos, 1041.0, now_ts=now)
    assert ex is True and side == "목표익절" and "목표익절" in reason

    # 3. 4-stage fee-aware real-time trailing ratchet (+1.9% spike -> raises stop to >= +1.0% lock)
    ex, _, _, new_stop, new_peak = evaluate_realtime_tick_exit(base_pos, 1019.0, now_ts=now)
    assert ex is False
    assert new_peak == pytest.approx(1019.0)
    assert new_stop is not None and new_stop >= 1010.0

    # Price retraces to trailed stop -> exits with net-of-fee profit ("목표익절")
    ratcheted = {**base_pos, "stop_price": new_stop, "peak_price": new_peak}
    ex, side, reason, _, _ = evaluate_realtime_tick_exit(ratcheted, new_stop - 0.1, now_ts=now)
    assert ex is True and side == "목표익절" and "트레일링 익절" in reason

    # 3b. Micro-dip noise (-0.45%) must NOT prematurely dump before stop_price (-1.0%)
    dip_df = _make_1m_breakout_frame(base=1010.0)
    ex_dip, _, _, _, _ = evaluate_realtime_tick_exit(base_pos, 995.5, now_ts=now, frame_1m=dip_df)
    assert ex_dip is False

    # 4. 90-minute hybrid time-stop
    old_pos = {**base_pos, "entry_ts": (now - timedelta(minutes=95)).isoformat(timespec="seconds")}
    ex, side, reason, _, _ = evaluate_realtime_tick_exit(old_pos, 1002.0, now_ts=now)
    assert ex is True and side == "시그널 매도" and "시간청산" in reason


def test_hybrid_candidate_accepts_strong_orderflow_and_blocks_dump_wall() -> None:
    df = _make_1m_breakout_frame()
    last_close = float(df["close"].iloc[-1])
    now_t = 1_700_000_200.0

    # Bullish live orderbook & trade strength
    store = LiveMarketStore()
    store.ingest_ws_message(
        {
            "type": "orderbook",
            "code": "KRW-ETH",
            "orderbook_units": [
                {"ask_price": last_close * 1.0005, "bid_price": last_close, "ask_size": 10.0, "bid_size": 18.0},
            ],
        },
        now_epoch=now_t,
    )
    for dt_off in (4.0, 2.0, 1.0):
        store.ingest_ws_message(
            {"type": "trade", "code": "KRW-ETH", "trade_price": last_close * 1.0005, "trade_volume": 5.0, "ask_bid": "BID"},
            now_epoch=now_t - dt_off,
        )

    cand = find_hybrid_scalp_candidate(
        "KRW-ETH",
        "이더리움",
        df,
        store.get("KRW-ETH"),
        btc_regime_ok=True,
        turnover_24h=80_000_000_000.0,
        now_epoch=now_t,
    )
    assert cand is not None
    assert cand["mode"] == "scalp_hybrid"
    assert cand["stop_price"] < cand["current_price"] < cand["target_price"]
    assert cand["orderbook_imbalance"] >= 1.5
    assert cand["trade_strength_pct"] >= 200.0

    # Stablecoin must always be excluded
    assert (
        find_hybrid_scalp_candidate("KRW-USDT", "테더", df, store.get("KRW-ETH"), btc_regime_ok=True, now_epoch=now_t)
        is None
    )

    # Wide spread (>0.25%) must be rejected
    wide_store = LiveMarketStore()
    wide_store.ingest_ws_message(
        {
            "type": "orderbook",
            "code": "KRW-ETH",
            "orderbook_units": [
                {"ask_price": last_close * 1.004, "bid_price": last_close, "ask_size": 10.0, "bid_size": 20.0},
            ],
        },
        now_epoch=now_t,
    )
    assert (
        find_hybrid_scalp_candidate("KRW-ETH", "이더리움", df, wide_store.get("KRW-ETH"), btc_regime_ok=True, now_epoch=now_t)
        is None
    )

    # Live sell-wall dump (low imbalance + aggressive ASK flow) must be rejected
    dump_store = LiveMarketStore()
    dump_store.ingest_ws_message(
        {
            "type": "orderbook",
            "code": "KRW-ETH",
            "orderbook_units": [
                {"ask_price": last_close * 1.0004, "bid_price": last_close, "ask_size": 40.0, "bid_size": 10.0},
            ],
        },
        now_epoch=now_t,
    )
    for dt_off in (3.0, 2.0, 1.0):
        dump_store.ingest_ws_message(
            {"type": "trade", "code": "KRW-ETH", "trade_price": last_close, "trade_volume": 10.0, "ask_bid": "ASK"},
            now_epoch=now_t - dt_off,
        )
    assert (
        find_hybrid_scalp_candidate("KRW-ETH", "이더리움", df, dump_store.get("KRW-ETH"), btc_regime_ok=True, now_epoch=now_t)
        is None
    )


def test_dual_gemini_ai_filter_regime_cache_and_per_trade(tmp_path: Path) -> None:
    data_path = tmp_path / "upbit_paper.json"
    _save_account(new_account(), data_path)
    now = datetime(2026, 12, 27, 20, 45, tzinfo=KST)
    cand = {
        "ticker": "KRW-SOL",
        "name": "솔라나",
        "current_price": 200_000.0,
        "stop_price": 198_000.0,
        "target_price": 204_000.0,
        "tv_score": 82,
        "tv_tags": "1m EMA9>21, 호가매수우위 1.80x, 체결강도 260%",
    }

    # A cached opinion cannot override the per-trade review.
    eval_calls: list[str] = []

    def _spy_eval(**kwargs: Any) -> AIDecision:
        eval_calls.append(str(kwargs.get("symbol")))
        return AIDecision(approved=len(eval_calls)>1, score=80, reason="건별 심사", model="mock-astra")

    risk_off = AIDecision(
        approved=False,
        score=28,
        reason="BTC 급락 장세",
        model="gemini-3.5-flash-lite",
        details={"regime": "RISK_OFF"},
    )
    entries_blocked = process_realtime_entries(
        [cand],
        {},
        data_path,
        now_ts=now,
        ai_mode=SCALP_AI_MODE_REGIME_CACHE,
        cached_regime=risk_off,
        ai_evaluator=_spy_eval,
    )
    assert entries_blocked == []
    assert eval_calls == ["KRW-SOL"]

    # An explicit approval is still required in a bull market.
    bull_regime = AIDecision(
        approved=True,
        score=76,
        reason="BTC 강세·수급 양호",
        model="gemini-3.5-flash-lite",
        details={"regime": "BULL"},
    )
    entries_fast = process_realtime_entries(
        [cand],
        {},
        data_path,
        now_ts=now,
        ai_mode=SCALP_AI_MODE_REGIME_CACHE,
        cached_regime=bull_regime,
        ai_evaluator=_spy_eval,
    )
    assert len(entries_fast) == 1
    assert entries_fast[0]["ticker"] == "KRW-SOL"
    assert eval_calls == ["KRW-SOL","KRW-SOL"]
    eval_calls.clear()
    acct = load_account(data_path)
    assert "KRW-SOL" in acct["holdings"]
    assert "[Astra 최종판정]" in acct["ai_decisions"][-1]["reason"]

    # 3. Mode 2 ('per_trade'): calls evaluator before buying; rejects if AI says REJECT
    cand_xrp = {**cand, "ticker": "KRW-XRP", "name": "리플", "current_price": 3000.0, "stop_price": 2970.0, "target_price": 3060.0}
    cand_ada = {**cand, "ticker": "KRW-ADA", "name": "에이다", "current_price": 1200.0, "stop_price": 1185.0, "target_price": 1230.0}

    def _selective_eval(**kwargs: Any) -> AIDecision:
        sym = str(kwargs.get("symbol"))
        eval_calls.append(sym)
        if sym == "KRW-XRP":
            return AIDecision(approved=False, score=42, reason="단기 과열 거절", model="gemini-3.5-flash-lite")
        return AIDecision(approved=True, score=84, reason="추세 돌파 승인", model="gemini-3.5-flash-lite")

    entries_strict = process_realtime_entries(
        [cand_xrp, cand_ada],
        {},
        data_path,
        now_ts=now + timedelta(minutes=5),
        ai_mode=SCALP_AI_MODE_PER_TRADE,
        cached_regime=risk_off,  # Ignored in per_trade mode
        ai_evaluator=_selective_eval,
    )
    assert eval_calls == ["KRW-XRP", "KRW-ADA"]
    assert [e["ticker"] for e in entries_strict] == ["KRW-ADA"]
    acct2 = load_account(data_path)
    assert "KRW-XRP" not in acct2["holdings"]
    assert "KRW-ADA" in acct2["holdings"]
    assert "[Astra 최종판정]" in acct2["ai_decisions"][-1]["reason"]


def test_persisted_ai_mode_toggle_and_heartbeat_status(tmp_path: Path) -> None:
    data_path = tmp_path / "upbit_paper.json"
    status_path = tmp_path / "upbit_realtime_status.json"
    _save_account(new_account(), data_path)

    # Per-trade review is mandatory.
    assert resolve_scalp_ai_mode("") == SCALP_AI_MODE_PER_TRADE
    assert get_effective_scalp_ai_mode(data_path) == SCALP_AI_MODE_PER_TRADE

    # Toggle to per_trade (2번) and confirm persisted
    assert set_scalp_ai_mode("per_trade", data_path) == SCALP_AI_MODE_PER_TRADE
    assert get_effective_scalp_ai_mode(data_path) == SCALP_AI_MODE_PER_TRADE

    # Legacy settings cannot bypass review.
    assert set_scalp_ai_mode("regime_cache", data_path) == SCALP_AI_MODE_PER_TRADE
    assert get_effective_scalp_ai_mode(data_path) == SCALP_AI_MODE_PER_TRADE

    # Heartbeat liveness check
    now_epoch = 1_700_000_500.0
    save_realtime_status(
        {
            "running": True,
            "ws_connected": True,
            "watched_count": 21,
            "ticks_received": 420,
            "heartbeat_epoch": now_epoch - 4.0,
        },
        status_path,
    )
    live_st = load_realtime_status(status_path, now_ts=now_epoch)
    assert live_st["is_live"] is True
    assert live_st["watched_count"] == 21

    stale_st = load_realtime_status(status_path, now_ts=now_epoch + 120.0)
    assert stale_st["is_live"] is False


def test_evaluate_crypto_regime_caches_on_disk_and_blocks_btc_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_path = tmp_path / "regime_cache.json"
    monkeypatch.setenv("GEMINI_API_KEY", "")  # Exercise deterministic local regime path cleanly

    # 1. Bullish BTC -> approved and persisted to cache
    dec1 = evaluate_crypto_regime_sync(
        btc_price=140_000_000.0,
        btc_change_15m_pct=0.65,
        btc_rsi7=61.0,
        btc_above_ema20=True,
        breadth_bullish_pct=65.0,
        avg_spread_pct=0.06,
        btc_regime_ok=True,
        ttl_minutes=20,
        cache_path=cache_path,
    )
    assert dec1.approved is True
    assert (dec1.details or {}).get("regime") == "BULL"
    assert load_cached_crypto_regime(cache_path) is not None

    # 2. Second call within TTL hits disk cache immediately
    dec2 = evaluate_crypto_regime_sync(
        btc_price=139_500_000.0,
        btc_change_15m_pct=-0.1,
        btc_regime_ok=True,
        ttl_minutes=20,
        cache_path=cache_path,
    )
    assert (dec2.details or {}).get("cache_hit") is True
    assert dec2.approved is True

    # 3. Forced refresh during BTC crash -> RISK_OFF
    dec3 = evaluate_crypto_regime_sync(
        btc_price=135_000_000.0,
        btc_change_15m_pct=-2.3,
        btc_rsi7=24.0,
        btc_above_ema20=False,
        breadth_bullish_pct=15.0,
        avg_spread_pct=0.28,
        btc_regime_ok=False,
        ttl_minutes=20,
        force_refresh=True,
        cache_path=cache_path,
    )
    assert dec3.approved is False
    assert (dec3.details or {}).get("regime") == "RISK_OFF"


def test_realtime_exit_triggers_broker_and_updates_account(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("upbit_realtime_scalper.evaluate_gpt_exit_candidate_sync",lambda **k:AIDecision(True,88,"fixture","mock-astra"))
    data_path = tmp_path / "upbit_paper.json"
    now = datetime(2026, 12, 27, 21, 0, tzinfo=KST)
    acct = new_account()
    acct["cash"] = 8_000_000.0
    acct["holdings"]["KRW-DOGE"] = {
        "ticker": "KRW-DOGE",
        "name": "도지코인",
        "buy_date": "20261227",
        "entry_ts": (now - timedelta(minutes=5)).isoformat(timespec="seconds"),
        "buy_price": 500.0,
        "peak_price": 500.0,
        "shares": 4000.0,
        "buy_fee": 1000.0,
        "stop_price": 495.0,
        "target_price": 510.0,
        "current_price": 500.0,
        "mode": "scalp_hybrid",
    }
    _save_account(acct, data_path)

    store = LiveMarketStore()
    store.ingest_ws_message(
        {
            "type": "orderbook",
            "code": "KRW-DOGE",
            "orderbook_units": [{"ask_price": 511.0, "bid_price": 510.5, "ask_size": 100.0, "bid_size": 200.0}],
        }
    )
    broker_calls: list[dict[str, Any]] = []

    def _fake_broker(**kwargs: Any) -> dict[str, Any]:
        broker_calls.append(kwargs)
        return {"broker": "UPBIT", "side": kwargs["side"], "symbol": kwargs["symbol"], "accepted": True, "dry_run": True}

    exits = process_realtime_exits(
        store,
        {},
        data_path,
        now_ts=now,
        broker_executor=_fake_broker,
    )
    assert len(exits) == 1
    assert exits[0]["ticker"] == "KRW-DOGE"
    assert len(broker_calls) == 1
    assert broker_calls[0]["side"] == "SELL"
    assert broker_calls[0]["source"] == "UPBIT_SCALP_BOT"
    updated = load_account(data_path)
    assert "KRW-DOGE" not in updated["holdings"]
    assert len(updated["closed_trades"]) == 1
    assert updated["closed_trades"][0]["realized_pnl"] > 0


def test_fee_aware_anti_overtrading_pacing_and_caps(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("upbit_realtime_scalper.evaluate_trade_candidate_sync",lambda **k:AIDecision(True,88,"fixture","mock-astra"))
    data_path = tmp_path / "upbit_paper.json"
    _save_account(new_account(), data_path)
    t0 = datetime(2026, 12, 27, 21, 0, tzinfo=KST)
    bull = AIDecision(approved=True, score=78, reason="강세", model="local")

    def _cand(sym: str, price: float = 10_000.0) -> dict[str, Any]:
        return {
            "ticker": sym,
            "name": sym,
            "current_price": price,
            "stop_price": price * 0.988,
            "target_price": price * 1.024,
            "tv_score": 84,
            "tv_tags": "1m EMA9>21, 호가매수우위 1.9x",
        }

    # 1. Cycle cap: only 1 coin entered per cycle (prevents simultaneous 4-coin batch buys)
    e1 = process_realtime_entries([_cand("KRW-SOL"), _cand("KRW-ETH")], {}, data_path, now_ts=t0, cached_regime=bull)
    assert [e["ticker"] for e in e1] == ["KRW-SOL"]

    # 2. Global 3-minute spacing blocks immediate next buy (60s later)
    e_blocked = process_realtime_entries(
        [_cand("KRW-ETH")], {}, data_path, now_ts=t0 + timedelta(seconds=60), cached_regime=bull
    )
    assert e_blocked == []

    # 3. After 4 minutes -> allowed (2nd holding), after 8 minutes -> allowed (3rd holding)
    e2 = process_realtime_entries(
        [_cand("KRW-ETH")], {}, data_path, now_ts=t0 + timedelta(minutes=4), cached_regime=bull
    )
    assert [e["ticker"] for e in e2] == ["KRW-ETH"]
    e3 = process_realtime_entries(
        [_cand("KRW-XRP")], {}, data_path, now_ts=t0 + timedelta(minutes=8), cached_regime=bull
    )
    assert [e["ticker"] for e in e3] == ["KRW-XRP"]

    # 4. Max 3 holdings cap + hourly 3-entry cap blocks 4th buy
    e4 = process_realtime_entries(
        [_cand("KRW-ADA")], {}, data_path, now_ts=t0 + timedelta(minutes=15), cached_regime=bull
    )
    assert e4 == []

    # Even if one holding is closed, hourly cap (3 buys/hour) still blocks a 4th buy within 60m
    acct = load_account(data_path)
    acct["holdings"].pop("KRW-XRP", None)
    _save_account(acct, data_path)
    e4_hourly = process_realtime_entries(
        [_cand("KRW-ADA")], {}, data_path, now_ts=t0 + timedelta(minutes=20), cached_regime=bull
    )
    assert e4_hourly == []

    # After 65 minutes (outside rolling 1h window), 4th buy is permitted again
    e4_after_hour = process_realtime_entries(
        [_cand("KRW-ADA")], {}, data_path, now_ts=t0 + timedelta(minutes=65), cached_regime=bull
    )
    assert [e["ticker"] for e in e4_after_hour] == ["KRW-ADA"]
