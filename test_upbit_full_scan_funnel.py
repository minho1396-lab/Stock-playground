"""Isolated verification suite for Upbit full-KRW scan, daily caching, intraday change detection, and 9-stage funnel."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ai_decider import AIDecision
import minhoview_ui_v2 as ui_v2
import swing_lab as lab
import upbit_paper_trader as upbit
from upbit_universe import (
    MAX_SWING_ATR_PCT,
    MIN_KRW_TURNOVER_24H,
    build_forming_intraday_frame,
    build_funnel_stage_rows,
    classify_upbit_market_entry,
    evaluate_btc_swing_regime,
    format_funnel_scan_note,
)

KST = ZoneInfo("Asia/Seoul")


def _make_daily_dates(end_day: str = "2027-01-01", periods: int = 100) -> pd.DatetimeIndex:
    return pd.date_range(end=f"{end_day} 09:00:00", periods=periods, freq="D", tz=KST)


def _make_btc_frame(kind: str, end_day: str = "2027-01-01", periods: int = 100) -> pd.DataFrame:
    dates = _make_daily_dates(end_day, periods)
    if kind == "breakout":
        closes = np.linspace(55_000_000.0, 68_000_000.0, periods)
        closes[-20:] = np.linspace(62_000_000.0, 70_000_000.0, 20)
    elif kind == "range":
        closes = np.full(periods, 65_000_000.0)
        closes[-20:] = [64_500_000.0, 64_000_000.0, 63_800_000.0, 64_200_000.0] * 5
        closes[-1] = 63_900_000.0  # Slightly below MA20 (~64.1M), above MA50*0.98 (~63.35M) -> true range!
    elif kind == "weak":
        closes = np.concatenate([np.linspace(72_000_000.0, 73_000_000.0, periods - 25), np.linspace(72_000_000.0, 62_000_000.0, 25)])
    elif kind == "crash":
        closes = np.linspace(65_000_000.0, 66_000_000.0, periods)
        closes[-1] = 61_500_000.0  # -6.8% 1-day drop -> crash!
    else:
        raise ValueError(kind)
    return pd.DataFrame(
        {
            "open": closes * 0.995,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(periods, 2500.0),
        },
        index=dates,
    )


def _make_clean_pullback_coin(
    end_day: str = "2027-01-01",
    *,
    base_price: float = 10_000.0,
    vol_mult: float = 1.35,
    high_atr: bool = False,
    low_hist_liq: bool = False,
    periods: int = 100,
) -> pd.DataFrame:
    dates = _make_daily_dates(end_day, periods)
    closes = np.linspace(base_price * 0.72, base_price * 1.01, periods)
    closes[-5] = base_price * 0.995
    closes[-4] = base_price * 0.980
    closes[-3] = base_price * 0.968
    closes[-2] = base_price * 0.965
    closes[-1] = base_price * 0.995
    opens = closes * 0.995
    opens[-4] = base_price * 0.995
    opens[-3] = base_price * 0.980
    opens[-2] = base_price * 0.970
    opens[-1] = base_price * 0.972
    spread = 0.09 if high_atr else 0.015
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    lows[-2] = base_price * 0.955
    # Ensure 20d avg KRW turnover >= 5억원 unless low_hist_liq=True
    base_vol = (10_000_000.0 / base_price) if low_hist_liq else (120_000_000.0 / base_price * 10.0)
    vols = np.full(periods, base_vol)
    vols[-1] = base_vol * vol_mult
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )


def _make_breakout_coin(end_day: str = "2027-01-01", *, base_price: float = 5_000.0, periods: int = 100) -> pd.DataFrame:
    dates = _make_daily_dates(end_day, periods)
    # Realistic consolidation (slightly below MA60) with normal daily swings -> RSI ~ 60 on breakout!
    osc = np.array([((-1) ** i) * (base_price * 0.012) for i in range(periods)])
    trend = np.concatenate([np.full(periods - 21, base_price * 1.05), np.full(20, base_price), np.array([base_price * 1.04])])
    closes = trend + osc
    closes[-1] = base_price * 1.045
    opens = closes * 0.996
    opens[-1] = base_price * 1.005
    highs = np.maximum(opens, closes) * 1.006
    lows = np.minimum(opens, closes) * 0.994
    base_vol = 1_000_000_000.0 / base_price
    vols = np.full(periods, base_vol)
    vols[-1] = base_vol * 1.45
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )


def _mock_approve(**kw):
    v = dict(status="ok", approved=True, score=85)
    return AIDecision(True, 85, "mock-approve", "mock-astra", False, dict(gpt_primary=v, gpt_shadow=v))


def _mock_reject(**kw):
    v = dict(status="ok", approved=False, score=45, reason="mock-reject")
    return AIDecision(False, 45, "mock-reject", "mock-astra", False, dict(gpt_primary=v, gpt_shadow=v))


def test_full_krw_universe_filters_warnings_cautions_halted_and_low_liquidity():
    now_ts = time.time()
    fresh_ms = int(now_ts * 1000) - 5_000
    stale_ms = int((now_ts - 3600) * 1000)

    class FakeResp:
        def __init__(self, data):
            self._data = data
            self.status_code = 200
            self.headers = {}

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    # Build 45 KRW markets (> legacy top 30!): 1 warning, 1 hard caution, 1 stablecoin, 1 halted, 1 thin, 40 healthy liquid coins!
    mkt_all = [
        {"market": "KRW-WARN", "korean_name": "유의코인", "market_event": {"warning": True, "caution": {}}},
        {"market": "KRW-CAUT", "korean_name": "괴리코인", "market_event": {"warning": False, "caution": {"GLOBAL_PRICE_DIFFERENCES": True}}},
        {"market": "KRW-USDT", "korean_name": "테더", "market_event": {"warning": False, "caution": {}}},
        {"market": "KRW-HALT", "korean_name": "정지코인", "market_event": {"warning": False, "caution": {}}},
        {"market": "KRW-THIN", "korean_name": "저유동코인", "market_event": {"warning": False, "caution": {}}},
        {"market": "BTC-ETH", "korean_name": "비원화", "market_event": {"warning": False, "caution": {}}},
    ] + [
        {"market": f"KRW-C{i:02d}", "korean_name": f"코인{i}", "market_event": {"warning": False, "caution": {}}}
        for i in range(40)
    ]

    tickers = [
        {"market": "KRW-WARN", "trade_price": 1000, "opening_price": 990, "high_price": 1020, "low_price": 980, "acc_trade_volume": 1e6, "acc_trade_volume_24h": 2e6, "acc_trade_price_24h": 5e9, "trade_timestamp": fresh_ms},
        {"market": "KRW-CAUT", "trade_price": 1000, "opening_price": 990, "high_price": 1020, "low_price": 980, "acc_trade_volume": 1e6, "acc_trade_volume_24h": 2e6, "acc_trade_price_24h": 5e9, "trade_timestamp": fresh_ms},
        {"market": "KRW-USDT", "trade_price": 1358, "opening_price": 1357, "high_price": 1360, "low_price": 1355, "acc_trade_volume": 1e7, "acc_trade_volume_24h": 2e7, "acc_trade_price_24h": 2e11, "trade_timestamp": fresh_ms},
        {"market": "KRW-HALT", "trade_price": 1000, "opening_price": 1000, "high_price": 1000, "low_price": 1000, "acc_trade_volume": 10, "acc_trade_volume_24h": 10, "acc_trade_price_24h": 5e9, "trade_timestamp": stale_ms},
        {"market": "KRW-THIN", "trade_price": 1000, "opening_price": 990, "high_price": 1020, "low_price": 980, "acc_trade_volume": 1e5, "acc_trade_volume_24h": 2e5, "acc_trade_price_24h": 2e8, "trade_timestamp": fresh_ms},
    ] + [
        {"market": f"KRW-C{i:02d}", "trade_price": 1000 + i, "opening_price": 1000, "high_price": 1050, "low_price": 990, "acc_trade_volume": 1e6, "acc_trade_volume_24h": 2e6, "acc_trade_price_24h": MIN_KRW_TURNOVER_24H * (1.5 + i * 0.1), "trade_timestamp": fresh_ms}
        for i in range(40)
    ]

    class FakeSession:
        def get(self, url, params=None, timeout=15):
            if url.endswith("/market/all"):
                assert params == {"isDetails": "true"}
                return FakeResp(mkt_all)
            return FakeResp(tickers)

    eligible, stats = upbit.UpbitPublicAPI(delay_seconds=0, session=FakeSession()).get_krw_universe()
    assert stats["krw_total"] == 45
    assert stats["warning_excluded"] == 1 and stats["warning_tickers"] == ["KRW-WARN"]
    assert stats["caution_excluded"] == 2 and set(stats["caution_tickers"]) == {"KRW-CAUT", "KRW-USDT"}
    assert stats["halted_excluded"] == 1
    assert stats["low_liquidity_excluded"] == 1
    # Must exceed legacy 30-coin hard cap!
    assert len(eligible) == 40
    assert stats["safety_passed"] == 41


def test_btc_regime_filter_and_swing_volatility_cap_and_dual_setups():
    btc_bull = _make_btc_frame("breakout")
    btc_range = _make_btc_frame("range")
    btc_weak = _make_btc_frame("weak")
    btc_crash = _make_btc_frame("crash")

    r_bull, ok_bull, _, _ = evaluate_btc_swing_regime(btc_bull)
    r_range, ok_range, _, meta_range = evaluate_btc_swing_regime(btc_range)
    r_weak, ok_weak, _, _ = evaluate_btc_swing_regime(btc_weak)
    r_crash, ok_crash, _, _ = evaluate_btc_swing_regime(btc_crash)

    assert r_bull == "breakout" and ok_bull is True
    # Range allows swing scan even when BTC dips slightly below MA20!
    assert r_range == "range" and ok_range is True and meta_range["btc_above_ma20"] is False
    # Weak & Crash strictly blocked!
    assert r_weak == "weak" and ok_weak is False
    assert r_crash == "crash" and ok_crash is False

    # 1. Clean pullback coin with 1.35x volume (previously blocked by 1.5x!) passes in range & bull, blocked in weak/crash
    pb_coin = _make_clean_pullback_coin(vol_mult=1.35)
    cand_range = upbit.find_candidate(
        "KRW-SOL", "솔라나", pb_coin, False, turnover_24h=5e9,
        strategy_mode="swing", regime=r_range, btc_allowed=ok_range, check_hist_liquidity=True,
    )
    assert cand_range is not None
    assert cand_range["setup_type"] == "눌림반등"
    # Stop loss capped <= 10% (prevents Astra 25-42% stop rejections!)
    assert (1.0 - cand_range["stop_price"] / cand_range["current_price"]) <= 0.1001

    drop_crash: dict = {}
    assert upbit.find_candidate(
        "KRW-SOL", "솔라나", pb_coin, False, turnover_24h=5e9,
        strategy_mode="swing", regime=r_crash, btc_allowed=ok_crash, drop_reason_out=drop_crash,
    ) is None
    assert drop_crash["code"] == "btc_block"

    # 2. 20-day Breakout coin passes even when MA20 < MA60 (post-downtrend recovery!)
    bo_coin = _make_breakout_coin()
    cand_bo = upbit.find_candidate(
        "KRW-AVAX", "아발란체", bo_coin, False, turnover_24h=3e9,
        strategy_mode="swing", regime=r_range, btc_allowed=ok_range, check_hist_liquidity=True,
    )
    assert cand_bo is not None and cand_bo["setup_type"] == "20일돌파"

    # 3. Hyper-volatile pump trap (ATR > 7.5%) blocked pre-Astra with `volatility_cap`
    pump_coin = _make_clean_pullback_coin(high_atr=True, vol_mult=2.0)
    drop_vol: dict = {}
    assert upbit.find_candidate(
        "KRW-PUMP", "급등알트", pump_coin, True, turnover_24h=8e9,
        strategy_mode="swing", regime=r_bull, btc_allowed=ok_bull, drop_reason_out=drop_vol,
    ) is None
    assert drop_vol["code"] == "volatility_cap"


def test_daily_cache_reuses_bars_and_detects_meaningful_intraday_breakout(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setattr(upbit, "evaluate_trade_candidate_sync", _mock_approve)

    now = datetime.now(KST)
    now_ts = now.timestamp()
    trade_day_str = lab.session_day("UPBIT", now).strftime("%Y%m%d")
    prev_candle_str = (lab.session_day("UPBIT", now) - timedelta(days=1)).isoformat()

    btc_df = _make_btc_frame("range", end_day=prev_candle_str)
    # Coin A: flat on confirmed bar, but breaks out live today via intraday ticker!
    coin_a_confirmed = _make_breakout_coin(end_day=prev_candle_str, base_price=5000.0)
    # Neutralize last confirmed bar so it does NOT trigger on confirmed bar alone
    coin_a_confirmed.iloc[-1, coin_a_confirmed.columns.get_loc("close")] = 5000.0
    coin_a_confirmed.iloc[-1, coin_a_confirmed.columns.get_loc("open")] = 5005.0
    coin_a_confirmed.iloc[-1, coin_a_confirmed.columns.get_loc("high")] = 5020.0
    coin_a_confirmed.iloc[-1, coin_a_confirmed.columns.get_loc("low")] = 4980.0
    coin_a_confirmed.iloc[-1, coin_a_confirmed.columns.get_loc("volume")] = 200_000.0

    # Coin B: wide spread (>0.30%) -> caught at Stage 6 quote_check!
    coin_b_confirmed = _make_clean_pullback_coin(end_day=prev_candle_str, base_price=10_000.0)

    daily_calls: list[str] = []
    live_coin_a_price = 5240.0  # +4.8% breakout above 20d high (5050)!

    class MockUpbitAPI:
        def get_krw_universe(self, *, min_turnover_24h=MIN_KRW_TURNOVER_24H):
            tmap = {
                "KRW-BTC": {"ticker": "KRW-BTC", "name": "비트코인", "turnover_24h": 5e11, "open": 63_900_000, "high": 64_500_000, "low": 63_500_000, "price": 64_100_000, "volume_day": 1000, "caution_flags": []},
                "KRW-AAA": {"ticker": "KRW-AAA", "name": "돌파코인", "turnover_24h": 4e9, "open": 5000.0, "high": 5260.0, "low": 4990.0, "price": live_coin_a_price, "volume_day": 300_000.0, "caution_flags": []},
                "KRW-BBB": {"ticker": "KRW-BBB", "name": "스프레드넓음", "turnover_24h": 3e9, "open": 9950.0, "high": 10050.0, "low": 9900.0, "price": 9980.0, "volume_day": 50_000.0, "caution_flags": []},
            }
            return list(tmap.values()), {
                "krw_total": 10,
                "safety_passed": 8,
                "warning_excluded": 1,
                "warning_tickers": ["KRW-WARN"],
                "caution_excluded": 1,
                "caution_tickers": ["KRW-CAUT"],
                "halted_excluded": 0,
                "low_liquidity_excluded": 5,
                "eligible_count": 3,
                "ticker_map": tmap,
                "excluded_samples": {"warning": [{"ticker": "KRW-WARN", "name": "유의", "reason": "투자유의"}]},
            }

        def get_daily_ohlcv(self, ticker, count=120):
            daily_calls.append(ticker)
            if ticker == "KRW-BTC":
                return btc_df
            if ticker == "KRW-AAA":
                return coin_a_confirmed
            return coin_b_confirmed

        def get_orderbook_spreads(self, tickers):
            return {"KRW-AAA": 0.08, "KRW-BBB": 0.85}  # BBB exceeds 0.30% cap!

        def _get_json(self, path, params=None):
            if path == "ticker":
                return [
                    {"market": "KRW-AAA", "trade_price": live_coin_a_price, "trade_timestamp": int(now_ts * 1000) - 2000},
                    {"market": "KRW-BBB", "trade_price": 9980.0, "trade_timestamp": int(now_ts * 1000) - 2000},
                ]
            if path == "orderbook":
                return [
                    {"market": "KRW-AAA", "timestamp": int(now_ts * 1000) - 1000, "orderbook_units": [{"bid_price": 5235.0, "ask_price": 5240.0, "ask_size": 10000.0}]}
                ]
            return []

    monkeypatch.setattr(upbit, "UpbitPublicAPI", MockUpbitAPI)
    path = tmp_path / "upbit_paper.json"

    # First scan: fetches daily bars ONCE, catches KRW-AAA via intraday forming bar, drops KRW-BBB for wide spread, fills KRW-AAA!
    acc1 = upbit.run_daily_update(data_path=path, as_of=now, strategy_mode="swing", force_rescan=True)
    assert "KRW-AAA" in acc1["holdings"]
    assert "KRW-BBB" not in acc1["holdings"]
    assert daily_calls.count("KRW-AAA") == 1 and daily_calls.count("KRW-BBB") == 1

    fs1 = acc1["session"]["funnel_stages"]
    assert fs1["krw_total"] == 10
    assert fs1["safety_passed"] == 8
    assert fs1["technical_intraday"] == 1
    assert fs1["drops"]["wide_spread"] == 1
    assert fs1["ai_reviewed"] == 1 and fs1["ai_approved"] == 1 and fs1["filled"] == 1
    assert fs1["cache_misses"] == 2 and fs1["cache_hits"] == 0

    # UI snapshot & 9-stage funnel table must render cleanly without "미확인"
    snap = ui_v2.scan_snapshot("UPBIT", acc1)
    assert snap["scanned"] == "10"
    assert snap["intraday"] == "1"
    rows = build_funnel_stage_rows(fs1)
    assert len(rows) == 9
    assert "원화 10→안전 8" in acc1["session"]["scan_note"]

    # Second scan 5 minutes later: daily candles MUST come 100% from cache (0 new get_daily_ohlcv calls for AAA/BBB!)
    daily_calls.clear()
    acc2 = upbit.run_daily_update(
        data_path=path,
        as_of=now + timedelta(minutes=5),
        strategy_mode="swing",
        force_rescan=True,
    )
    assert "KRW-AAA" not in daily_calls and "KRW-BBB" not in daily_calls
    assert acc2["session"]["funnel_stages"]["cache_hits"] == 2
    assert acc2["session"]["funnel_stages"]["cache_misses"] == 0

    # SQLite candidates must have recorded wide_spread & warning_excluded cleanly
    cands_db = lab.fetch_candidate_events("UPBIT", day=trade_day_str)
    statuses = {r["status"] for r in cands_db}
    assert {"wide_spread", "warning_excluded"}.issubset(statuses)


def test_rereview_gating_and_no_fill_and_rejection_recorded_in_funnel(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    path = tmp_path / "upbit_recheck.json"

    now_ts = time.time()
    monkeypatch.setattr(time, "time", lambda: now_ts)

    class FakeQuote:
        def _get_json(self, path_ep, params=None):
            return [{"market": "KRW-ETH", "timestamp": int(now_ts * 1000) - 1000, "orderbook_units": [{"bid_price": 4_000_000, "ask_price": 4_001_000, "ask_size": 10.0}]}]

    df_cand = pd.DataFrame([{"ticker": "KRW-ETH", "name": "이더리움", "current_price": 4_000_000.0, "stop_price": 3_750_000.0, "target_price": 4_500_000.0, "turnover_24h": 1e11}])
    base_funnel = {
        "krw_total": 310, "safety_passed": 300, "liquidity_passed": 90, "btc_passed": 90,
        "technical_passed": 1, "technical_confirmed": 1, "technical_intraday": 0, "intraday_changed": 2,
        "quote_passed": 1, "ai_reviewed": 0, "ai_approved": 0, "risk_passed": 0, "filled": 0,
        "btc": {"regime": "range", "allowed": True, "reason": "ok"}, "drops": {},
    }

    # 1st attempt: Astra rejects -> recorded in ai_rejected & buy_checks
    a1 = upbit.update_account(
        "20270102", df_cand, {}, path, ai_evaluator=_mock_reject,
        regime="range", quote_source=FakeQuote(), funnel_state=base_funnel,
    )
    assert a1["session"]["funnel_stages"]["ai_reviewed"] == 1
    assert a1["session"]["funnel_stages"]["drops"]["ai_rejected"] == 1

    # 2nd attempt 5 minutes later at same price -> blocked by rereview_wait (0 extra Astra calls!)
    calls = []
    a2 = upbit.update_account(
        "20270102", df_cand, {}, path, ai_evaluator=lambda **kw: calls.append(1) or _mock_approve(**kw),
        force_rescan=True, regime="range", quote_source=FakeQuote(), funnel_state=base_funnel,
    )
    assert calls == []
    assert a2["session"]["funnel_stages"]["drops"]["rereview_wait"] == 1
    assert a2["session"]["funnel_stages"]["ai_reviewed"] == 0
