"""Isolated verification suite for expanded US universe, bull/bear/range routing, and inverse ETF risk controls."""

from __future__ import annotations

import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ai_decider import AIDecision
import swing_lab as lab
import swing_review as review
import us_paper_trader as us
from us_universe import (
    INVERSE_ETF_TICKERS,
    LEVERAGED_BULL_ETF_TICKERS,
    LEVERAGE_RISK_PROFILES,
    LONG_ETF_TICKERS,
    MAX_INVERSE_TOTAL_HOLDINGS,
    SINGLE_STOCK_ETF_TICKERS,
    SINGLE_STOCK_RISK_PROFILES,
    US_EXPANDED_UNIVERSE,
    US_INSTRUMENTS,
    US_INTRADAY_SCREEN_LIMIT,
    check_instrument_tradability,
    check_inverse_exposure_limits,
    check_position_exposure_limits,
    classify_us_market_regime,
    get_instrument_meta,
    get_risk_profile,
    is_allowed_in_regime,
    select_intraday_screen_tickers,
    simulate_inverse_daily_reset,
)

NY_TZ = ZoneInfo("America/New_York")


def _make_bull_pullback_frame(
    end_day: str = "2026-12-31",
    *,
    base_price: float = 120.0,
    volume: float = 1_500_000.0,
    periods: int = 80,
) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_day, periods=periods)
    closes = np.linspace(base_price * 0.72, base_price, periods)
    closes[-5] = base_price * 0.99
    closes[-4] = base_price * 0.96
    closes[-3] = base_price * 0.935
    closes[-2] = base_price * 0.92
    closes[-1] = base_price * 0.955
    opens = closes * 0.996
    opens[-4] = base_price * 0.985
    opens[-3] = base_price * 0.96
    opens[-2] = base_price * 0.935
    opens[-1] = base_price * 0.93
    highs = np.maximum(opens, closes) * 1.012
    lows = np.minimum(opens, closes) * 0.988
    lows[-2] = base_price * 0.905
    vols = np.full(periods, volume)
    vols[-1] = volume * 1.75
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )


def _make_inverse_uptrend_frame(
    end_day: str = "2026-12-31",
    *,
    base_price: float = 40.0,
    volume: float = 2_000_000.0,
    surge_volume_mult: float = 1.6,
    falling_last_bar: bool = False,
    periods: int = 60,
) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_day, periods=periods)
    # Typical inverse ETF: declined earlier, now breaking upward above MA10 & MA20
    closes = np.concatenate(
        [
            np.linspace(base_price * 1.15, base_price * 0.88, periods - 15),
            np.linspace(base_price * 0.89, base_price * 0.99, 14),
            np.array([base_price * (0.94 if falling_last_bar else 1.02)]),
        ]
    )
    opens = closes * 0.994
    if falling_last_bar:
        opens[-1] = base_price * 1.01
    else:
        opens[-1] = base_price * 0.995
    highs = np.maximum(opens, closes) * 1.015
    lows = np.minimum(opens, closes) * 0.985
    vols = np.full(periods, volume)
    vols[-1] = volume * surge_volume_mult
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )


def _make_spy_regime_frame(kind: str, end_day: str = "2026-12-31", periods: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_day, periods=periods)
    if kind == "breakout":
        closes = np.linspace(500.0, 560.0, periods)
        closes[-20:] = np.linspace(535.0, 575.0, 20)
    elif kind == "pullback":
        closes = np.linspace(500.0, 550.0, periods)
        closes[-5:] = [548.0, 546.0, 544.0, 545.0, 547.0]
    elif kind == "weak":
        closes = np.concatenate([np.linspace(560.0, 565.0, periods - 25), np.linspace(562.0, 515.0, 25)])
    elif kind == "crash":
        closes = np.linspace(550.0, 555.0, periods)
        closes[-1] = 525.0  # -5.4% 1-day drop -> crash
    elif kind == "range_down":
        closes = np.full(periods, 540.0)
        closes[-10:] = [545.0, 544.0, 543.0, 542.0, 541.0, 540.0, 539.0, 537.0, 535.0, 532.0]
    elif kind == "range_flat":
        closes = np.full(periods, 543.0)
        closes[-20:] = [540.0, 541.0, 539.5, 540.5, 540.0] * 4
        closes[-1] = 540.6  # Above ma20 (~540.2) while ma20 < ma50 (~541.9) -> neutral range
    else:
        raise ValueError(kind)
    opens = closes * 0.999
    highs = np.maximum(opens, closes) * 1.004
    lows = np.minimum(opens, closes) * 0.996
    vols = np.full(periods, 45_000_000.0)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )


def _mock_approve(**kw):
    v = dict(status="ok", approved=True, score=86)
    return AIDecision(True, 86, "mock-approve", "mock-astra", False, dict(gpt_primary=v, gpt_shadow=v))


def test_expanded_universe_catalog_integrity_and_metadata():
    tickers = [t for t, _ in US_EXPANDED_UNIVERSE]
    assert len(tickers) == len(set(tickers)) == len(US_INSTRUMENTS)
    assert len(US_EXPANDED_UNIVERSE) >= 145
    assert us.US_UNIVERSE == US_EXPANDED_UNIVERSE

    # Confirm legacy stocks, Nasdaq-100 additions, sector ETFs, and 1x/2x/3x inverse ETFs exist
    for sym in ("NVDA", "TSLA", "PLTR", "ASML", "ARM", "APP", "MELI", "SPY", "QQQ", "DIA", "IWM", "TLT", "GLD"):
        assert sym in set(tickers)
    for inv_sym, expected_lev, expected_idx in (
        ("SH", -1, "SP500"),
        ("SDS", -2, "SP500"),
        ("SPXU", -3, "SP500"),
        ("SPXS", -3, "SP500"),
        ("PSQ", -1, "NDX100"),
        ("QID", -2, "NDX100"),
        ("SQQQ", -3, "NDX100"),
        ("DOG", -1, "DOW30"),
        ("DXD", -2, "DOW30"),
        ("SDOW", -3, "DOW30"),
        ("RWM", -1, "RUSSELL2000"),
        ("TWM", -2, "RUSSELL2000"),
        ("SRTY", -3, "RUSSELL2000"),
        ("TZA", -3, "RUSSELL2000"),
        ("SOXS", -3, "SEMI"),
    ):
        assert inv_sym in INVERSE_ETF_TICKERS
        meta = get_instrument_meta(inv_sym)
        assert meta.asset_type == "inverse_etf"
        assert meta.leverage == expected_lev
        assert meta.underlying_index == expected_idx
        assert meta.risk_group.startswith("INV_")
    assert len(LONG_ETF_TICKERS) == 19
    assert len(LEVERAGED_BULL_ETF_TICKERS) == 13
    assert len(INVERSE_ETF_TICKERS) == 17
    assert len(US_EXPANDED_UNIVERSE) == 166
    # Verify APPS + all newly requested leveraged/inverse ETFs (and zero fabricated 3x MSTR tickers)
    assert get_instrument_meta("APPS").asset_type == "stock"
    for sym, lev, idx, ss, base in (
        ("NVDU", 2, "STOCK_NVDA", True, "NVDA"),
        ("AAPU", 2, "STOCK_AAPL", True, "AAPL"),
        ("MSFU", 2, "STOCK_MSFT", True, "MSFT"),
        ("AMZU", 2, "STOCK_AMZN", True, "AMZN"),
        ("GGLL", 2, "STOCK_GOOGL", True, "GOOGL"),
        ("METU", 2, "STOCK_META", True, "META"),
        ("TSLL", 2, "STOCK_TSLA", True, "TSLA"),
        ("QLD", 2, "NDX100", False, ""),
        ("TQQQ", 3, "NDX100", False, ""),
        ("USD", 2, "SEMI", False, ""),
        ("SOXL", 3, "SEMI", False, ""),
        ("SSG", -2, "SEMI", False, ""),
        ("MSTU", 2, "STOCK_MSTR", True, "MSTR"),
        ("MSTX", 2, "STOCK_MSTR", True, "MSTR"),
        ("MSTZ", -2, "STOCK_MSTR", True, "MSTR"),
    ):
        meta = get_instrument_meta(sym)
        assert meta.leverage == lev
        assert meta.underlying_index == idx
        assert meta.single_stock is ss
        assert meta.underlying_symbol == base
    # Confirm no synthetic 3x MSTR tickers exist in catalog
    assert not any(i.underlying_symbol == "MSTR" and abs(i.leverage) == 3 for i in US_INSTRUMENTS)


def test_liquidity_and_tradability_gate_excludes_thin_or_halted_products():
    # DXD-like low dollar volume ($7.1M/day, 190K shares) -> rejected
    thin_dxd = _make_inverse_uptrend_frame(base_price=37.0, volume=190_000.0)
    ok_dxd, reason_dxd, _ = check_instrument_tradability("DXD", thin_dxd)
    assert ok_dxd is False and "저유동성" in reason_dxd

    # TWM-like low dollar volume ($11.8M/day) -> rejected
    thin_twm = _make_inverse_uptrend_frame(base_price=25.6, volume=450_000.0)
    ok_twm, reason_twm, _ = check_instrument_tradability("TWM", thin_twm)
    assert ok_twm is False and "저유동성" in reason_twm

    # Halted / zero volume recent bar -> rejected
    halted = _make_inverse_uptrend_frame(base_price=50.0, volume=2_000_000.0)
    halted.iloc[-1, halted.columns.get_loc("volume")] = 0.0
    ok_halt, reason_halt, _ = check_instrument_tradability("SQQQ", halted)
    assert ok_halt is False and "거래량 0" in reason_halt

    # Liquid SQQQ ($120M/day, 2M shares) -> accepted
    liquid_sqqq = _make_inverse_uptrend_frame(base_price=60.0, volume=2_000_000.0)
    ok_sqqq, _, metrics = check_instrument_tradability("SQQQ", liquid_sqqq)
    assert ok_sqqq is True and metrics["avg20_dollar_vol"] > 100_000_000.0


def test_regime_routing_bull_bear_crash_and_range():
    spy_bull = _make_spy_regime_frame("breakout")
    spy_weak = _make_spy_regime_frame("weak")
    spy_crash = _make_spy_regime_frame("crash")
    spy_range_down = _make_spy_regime_frame("range_down")
    spy_range_flat = _make_spy_regime_frame("range_flat")

    r_bull, m_bull = classify_us_market_regime(spy_bull)
    r_weak, m_weak = classify_us_market_regime(spy_weak)
    r_crash, m_crash = classify_us_market_regime(spy_crash)
    r_rdown, m_rdown = classify_us_market_regime(spy_range_down)
    r_rflat, m_rflat = classify_us_market_regime(spy_range_flat)

    assert r_bull == "breakout"
    assert r_weak == "weak"
    assert r_crash == "crash"
    assert r_rdown == "range" and m_rdown["spy_below_ma20"] is True
    assert r_rflat == "range" and m_rflat["spy_below_ma20"] is False

    # Bull market: stocks & long ETFs allowed; ALL inverse ETFs blocked
    assert is_allowed_in_regime("NVDA", r_bull, spy_meta=m_bull)[0] is True
    assert is_allowed_in_regime("QQQ", r_bull, spy_meta=m_bull)[0] is True
    assert is_allowed_in_regime("SH", r_bull, spy_meta=m_bull)[0] is False
    assert is_allowed_in_regime("SQQQ", r_bull, spy_meta=m_bull)[0] is False

    # Weak market: normal stocks blocked, defensive ETF (TLT/GLD) & inverse ETFs allowed
    assert is_allowed_in_regime("NVDA", r_weak, spy_meta=m_weak)[0] is False
    assert is_allowed_in_regime("TLT", r_weak, spy_meta=m_weak)[0] is True
    assert is_allowed_in_regime("SH", r_weak, spy_meta=m_weak)[0] is True
    assert is_allowed_in_regime("SDS", r_weak, spy_meta=m_weak)[0] is True
    assert is_allowed_in_regime("SQQQ", r_weak, spy_meta=m_weak)[0] is True

    # Crash market: normal equities & defensive longs blocked; inverse ETFs allowed
    assert is_allowed_in_regime("NVDA", r_crash, spy_meta=m_crash)[0] is False
    assert is_allowed_in_regime("TLT", r_crash, spy_meta=m_crash)[0] is False
    assert is_allowed_in_regime("SQQQ", r_crash, spy_meta=m_crash)[0] is True

    # Range market: 2x/3x inverse ALWAYS blocked (volatility drag!); 1x inverse only when SPY < MA20 & 5d <= -1%
    assert is_allowed_in_regime("SDS", r_rdown, spy_meta=m_rdown)[0] is False
    assert is_allowed_in_regime("SQQQ", r_rdown, spy_meta=m_rdown)[0] is False
    assert is_allowed_in_regime("SH", r_rdown, spy_meta=m_rdown)[0] is True
    assert is_allowed_in_regime("SH", r_rflat, spy_meta=m_rflat)[0] is False


def test_inverse_candidates_require_technical_and_volume_confirmation_never_news_alone():
    spy_weak = _make_spy_regime_frame("weak")
    spy_bull = _make_spy_regime_frame("breakout")

    # 1. Valid inverse uptrend + volume surge in weak market -> passes with full metadata & leverage brackets
    sqqq_good = _make_inverse_uptrend_frame(base_price=60.0, volume=2_500_000.0, surge_volume_mult=1.6)
    drop_good: dict = {}
    cand = us.find_candidate("SQQQ", "나스닥100 3배 인버스(SQQQ)", sqqq_good, False, spy_frame=spy_weak, drop_reason_out=drop_good)
    assert cand is not None
    assert cand["asset_type"] == "inverse_etf"
    assert cand["leverage"] == -3
    assert cand["underlying_index"] == "NDX100"
    assert cand["max_hold_days"] == 3
    assert cand["market_regime"] == "weak"
    # Leverage -3x hard stop cap <= 8%
    stop_pct = (1.0 - cand["stop_price"] / cand["current_price"])
    assert stop_pct <= LEVERAGE_RISK_PROFILES[-3].max_stop_pct + 1e-4

    # 2. Same SQQQ in bull market -> blocked by regime
    drop_bull: dict = {}
    assert us.find_candidate("SQQQ", "SQQQ", sqqq_good, True, spy_frame=spy_bull, drop_reason_out=drop_bull) is None
    assert drop_bull["code"] == "regime_block"

    # 3. Weak market alone WITHOUT volume confirmation -> REJECTED (never enters on bear news alone!)
    sqqq_low_vol = _make_inverse_uptrend_frame(base_price=60.0, volume=2_500_000.0, surge_volume_mult=0.8)
    drop_vol: dict = {}
    assert us.find_candidate("SQQQ", "SQQQ", sqqq_low_vol, False, spy_frame=spy_weak, drop_reason_out=drop_vol) is None
    assert drop_vol["code"] == "tech_miss" and "거래량" in drop_vol["reason"]

    # 4. Weak market alone with falling candle -> REJECTED
    sqqq_falling = _make_inverse_uptrend_frame(base_price=60.0, volume=2_500_000.0, falling_last_bar=True)
    drop_mom: dict = {}
    assert us.find_candidate("SQQQ", "SQQQ", sqqq_falling, False, spy_frame=spy_weak, drop_reason_out=drop_mom) is None
    assert drop_mom["code"] == "tech_miss"


def test_leverage_scaled_sizing_and_crash_ranking_in_swing_lab():
    acc = us.new_account()
    # Crash regime: normal 1x stock gets 0 allowance; inverse ETFs get strictly leverage-scaled caps
    assert lab.allowance(acc, "US", "20261231", "NVDA", 100.0, 92.0, 2000.0, "crash", "NVDA", leverage=1) == 0
    s_1x = lab.allowance(acc, "US", "20261231", "SH", 40.0, 38.5, 2000.0, "crash", "INV_SP500", leverage=-1)
    s_2x = lab.allowance(acc, "US", "20261231", "SDS", 40.0, 38.0, 2000.0, "crash", "INV_SP500", leverage=-2)
    s_3x = lab.allowance(acc, "US", "20261231", "SPXU", 40.0, 37.5, 2000.0, "crash", "INV_SP500", leverage=-3)
    assert 0 < s_3x < s_2x < s_1x
    assert s_1x <= 10_000.0 * 0.12 + 1e-6
    assert s_2x <= 10_000.0 * 0.07 + 1e-6
    assert s_3x <= 10_000.0 * 0.045 + 1e-6

    # Bull market -> inverse gets 0; Range market -> 2x/3x get 0, 1x allowed with 0.65x scale
    assert lab.allowance(acc, "US", "20261231", "SQQQ", 40.0, 37.5, 2000.0, "breakout", "INV_NDX100", leverage=-3) == 0
    assert lab.allowance(acc, "US", "20261231", "SQQQ", 40.0, 37.5, 2000.0, "range", "INV_NDX100", leverage=-3) == 0
    assert lab.allowance(acc, "US", "20261231", "SH", 40.0, 38.5, 2000.0, "range", "INV_SP500", leverage=-1) > 0

    # lab.rank in crash drops normal stock NVDA and retains valid inverse ETF SQQQ
    cands = pd.DataFrame(
        [
            {"ticker": "NVDA", "asset_type": "stock", "leverage": 1},
            {"ticker": "SQQQ", "asset_type": "inverse_etf", "leverage": -3},
        ]
    )
    frames = {
        "NVDA": _make_bull_pullback_frame(),
        "SQQQ": _make_inverse_uptrend_frame(),
    }
    ranked_crash = lab.rank(cands, frames, "crash")
    assert list(ranked_crash["ticker"]) == ["SQQQ"]
    ranked_bull = lab.rank(cands, frames, "breakout")
    assert "SQQQ" not in list(ranked_bull["ticker"])


def test_duplicate_index_exposure_caps_and_mandatory_inverse_exits(tmp_path):
    path = tmp_path / "us_inv.json"
    # 1. Holding SQQQ (-3x NDX100) must block QID (-2x NDX100) and opposing QQQ (+1x NDX100),
    #    while allowing SH (-1x SP500), then blocking a 3rd inverse DOG (-1x DOW30)
    cands = pd.DataFrame(
        [
            {"ticker": "SQQQ", "name": "SQQQ", "current_price": 50.0, "stop_price": 46.5, "target_price": 57.0, "dollar_volume": 2e9},
            {"ticker": "QID", "name": "QID", "current_price": 40.0, "stop_price": 37.6, "target_price": 45.0, "dollar_volume": 1.5e9},
            {"ticker": "QQQ", "name": "QQQ", "current_price": 500.0, "stop_price": 470.0, "target_price": 550.0, "dollar_volume": 1.4e9},
            {"ticker": "SH", "name": "SH", "current_price": 40.0, "stop_price": 38.4, "target_price": 43.0, "dollar_volume": 1.2e9},
            {"ticker": "DOG", "name": "DOG", "current_price": 30.0, "stop_price": 28.8, "target_price": 32.5, "dollar_volume": 1.0e9},
        ]
    )
    a1 = us.update_account("20261215", cands, {}, data_path=path, ai_evaluator=_mock_approve)
    assert set(a1["holdings"].keys()) == {"SQQQ", "SH"}
    # Leverage cap check: SQQQ (-3x) position value <= 4.5% of $10,000 ($450); SH (-1x) <= 12% ($1,200)
    assert a1["holdings"]["SQQQ"]["shares"] * 50.0 <= 450.0
    assert a1["holdings"]["SH"]["shares"] * 40.0 <= 1200.0
    assert a1["holdings"]["SQQQ"]["asset_type"] == "inverse_etf"
    assert a1["holdings"]["SQQQ"]["leverage"] == -3
    assert a1["holdings"]["SQQQ"]["underlying_index"] == "NDX100"

    # Verify exposure_limit drop events were saved into SQLite candidates table
    ev = lab.fetch_candidate_events("US", day="20261215")
    blocked_tickers = {row["ticker"] for row in ev if row["status"] == "exposure_limit"}
    assert {"QID", "QQQ", "DOG"}.issubset(blocked_tickers)

    # Verify votes.input_json recorded asset_type, leverage, and underlying_index
    decisions = lab.fetch_traceable_decisions("US", limit=10)
    sqqq_dec = next(d for d in decisions if d["ticker"] == "SQQQ")
    assert sqqq_dec["input_snapshot"]["asset_type"] == "inverse_etf"
    assert sqqq_dec["input_snapshot"]["leverage"] == -3
    assert sqqq_dec["input_snapshot"]["underlying_index"] == "NDX100"

    # 2. Max holding period exit: after 3 trading days (20261215 -> 20261218), SQQQ (-3x, max 3d) MUST force-exit,
    #    while SH (-1x, max 7d) remains held!
    a2 = us.update_account(
        "20261218",
        pd.DataFrame(),
        {
            "SQQQ": {"open": 51.0, "high": 52.0, "low": 50.0, "close": 51.5},
            "SH": {"open": 40.5, "high": 41.0, "low": 40.0, "close": 40.6},
        },
        data_path=path,
        ai_evaluator=_mock_approve,
    )
    assert "SQQQ" not in a2["holdings"]
    assert "SH" in a2["holdings"]
    assert "만기 청산" in str(a2["closed_trades"][-1].get("detail_reason", ""))
    assert a2["closed_trades"][-1]["leverage"] == -3

    # 3. Regime reversal exit: switching to bull regime ("breakout") MUST close SH immediately
    a2["session"] = {"regime": "breakout"}
    us._save_account(a2, path)
    a3 = us.update_account(
        "20261221",
        pd.DataFrame(),
        {"SH": {"open": 40.0, "high": 40.2, "low": 39.5, "close": 39.8}},
        data_path=path,
        ai_evaluator=_mock_approve,
    )
    assert "SH" not in a3["holdings"]
    assert "상승장" in str(a3["closed_trades"][-1].get("detail_reason", ""))


def test_leveraged_inverse_target_hit_takes_full_profit_no_decay_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(us, "evaluate_gpt_exit_candidate_sync", _mock_approve)
    path = tmp_path / "us_full_tp.json"
    cands = pd.DataFrame(
        [{"ticker": "SDS", "name": "SDS", "current_price": 40.0, "stop_price": 37.8, "target_price": 44.0, "dollar_volume": 2e9}]
    )
    a1 = us.update_account("20261215", cands, {}, data_path=path, ai_evaluator=_mock_approve, enable_partial_tp=True)
    assert a1["holdings"]["SDS"]["shares"] >= 10

    # Target hit on -2x inverse with enable_partial_tp=True MUST close 100% (no 50% runner left exposed to daily decay)
    a2 = us.update_account(
        "20261216",
        pd.DataFrame(),
        {"SDS": {"open": 43.5, "high": 44.8, "low": 43.0, "close": 44.2}},
        data_path=path,
        ai_evaluator=_mock_approve,
        enable_partial_tp=True,
    )
    assert "SDS" not in a2["holdings"]
    assert a2["closed_trades"][-1]["reason"] == "목표익절"


def test_run_daily_update_end_to_end_bear_regime_routes_to_inverse_etf(tmp_path, monkeypatch):
    monkeypatch.setattr(us, "evaluate_trade_candidate_sync", _mock_approve)
    monkeypatch.setattr(us, "evaluate_gpt_exit_candidate_sync", _mock_approve)
    path = tmp_path / "us_bear_e2e.json"
    spy_weak = _make_spy_regime_frame("weak", end_day="2026-12-31")
    nvda_bull = _make_bull_pullback_frame(end_day="2026-12-31")
    sqqq_up = _make_inverse_uptrend_frame(end_day="2026-12-31", base_price=50.0, volume=2_500_000.0)
    dxd_thin = _make_inverse_uptrend_frame(end_day="2026-12-31", base_price=35.0, volume=180_000.0)

    def fake_download(ticker: str, period: str = "6mo") -> pd.DataFrame:
        if ticker == "SPY":
            return spy_weak
        if ticker == "NVDA":
            return nvda_bull
        if ticker == "SQQQ":
            return sqqq_up
        if ticker == "DXD":
            return dxd_thin
        raise RuntimeError("skip")

    api = us.USMarketDataAPI(downloader=fake_download)
    acc = us.run_daily_update(
        api=api,
        data_path=path,
        as_of=datetime(2026, 12, 31, 17, 0, tzinfo=NY_TZ),
    )
    # In weak bear regime: NVDA (1x equity) blocked, DXD (thin liquidity) blocked, SQQQ (-3x liquid inverse) entered!
    assert "NVDA" not in acc["holdings"]
    assert "DXD" not in acc["holdings"]
    assert "SQQQ" in acc["holdings"]
    assert acc["holdings"]["SQQQ"]["leverage"] == -3
    assert acc["holdings"]["SQQQ"]["shares"] * acc["holdings"]["SQQQ"]["buy_price"] <= us.INITIAL_CAPITAL * 0.045 + 1.0


def test_daily_reset_compounding_decay_and_cost_simulation():
    # High-volatility sideways chop (+3.5%, -3.5% alternating 10 days): index nearly flat, -3x suffers heavy decay
    chop_returns = [0.035, -0.035] * 5
    chop_3x = simulate_inverse_daily_reset(chop_returns, leverage=-3)
    chop_1x = simulate_inverse_daily_reset(chop_returns, leverage=-1)
    assert chop_3x["volatility_decay_pct"] < -3.0
    assert chop_3x["net_etf_return_pct"] < chop_1x["net_etf_return_pct"] < 0
    assert chop_3x["cost_drag_pct"] < 0

    # Sustained bear trend (-2% for 4 straight days): -3x compounds positively above naive linear even after costs
    bear_returns = [-0.02] * 4
    bear_3x = simulate_inverse_daily_reset(bear_returns, leverage=-3)
    assert bear_3x["index_return_pct"] < -7.5
    assert bear_3x["net_etf_return_pct"] > 22.0
    assert bear_3x["gross_etf_return_pct"] > bear_3x["naive_linear_pct"]


def test_intraday_screen_shortlist_bounded_and_prioritizes_holdings_and_inverses():
    frames: dict[str, pd.DataFrame] = {}
    for tk, _ in US_EXPANDED_UNIVERSE:
        if tk in {"DXD", "TWM"}:
            frames[tk] = _make_inverse_uptrend_frame(base_price=30.0, volume=100_000.0)  # low liquidity
        elif tk in INVERSE_ETF_TICKERS:
            frames[tk] = _make_inverse_uptrend_frame(base_price=50.0, volume=2_500_000.0)
        else:
            frames[tk] = _make_bull_pullback_frame(base_price=150.0, volume=2_000_000.0)

    holdings = {"NVDA": {"shares": 5}}
    # Weak market shortlist: must include held NVDA + all 13 liquid inverse ETFs, exclude DXD/TWM, stay <= limit
    weak_list = select_intraday_screen_tickers(
        frames, holdings, pd.DataFrame(), "weak", {"spy_below_ma20": True}, limit=US_INTRADAY_SCREEN_LIMIT
    )
    assert len(weak_list) <= US_INTRADAY_SCREEN_LIMIT
    assert weak_list[0] == "NVDA"
    assert "SQQQ" in weak_list and "SH" in weak_list and "SOXS" in weak_list
    assert "DXD" not in weak_list and "TWM" not in weak_list

    # Bull market shortlist: must stay <= limit and exclude ALL inverse ETFs
    bull_list = select_intraday_screen_tickers(
        frames, holdings, pd.DataFrame(), "breakout", {"spy_below_ma20": False}, limit=US_INTRADAY_SCREEN_LIMIT
    )
    assert len(bull_list) <= US_INTRADAY_SCREEN_LIMIT
    assert not any(tk in INVERSE_ETF_TICKERS for tk in bull_list)


def test_swing_review_replay_caps_inverse_hold_days_and_applies_extra_slippage():
    # 10-day frame where bar 3 is +5%, then bars 4..10 crash -20%
    dates = pd.bdate_range("2026-12-01", periods=15)
    closes = [40.0, 40.0, 41.0, 42.0, 42.5, 34.0, 33.0, 32.0, 31.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0]
    df = pd.DataFrame(
        {
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [2_000_000.0] * 15,
        },
        index=dates,
    )
    vote = {
        "day": dates[1].strftime("%Y%m%d"),
        "market": "US",
        "ticker": "SQQQ",
        "action": "BUY",
        "result": "approve",
        "price": 40.0,
        "stop": 36.0,
        "target": 50.0,
    }
    # For h=5, SQQQ (-3x) has max_hold_days=3, so replay exits on day 3 (42.5, positive!) BEFORE day 4 crash!
    res = review.replay(vote, df, 5)
    assert res is not None
    net, label, avail = res
    assert net > 0 and label == "승인 이익"
    assert avail == dates[4].strftime("%Y%m%d")


def test_kiwoom_bar_frame_accepts_minor_us_moc_close_and_rejects_corrupt_bars():
    from kiwoom_market import QuoteError, bar_frame

    # Real Kiwoom US usa20590 MOC prints (XOM +0.08% above intraday high, XLU -0.004% below intraday low)
    rows = [
        {"dt": "20261231", "open_pric": "163.59", "high_pric": "163.73", "low_pric": "162.01", "cur_prc": "163.8633", "acc_trde_qty": "22165103"},
        {"dt": "20261230", "open_pric": "42.94", "high_pric": "42.98", "low_pric": "42.50", "cur_prc": "42.4981", "acc_trde_qty": "13063338"},
    ]
    df = bar_frame(rows, "acc_trde_qty")
    assert len(df) == 2
    assert df.loc["2026-12-31", "high"] == pytest.approx(163.8633)
    assert df.loc["2026-12-30", "low"] == pytest.approx(42.4981)

    # Corrupted bar (> 1.5% outside H/L) must STILL be rejected!
    corrupt = [
        {"dt": "20261231", "open_pric": "100.0", "high_pric": "101.0", "low_pric": "99.0", "cur_prc": "120.0", "acc_trde_qty": "1000000"},
    ]
    with pytest.raises(QuoteError):
        bar_frame(corrupt, "acc_trde_qty")


def test_positive_leverage_and_single_stock_risk_profiles_never_fallback_to_1x():
    p_1x = get_risk_profile(1)
    p_2x_idx = get_risk_profile("QLD")
    p_3x_idx = get_risk_profile("TQQQ")
    p_2x_ss = get_risk_profile("NVDU")
    p_m2x_idx = get_risk_profile("SSG")
    p_m2x_ss = get_risk_profile("MSTZ")

    # +2 / +3 must NEVER get 1x equity sizing (20% NAV / 60d hold)!
    assert p_2x_idx.max_weight_nav == 0.10 < p_1x.max_weight_nav
    assert p_3x_idx.max_weight_nav == 0.06 < p_2x_idx.max_weight_nav
    assert p_2x_idx.max_hold_days == 5 and p_3x_idx.max_hold_days == 3

    # Single-stock leveraged/inverse must be strictly tighter than index counterparts
    assert p_2x_ss.single_stock is True
    assert p_2x_ss.max_weight_nav < p_2x_idx.max_weight_nav
    assert p_2x_ss.max_hold_days < p_2x_idx.max_hold_days
    assert p_2x_ss.est_slippage > p_2x_idx.est_slippage
    assert p_m2x_ss.single_stock is True
    assert p_m2x_ss.max_weight_nav < p_m2x_idx.max_weight_nav
    assert p_m2x_ss.max_hold_days < p_m2x_idx.max_hold_days

    # Direct integer lookups +2 / +3 also resolve to leveraged profiles (not 1x)
    assert get_risk_profile(2).max_weight_nav == 0.10
    assert get_risk_profile(3).max_weight_nav == 0.06
    assert get_risk_profile(2, single_stock=True).max_weight_nav == 0.05


def test_leveraged_bull_regime_gating_and_overlap_conflict_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(us, "evaluate_gpt_exit_candidate_sync", _mock_approve)

    # 1. Regime gating: +2/+3 bull ETFs allowed ONLY in breakout/pullback; blocked in range/weak/crash
    for sym in ("QLD", "TQQQ", "USD", "SOXL", "NVDU", "TSLL", "MSTU"):
        assert is_allowed_in_regime(sym, "breakout")[0] is True
        assert is_allowed_in_regime(sym, "pullback")[0] is True
        assert is_allowed_in_regime(sym, "range")[0] is False
        assert is_allowed_in_regime(sym, "weak")[0] is False
        assert is_allowed_in_regime(sym, "crash")[0] is False

    # Inverse SSG & MSTZ follow bear-only rules
    for sym in ("SSG", "MSTZ"):
        assert is_allowed_in_regime(sym, "breakout")[0] is False
        assert is_allowed_in_regime(sym, "range")[0] is False
        assert is_allowed_in_regime(sym, "weak")[0] is True
        assert is_allowed_in_regime(sym, "crash")[0] is True

    # 2. Overlap & opposing conflict checks (base stock <-> single-stock ETF & index ETF <-> leveraged/inverse)
    assert check_position_exposure_limits({"NVDA": {}}, "NVDU")[0] is False
    assert check_position_exposure_limits({"NVDU": {}}, "NVDA")[0] is False
    assert check_position_exposure_limits({"GOOG": {}}, "GGLL")[0] is False
    assert check_position_exposure_limits({"MSTR": {}}, "MSTU")[0] is False
    assert check_position_exposure_limits({"MSTR": {}}, "MSTZ")[0] is False
    assert check_position_exposure_limits({"MSTU": {}}, "MSTX")[0] is False
    assert check_position_exposure_limits({"MSTU": {}}, "MSTZ")[0] is False
    assert check_position_exposure_limits({"QQQ": {}}, "TQQQ")[0] is False
    assert check_position_exposure_limits({"QLD": {}}, "TQQQ")[0] is False
    assert check_position_exposure_limits({"TQQQ": {}}, "SQQQ")[0] is False
    assert check_position_exposure_limits({"SMH": {}}, "SOXL")[0] is False
    assert check_position_exposure_limits({"SOXL": {}}, "SSG")[0] is False
    # Max 1 single-stock leveraged ETF at a time
    assert check_position_exposure_limits({"NVDU": {}}, "TSLL")[0] is False
    # Unrelated base stock + index ETF is allowed
    assert check_position_exposure_limits({"AAPL": {}}, "SOXL")[0] is True

    # 3. swing_lab.allowance scales +2/+3 & single-stock ETFs cleanly and blocks range/weak/crash
    acc = us.new_account()
    a_qld = lab.allowance(acc, "US", "20261231", "QLD", 70.0, 66.0, 2000.0, "breakout", "LEV_NDX100", leverage=2)
    a_tqqq = lab.allowance(acc, "US", "20261231", "TQQQ", 50.0, 46.5, 2000.0, "breakout", "LEV_NDX100", leverage=3)
    a_nvdu = lab.allowance(acc, "US", "20261231", "NVDU", 42.0, 39.2, 2000.0, "breakout", "SINGLE_NVDA", leverage=2, single_stock=True)
    assert 0 < a_nvdu < a_tqqq < a_qld
    assert a_qld <= 10_000.0 * 0.10 + 1e-6
    assert a_tqqq <= 10_000.0 * 0.06 + 1e-6
    assert a_nvdu <= 10_000.0 * 0.05 + 1e-6
    assert lab.allowance(acc, "US", "20261231", "TQQQ", 50.0, 46.5, 2000.0, "range", "LEV_NDX100", leverage=3) == 0
    assert lab.allowance(acc, "US", "20261231", "NVDU", 42.0, 39.2, 2000.0, "weak", "SINGLE_NVDA", leverage=2, single_stock=True) == 0

    # 4. End-to-end update_account: earnings check uses base NVDA for NVDU; full exit on TP; forced bear & max-hold exit
    path = tmp_path / "us_lev_bull.json"
    cands = pd.DataFrame(
        [
            {"ticker": "NVDU", "name": "NVDU", "current_price": 40.0, "stop_price": 37.5, "target_price": 45.0, "dollar_volume": 3e9},
            {"ticker": "TQQQ", "name": "TQQQ", "current_price": 50.0, "stop_price": 46.5, "target_price": 56.0, "dollar_volume": 5e9},
            {"ticker": "QLD", "name": "QLD", "current_price": 70.0, "stop_price": 66.0, "target_price": 77.0, "dollar_volume": 2e9},
        ]
    )
    checked_earnings: list[str] = []

    def earn_checker(sym, dt):
        checked_earnings.append(sym)
        return (True, "실적발표 임박") if sym == "NVDA" else (False, "")

    a1 = us.update_account(
        "20261215", cands, {}, data_path=path, ai_evaluator=_mock_approve,
        enable_partial_tp=True, earnings_checker=earn_checker,
    )
    # NVDU blocked because base NVDA has earnings! TQQQ entered (<= 6% = $600); QLD blocked by NDX100 overlap with TQQQ!
    assert "NVDA" in checked_earnings
    assert "NVDU" not in a1["holdings"]
    assert set(a1["holdings"].keys()) == {"TQQQ"}
    assert a1["holdings"]["TQQQ"]["shares"] * 50.0 <= 600.0
    assert a1["holdings"]["TQQQ"]["leverage"] == 3

    # Bear transition forces immediate leveraged bull exit!
    a1["session"] = {"regime": "weak"}
    us._save_account(a1, path)
    a2 = us.update_account(
        "20261216", pd.DataFrame(),
        {"TQQQ": {"open": 49.0, "high": 49.5, "low": 48.0, "close": 48.5}},
        data_path=path, ai_evaluator=_mock_approve,
    )
    assert "TQQQ" not in a2["holdings"]
    assert "약세" in str(a2["closed_trades"][-1].get("detail_reason", ""))


def test_leveraged_bull_find_candidate_and_max_hold_exit(tmp_path):
    spy_bull = _make_spy_regime_frame("breakout")
    # 1. Overheated 15-day straight rally (RSI > 76) is rejected by anti-chase guard
    overheated = _make_inverse_uptrend_frame(base_price=50.0, volume=10_000_000.0, surge_volume_mult=1.5)
    drop_hot: dict = {}
    assert us.find_candidate("TQQQ", "TQQQ", overheated, True, spy_frame=spy_bull, drop_reason_out=drop_hot) is None
    assert drop_hot["code"] == "tech_miss" and "과열방지" in drop_hot["reason"]

    # 2. Healthy uptrend with small breather (RSI ~ 62) passes with +3x risk brackets
    tqqq_up = overheated.copy()
    tqqq_up.iloc[-4, tqqq_up.columns.get_loc("close")] *= 0.97
    tqqq_up.iloc[-3, tqqq_up.columns.get_loc("close")] *= 0.96
    tqqq_up.iloc[-2, tqqq_up.columns.get_loc("close")] *= 0.985
    cand = us.find_candidate("TQQQ", "나스닥100 3배(TQQQ)", tqqq_up, True, spy_frame=spy_bull)
    assert cand is not None
    assert cand["asset_type"] == "leveraged_etf"
    assert cand["leverage"] == 3
    assert cand["max_hold_days"] == 3
    assert (1.0 - cand["stop_price"] / cand["current_price"]) <= LEVERAGE_RISK_PROFILES[3].max_stop_pct + 1e-4

    # 3. Single-stock NVDU gets tighter max_hold_days=3 and stop_cap <= 7.5%
    nvdu_up = _make_inverse_uptrend_frame(base_price=42.0, volume=2_000_000.0, surge_volume_mult=1.5)
    nvdu_up.iloc[-4, nvdu_up.columns.get_loc("close")] *= 0.97
    nvdu_up.iloc[-3, nvdu_up.columns.get_loc("close")] *= 0.96
    nvdu_up.iloc[-2, nvdu_up.columns.get_loc("close")] *= 0.985
    cand_ss = us.find_candidate("NVDU", "엔비디아 2배(NVDU)", nvdu_up, True, spy_frame=spy_bull)
    assert cand_ss is not None
    assert cand_ss["single_stock"] is True
    assert cand_ss["underlying_symbol"] == "NVDA"
    assert cand_ss["max_hold_days"] == 3
    assert (1.0 - cand_ss["stop_price"] / cand_ss["current_price"]) <= SINGLE_STOCK_RISK_PROFILES[2].max_stop_pct + 1e-4

    # 4. Verify max holding period forced exit (20261215 -> 20261218 = 3 trading days -> NVDU force-exits!)
    path = tmp_path / "us_nvdu_maxhold.json"
    a1 = us.update_account("20261215", pd.DataFrame([cand_ss]), {}, data_path=path, ai_evaluator=_mock_approve)
    assert "NVDU" in a1["holdings"]
    assert a1["holdings"]["NVDU"]["shares"] * a1["holdings"]["NVDU"]["buy_price"] <= 500.0  # <= 5% NAV!
    a2 = us.update_account(
        "20261218", pd.DataFrame(),
        {"NVDU": {"open": 43.0, "high": 43.5, "low": 42.5, "close": 43.2}},
        data_path=path, ai_evaluator=_mock_approve,
    )
    assert "NVDU" not in a2["holdings"]
    assert "만기 청산" in str(a2["closed_trades"][-1].get("detail_reason", ""))


