from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from kr_fast_scanner import (
    KRFast3DayConfig,
    format_kr_3day_alert,
    run_kr_fast_3day_scanner,
)
from kr_swing_scanner import ScannerConfig, find_swing_candidate
from swing_3day_engine import compute_effective_rvol, evaluate_3day_swing
from us_paper_trader import USMarketDataAPI
from us_stock_scanner import USScannerConfig, evaluate_us_stock


def _make_3day_snapback_df() -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=85)
    trend = np.linspace(100.0, 145.0, 85)
    wave = np.sin(np.linspace(0, 14, 85)) * 2.5
    closes = trend + wave
    # 3-day tight pullback followed by strong high-volume snapback
    closes[-5] = 144.0
    closes[-4] = 141.5
    closes[-3] = 139.0
    closes[-2] = 138.2
    closes[-1] = 143.5
    opens = closes - 0.6
    opens[-4:-1] = [143.5, 141.0, 139.0]
    opens[-1] = 139.2
    highs = np.maximum(opens, closes) + 1.1
    lows = np.minimum(opens, closes) - 1.1
    highs[-1] = 144.0  # Strong close strength (near high)
    lows[-1] = 138.8
    volumes = np.full(85, 1_000_000.0)
    volumes[-1] = 1_900_000.0
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def _make_downtrend_df() -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=85)
    closes = np.linspace(150.0, 95.0, 85)
    opens = closes + 1.0
    highs = opens + 0.8
    lows = closes - 0.8
    volumes = np.full(85, 1_000_000.0)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def test_evaluate_3day_swing_scores_snapback_high_and_downtrend_low():
    good = evaluate_3day_swing(
        _make_3day_snapback_df(),
        foreign_3d_eok=250.0,
        institution_3d_eok=180.0,
    )
    bad = evaluate_3day_swing(
        _make_downtrend_df(),
        foreign_3d_eok=-200.0,
        institution_3d_eok=-150.0,
    )

    assert good.score >= 70
    assert good.score > bad.score + 30
    assert 0 < good.stop_3d < good.close < good.target_3d
    assert good.rr_ratio >= 1.4
    assert "3거래일" in good.reason


def test_us_and_kr_scanners_support_3day_swing_mode():
    snap_df = _make_3day_snapback_df()

    us_row = evaluate_us_stock(
        "NVDA",
        "엔비디아",
        "반도체/AI",
        snap_df,
        USScannerConfig(mode="swing_3d", min_confluence_score=60, require_supertrend_bull=False),
    )
    assert us_row is not None
    assert us_row["TV 점수"] >= 60
    assert "3일 기대폭(%)" in us_row

    api = USMarketDataAPI(downloader=lambda sym, period="6mo": snap_df)
    kr_results = run_kr_fast_3day_scanner(
        KRFast3DayConfig(min_score=60, require_positive_flow=True),
        api=api,
        flow_estimator=lambda code, price: (120.0, 80.0),
        universe=(("005930", "005930.KS", "삼성전자", "반도체"),),
    )
    assert len(kr_results) == 1
    assert kr_results.iloc[0]["티커"] == "005930"
    assert kr_results.iloc[0]["3일 점수"] >= 60
    assert "삼성전자" in format_kr_3day_alert(kr_results)

    kr_ohlcv = snap_df.rename(
        columns={"open": "시가", "high": "고가", "low": "저가", "close": "종가", "volume": "거래량"}
    )
    krx_row = find_swing_candidate(
        "005930",
        "삼성전자",
        kr_ohlcv,
        foreign_net_value=20_000_000_000,
        institution_net_value=15_000_000_000,
        config=ScannerConfig(strategy_mode="swing_3d", min_3day_score=60),
    )
    assert krx_row is not None
    assert krx_row["3일 점수"] >= 60


def test_compute_effective_rvol_projects_intraday_us_partial_volume():
    dates = pd.bdate_range(end="2026-12-24", periods=30)
    df = pd.DataFrame(
        {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1_000_000.0},
        index=dates,
    )
    raw_rvol = pd.Series([1.0] * 29 + [0.18], index=dates)
    ny_open_plus_50m = datetime(2026, 12, 24, 10, 20, tzinfo=ZoneInfo("America/New_York"))
    eff, projected = compute_effective_rvol(df, raw_rvol, market="US", as_of=ny_open_plus_50m)
    assert projected is True
    assert eff >= 1.2

    # Completed historical day keeps raw RVOL unchanged
    next_day = datetime(2026, 12, 25, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    eff_done, projected_done = compute_effective_rvol(df, raw_rvol, market="US", as_of=next_day)
    assert projected_done is False
    assert eff_done == 0.18


def test_overextended_vertical_surge_is_not_labeled_snapback():
    dates = pd.bdate_range(end="2026-12-23", periods=80)
    closes = np.linspace(100.0, 120.0, 80)
    closes[-4:] = [116.0, 122.0, 129.0, 136.0]
    opens = closes - 1.5
    highs = closes + 0.5
    lows = opens - 0.5
    volumes = np.full(80, 1_000_000.0)
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )
    res = evaluate_3day_swing(df)
    assert res.setup_type != "3일 눌림 스냅백"
