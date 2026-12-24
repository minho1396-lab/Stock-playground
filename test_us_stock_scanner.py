import numpy as np
import pandas as pd

from us_paper_trader import USMarketDataAPI
from us_stock_scanner import (
    USScannerConfig,
    evaluate_us_stock,
    format_us_scan_alert,
    run_us_scanner,
)


def _breakout_frame() -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=90)
    trend = np.linspace(100.0, 140.0, 90)
    wave = np.sin(np.linspace(0, 16, 90)) * 3.5
    closes = trend + wave
    closes[-15:-4] = np.linspace(136.0, 134.5, 11) + np.tile([-0.8, 0.7], 6)[:11]
    closes[-4:] = [135.5, 138.0, 142.5, 147.0]
    opens = closes - 0.6
    opens[-2:] = [139.0, 143.5]
    highs = np.maximum(opens, closes) + 1.0
    lows = np.minimum(opens, closes) - 1.0
    highs[-3] = 139.0
    lows[-1] = 143.0
    highs[-1] = 148.5
    volumes = np.full(90, 1_000_000.0)
    volumes[-1] = 2_200_000.0
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def _pullback_frame() -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=90)
    closes = np.linspace(100.0, 150.0, 90)
    closes[-5:] = [148.0, 144.0, 140.0, 138.0, 142.0]
    opens = closes - 0.5
    opens[-4:-1] = [147.0, 144.0, 140.0]
    opens[-1] = 139.0
    highs = np.maximum(opens, closes) + 1.2
    lows = np.minimum(opens, closes) - 1.2
    volumes = np.full(90, 1_000_000.0)
    volumes[-1] = 1_500_000.0
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )


def test_evaluate_us_stock_tv_modern_and_pullback():
    modern_row = evaluate_us_stock(
        "NVDA",
        "엔비디아",
        "반도체/AI",
        _breakout_frame(),
        USScannerConfig(mode="tv_modern", min_confluence_score=60, max_rsi=85.0),
    )
    assert modern_row is not None
    assert modern_row["티커"] == "NVDA"
    assert modern_row["TV 점수"] >= 60
    assert modern_row["추천손절($)"] < modern_row["현재가($)"] < modern_row["목표가($)"]
    assert modern_row["차트"] == "https://www.tradingview.com/chart/?symbol=NVDA"

    pb_row = evaluate_us_stock(
        "AAPL",
        "애플",
        "빅테크",
        _pullback_frame(),
        USScannerConfig(mode="pullback", max_rsi=55.0, min_rvol=1.0),
    )
    assert pb_row is not None
    assert pb_row["티커"] == "AAPL"


def test_run_us_scanner_filters_by_sector_and_formats_alert():
    bf = _breakout_frame()
    api = USMarketDataAPI(downloader=lambda ticker, period="6mo": bf)
    universe = (
        ("NVDA", "엔비디아", "반도체/AI"),
        ("JPM", "JP모건", "금융"),
    )
    results = run_us_scanner(
        USScannerConfig(mode="tv_modern", min_confluence_score=50, max_rsi=85.0, sectors=("반도체/AI",)),
        api=api,
        universe=universe,
    )
    assert len(results) == 1
    assert results.iloc[0]["티커"] == "NVDA"

    alert = format_us_scan_alert(results)
    assert "미국주식 스캔 후보" in alert
    assert "NVDA" in alert
