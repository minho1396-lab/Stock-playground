from pathlib import Path

import numpy as np
import pandas as pd

from app import MODERN_PINE_PATH, _build_tv_pro_chart
from tv_strategies import (
    analyze_tv_strategies,
    compute_smc,
    compute_squeeze_momentum,
    compute_supertrend,
    compute_ut_bot,
    compute_vwap_ribbon,
    extract_numbered_trade_points,
)
from upbit_paper_trader import find_candidate as find_upbit_candidate
from us_paper_trader import find_candidate as find_us_candidate


def _make_uptrend_breakout_df(periods: int = 100) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=periods)
    # Build steady uptrend with a tight consolidation squeeze then bullish breakout + FVG
    closes = np.linspace(100.0, 140.0, periods)
    closes[-18:-4] = np.linspace(132.0, 133.5, 14)
    closes[-4] = 135.0
    closes[-3] = 138.0
    closes[-2] = 144.0
    closes[-1] = 152.0

    opens = closes - 0.8
    opens[-2] = 139.0
    opens[-1] = 146.0
    highs = np.maximum(opens, closes) + 1.0
    lows = np.minimum(opens, closes) - 1.0
    # Create clear bullish FVG at the end: low[-1] > high[-3]
    highs[-3] = 139.0
    lows[-1] = 145.5
    highs[-1] = 153.5

    volumes = np.full(periods, 1_000_000.0)
    volumes[-2] = 1_700_000.0
    volumes[-1] = 2_400_000.0
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=dates,
    )


def test_smc_detects_bullish_bos_and_fvg():
    df = _make_uptrend_breakout_df()
    smc = compute_smc(df)
    assert smc["bullish_bos"] is True
    assert smc["bullish_fvg_count"] >= 1


def test_supertrend_and_ut_bot_align_bullish_on_breakout():
    df = _make_uptrend_breakout_df()
    st_df = compute_supertrend(df)
    ut_df = compute_ut_bot(df)
    assert int(st_df["supertrend_dir"].iloc[-1]) == 1
    assert int(ut_df["ut_pos"].iloc[-1]) == 1
    assert st_df["supertrend"].iloc[-1] < df["close"].iloc[-1]


def test_squeeze_and_vwap_ribbon_compute_valid_metrics():
    df = _make_uptrend_breakout_df()
    sqz = compute_squeeze_momentum(df)
    vwap = compute_vwap_ribbon(df)
    assert np.isfinite(sqz["squeeze_mom"].iloc[-1])
    assert sqz["squeeze_mom"].iloc[-1] > 0
    assert df["close"].iloc[-1] > vwap["vwap20"].iloc[-1]
    assert vwap["rvol"].iloc[-1] > 1.5
    assert vwap["ema8"].iloc[-1] > vwap["ema21"].iloc[-1] > vwap["ema55"].iloc[-1]


def test_analyze_tv_strategies_handles_korean_columns_and_builds_pro_chart():
    df = _make_uptrend_breakout_df()
    kr_df = df.rename(
        columns={
            "open": "시가",
            "high": "고가",
            "low": "저가",
            "close": "종가",
            "volume": "거래량",
        }
    )
    result = analyze_tv_strategies(kr_df)
    assert 0 <= result.confluence_score <= 100
    assert result.confluence_score >= 65
    assert len(result.signals) == 5
    assert 0 < result.dynamic_stop < result.close < result.dynamic_target

    fig = _build_tv_pro_chart(result, "NVDA", currency="USD")
    assert len(fig.data) >= 8
    assert fig.layout.height >= 700
    assert fig.layout.legend.font.size >= 14


def test_extract_numbered_trade_points_marks_buy_and_sell_123():
    dates = pd.bdate_range(end="2026-12-23", periods=110)
    t = np.linspace(0, 5.2 * np.pi, 110)
    closes = 100.0 + 18.0 * np.sin(t) + np.linspace(0, 14.0, 110)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.5
    highs = np.maximum(opens, closes) + 1.8
    lows = np.minimum(opens, closes) - 1.8
    volumes = np.full(110, 1_000_000.0)
    volumes[::7] = 1_900_000.0
    osc_df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=dates,
    )
    result = analyze_tv_strategies(osc_df)
    assert "macd" in result.enriched.columns
    assert "macd_signal" in result.enriched.columns

    points, assessment = extract_numbered_trade_points(result.enriched)
    buys = [p for p in points if p.side == "BUY"]
    sells = [p for p in points if p.side == "SELL"]
    assert 1 <= len(buys) <= 3
    assert 1 <= len(sells) <= 3
    assert [p.label for p in buys] == [f"매수 {i}" for i in range(1, len(buys) + 1)]
    assert [p.label for p in sells] == [f"매도 {i}" for i in range(1, len(sells) + 1)]
    assert 0 <= assessment["buy_score"] <= 100
    assert 0 <= assessment["sell_score"] <= 100
    assert assessment["verdict"]


def test_bots_support_tv_modern_strategy_mode():
    df = _make_uptrend_breakout_df()
    us_cand = find_us_candidate("NVDA", "엔비디아", df, spy_is_bullish=True, strategy_mode="tv_modern")
    assert us_cand is not None
    assert us_cand["tv_score"] >= 65
    assert us_cand["stop_price"] < us_cand["current_price"] < us_cand["target_price"]

    coin_cand = find_upbit_candidate(
        "KRW-SOL", "솔라나", df, btc_is_bullish=True, turnover_24h=500_000_000, strategy_mode="tv_modern"
    )
    assert coin_cand is not None
    assert coin_cand["tv_score"] >= 65


def test_modern_pine_script_v6_file_has_required_strategies_and_webhook():
    path = Path(MODERN_PINE_PATH)
    assert path.exists()
    content = path.read_text(encoding="utf-8")
    assert "//@version=6" in content
    assert "ta.supertrend(" in content
    assert "ta.linreg(" in content
    assert "box.new(" in content
    assert "alert_message=" in content
    assert "table.new(" in content
