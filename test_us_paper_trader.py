from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from us_paper_trader import (
    INITIAL_CAPITAL,
    USMarketDataAPI,
    closed_us_daily_candles,
    find_candidate,
    load_account,
    reset_account,
    run_daily_update,
    update_account,
)

NY_TZ = ZoneInfo("America/New_York")


def _bullish_pullback_frame(end_day: str = "2026-12-18") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_day, periods=80)
    closes = np.linspace(100.0, 150.0, 80)
    closes[-5] = 148.0
    closes[-4] = 144.0
    closes[-3] = 140.0
    closes[-2] = 138.0
    closes[-1] = 143.0
    opens = closes - 0.5
    opens[-4] = 147.0
    opens[-3] = 144.0
    opens[-2] = 140.0
    opens[-1] = 139.0
    highs = np.maximum(opens, closes) + 1.5
    lows = np.minimum(opens, closes) - 1.5
    lows[-2] = 136.0
    volumes = np.full(80, 1_000_000.0)
    volumes[-1] = 1_800_000.0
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


def test_load_and_reset_us_account(tmp_path):
    path = tmp_path / "us_paper.json"
    account = load_account(path)
    assert account["initial_capital"] == INITIAL_CAPITAL
    assert account["currency"] == "USD"
    assert account["cash"] == INITIAL_CAPITAL
    assert account["holdings"] == {}

    reset = reset_account(path)
    assert path.exists()
    assert reset["cash"] == INITIAL_CAPITAL


def test_closed_us_daily_candles_excludes_unclosed_intraday_bar():
    dates = pd.to_datetime(["2026-12-17", "2026-12-18"])
    frame = pd.DataFrame(
        {
            "open": [100.0, 102.0],
            "high": [103.0, 104.0],
            "low": [99.0, 101.0],
            "close": [102.0, 103.0],
            "volume": [1000.0, 1100.0],
        },
        index=dates,
    )
    before_close = datetime(2026, 12, 18, 13, 0, tzinfo=NY_TZ)
    after_close = datetime(2026, 12, 18, 16, 30, tzinfo=NY_TZ)

    assert len(closed_us_daily_candles(frame, as_of=before_close)) == 1
    assert len(closed_us_daily_candles(frame, as_of=after_close)) == 2


def test_find_candidate_detects_pullback_bounce():
    frame = _bullish_pullback_frame()
    candidate = find_candidate("NVDA", "엔비디아", frame, spy_is_bullish=True)
    assert candidate is not None
    assert candidate["ticker"] == "NVDA"
    assert candidate["stop_price"] < candidate["current_price"] < candidate["target_price"]
    assert find_candidate("NVDA", "엔비디아", frame, spy_is_bullish=False) is None


def test_update_account_buys_and_closes_on_target_and_stop(tmp_path):
    path = tmp_path / "us_paper.json"
    candidates = pd.DataFrame(
        [
            {
                "ticker": "NVDA",
                "name": "엔비디아",
                "current_price": 100.0,
                "stop_price": 92.0,
                "target_price": 112.0,
                "dollar_volume": 5_000_000_000.0,
            }
        ]
    )
    day1 = update_account("20261215", candidates, {}, data_path=path)
    assert "NVDA" in day1["holdings"]
    assert len(day1["trade_logs"]) == 1
    assert day1["trade_logs"][0]["side"] == "매수"

    # Idempotent same-day call
    day1_again = update_account("20261215", candidates, {}, data_path=path)
    assert len(day1_again["history"]) == 1

    # Take-profit hit on next day
    day2 = update_account(
        "20261216",
        pd.DataFrame(),
        {"NVDA": {"open": 105.0, "high": 115.0, "low": 104.0, "close": 113.0}},
        data_path=path,
    )
    assert "NVDA" not in day2["holdings"]
    assert len(day2["closed_trades"]) == 1
    assert day2["closed_trades"][0]["reason"] == "목표익절"
    assert day2["closed_trades"][0]["realized_pnl"] > 0


def test_run_daily_update_end_to_end(tmp_path):
    path = tmp_path / "us_paper.json"
    spy_frame = _bullish_pullback_frame("2026-12-18")
    nvda_frame = _bullish_pullback_frame("2026-12-18")

    def fake_download(ticker: str, period: str = "6mo") -> pd.DataFrame:
        if ticker == "SPY":
            return spy_frame
        if ticker == "NVDA":
            return nvda_frame
        raise RuntimeError("skip other tickers")

    api = USMarketDataAPI(downloader=fake_download)
    account = run_daily_update(
        api=api,
        data_path=path,
        as_of=datetime(2026, 12, 18, 17, 0, tzinfo=NY_TZ),
    )
    assert account["last_updated_date"] == "20261218"
    assert "NVDA" in account["holdings"]
    assert len(account["history"]) == 1
