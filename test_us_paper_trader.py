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


def test_us_mid_long_swing_sepa_rs_and_50sma_chandelier_exit():
    from datetime import date
    from us_paper_trader import evaluate_us_mid_long_exit, find_candidate

    # Steady 260-day Stage-2 uptrend outperforming SPY (Minervini SEPA + RS leader)
    dates = pd.bdate_range("2025-12-01", periods=260)
    stock_c = np.linspace(100.0, 175.0, 260)
    stock_c[-6:-1] = [171.0, 169.5, 168.0, 169.0, 171.5]
    stock_c[-1] = 174.0
    stock_df = pd.DataFrame(
        {
            "open": stock_c * 0.994,
            "high": stock_c * 1.008,
            "low": stock_c * 0.991,
            "close": stock_c,
            "volume": np.full(260, 2_000_000.0),
        },
        index=dates,
    )
    spy_c = np.linspace(500.0, 560.0, 260)
    spy_df = pd.DataFrame(
        {
            "open": spy_c * 0.998,
            "high": spy_c * 1.003,
            "low": spy_c * 0.996,
            "close": spy_c,
            "volume": np.full(260, 50_000_000.0),
        },
        index=dates,
    )

    cand = find_candidate(
        "NVDA", "엔비디아", stock_df, True, strategy_mode="swing_mid_long", spy_frame=spy_df
    )
    assert cand is not None
    assert cand["mode"] == "swing_mid_long"
    assert cand["sepa_passed"] >= 5
    assert cand["rs_vs_spy_pct"] > 0
    # Wide mid/long-term brackets: SL 5~9.5%, TP 18~38%
    sl_pct = (1.0 - cand["stop_price"] / cand["current_price"]) * 100.0
    tp_pct = (cand["target_price"] / cand["current_price"] - 1.0) * 100.0
    assert 4.9 <= sl_pct <= 9.6
    assert 17.9 <= tp_pct <= 38.1

    # Chandelier + 50SMA trailing ratchets stop above +8% when position is up +18%
    pos = {"buy_price": 145.0, "stop_price": 135.0, "buy_date": "20261001"}
    ex1, _, trail_stop = evaluate_us_mid_long_exit(
        pos, {"open": 171.0, "high": 174.5, "low": 170.0, "close": 174.0}, date(2026, 12, 18), stock_df
    )
    assert ex1 is False and trail_stop is not None and trail_stop >= 145.0 * 1.08

    # 2 consecutive closes below 50-day SMA triggers structural trend exit
    broken_df = stock_df.copy()
    broken_df.iloc[-2:, broken_df.columns.get_loc("close")] = 140.0
    broken_df.iloc[-2:, broken_df.columns.get_loc("low")] = 139.0
    ex2, reason2, _ = evaluate_us_mid_long_exit(
        pos, {"open": 141.0, "high": 142.0, "low": 139.0, "close": 140.0}, date(2026, 12, 18), broken_df
    )
    assert ex2 is True and "50일선" in reason2


def test_us_earnings_avoidance_and_partial_tp1_runner(tmp_path):
    from datetime import date
    from us_paper_trader import is_within_earnings_window

    # 1. Earnings within ±3 days blocks entry; 15 days away allows entry
    near, msg = is_within_earnings_window(
        "NVDA", date(2026, 12, 18), earnings_lookup=lambda t: date(2026, 12, 20)
    )
    assert near is True and "실적발표" in msg
    far, _ = is_within_earnings_window(
        "NVDA", date(2026, 12, 18), earnings_lookup=lambda t: date(2027, 1, 10)
    )
    assert far is False

    # 2. update_account skips NVDA (near earnings) and enters AAPL (far from earnings), then TP1 sells 50%!
    path = tmp_path / "us_tp1.json"
    cands = pd.DataFrame(
        [
            {"ticker": "NVDA", "name": "엔비디아", "current_price": 100.0, "stop_price": 92.0, "target_price": 120.0, "dollar_volume": 2e9},
            {"ticker": "AAPL", "name": "애플", "current_price": 200.0, "stop_price": 186.0, "target_price": 240.0, "dollar_volume": 1e9},
        ]
    )
    a1 = update_account(
        "20261215",
        cands,
        {},
        data_path=path,
        enable_partial_tp=True,
        earnings_checker=lambda t, d: (True, "실적발표 임박") if t == "NVDA" else (False, ""),
    )
    assert "NVDA" not in a1["holdings"]
    assert "AAPL" in a1["holdings"]
    orig_qty = a1["holdings"]["AAPL"]["shares"]

    # TP1 target ($240) hit -> sells 50% and keeps risk-free runner with raised stop & expanded TP2!
    a2 = update_account(
        "20261216",
        pd.DataFrame(),
        {"AAPL": {"open": 236.0, "high": 244.0, "low": 234.0, "close": 242.0}},
        data_path=path,
        enable_partial_tp=True,
    )
    assert "AAPL" in a2["holdings"]
    runner = a2["holdings"]["AAPL"]
    assert runner["tp1_taken"] is True
    assert runner["shares"] == orig_qty - orig_qty // 2
    assert runner["stop_price"] >= runner["buy_price"] * 1.005
    assert runner["target_price"] > 240.0
    assert a2["closed_trades"][-1]["reason"] == "분할익절(TP1)"

@pytest.fixture(autouse=True)
def simulated_approval(monkeypatch):
    """These tests check accounting, fees and order sequencing after a valid decision."""
    import us_paper_trader as paper
    from ai_decider import AIDecision
    def approve(**kw):
        verdict = dict(status="ok",approved=True,score=88)
        return AIDecision(True,88,"fixture","mock-astra",False,dict(gpt_primary=verdict,gpt_shadow=verdict))
    monkeypatch.setattr(paper,"evaluate_trade_candidate_sync",approve)
    monkeypatch.setattr(paper,"evaluate_gpt_exit_candidate_sync",approve)
