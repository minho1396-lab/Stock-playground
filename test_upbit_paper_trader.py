from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from upbit_paper_trader import (
    INITIAL_CAPITAL,
    closed_daily_candles,
    find_candidate,
    load_account,
    update_account,
)

TRADE_DATE = "20261214"
KST = ZoneInfo("Asia/Seoul")


def candidate(ticker="KRW-ETH"):
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "name": "이더리움",
                "current_price": 12345,
                "stop_price": 12000,
                "target_price": 13000,
                "turnover_24h": 100_000,
            }
        ]
    )


def bar(opening=12345, high=12400, low=12200, close=12345):
    return {"open": opening, "high": high, "low": low, "close": close}


def make_signal_frame():
    closes = np.geomspace(100, 550, 120)
    closes[-6:] = [520, 475, 440, 410, 385, 400]
    frame = pd.DataFrame(
        {
            "open": closes * 0.99,
            "high": closes * 1.01,
            "low": closes * 0.98,
            "close": closes,
            "volume": np.full(len(closes), 100.0),
        }
    )
    frame.loc[frame.index[-1], "volume"] = 200
    return frame


def test_candidate_requires_bullish_btc_filter_and_valid_bounce():
    frame = make_signal_frame()

    candidate_row = find_candidate("KRW-ETH", "이더리움", frame, True, 1000)

    assert candidate_row is not None
    assert candidate_row["stop_price"] < candidate_row["current_price"]
    assert candidate_row["current_price"] < candidate_row["target_price"]
    assert (
        find_candidate("KRW-ETH", "이더리움", frame, False, 1000)
        is None
    )
    low_volume_frame = frame.copy()
    low_volume_frame.iloc[-1, low_volume_frame.columns.get_loc("volume")] = 149
    assert (
        find_candidate("KRW-ETH", "이더리움", low_volume_frame, True, 1000)
        is None
    )


def test_incomplete_daily_candle_is_not_used():
    index = pd.DatetimeIndex(
        [
            datetime(2026, 12, 12, 9, tzinfo=KST),
            datetime(2026, 12, 13, 9, tzinfo=KST),
        ]
    )
    frame = pd.DataFrame(
        {"close": [100, 110]},
        index=index,
    )

    confirmed = closed_daily_candles(
        frame,
        as_of=datetime(2026, 12, 13, 12, tzinfo=KST),
    )

    assert len(confirmed) == 1
    assert confirmed["close"].iloc[-1] == 100


def test_only_top_thirty_krw_markets_are_sorted_by_24h_value(monkeypatch):
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    class FakeSession:
        def get(self, url, **kwargs):
            if url.endswith("/market/all"):
                return FakeResponse(
                    [
                        {
                            "market": f"KRW-C{index:02d}",
                            "korean_name": f"코인{index}",
                        }
                        for index in range(35)
                    ]
                    + [{"market": "BTC-USDT", "korean_name": "비트코인"}]
                )
            return FakeResponse(
                [
                    {
                        "market": f"KRW-C{index:02d}",
                        "acc_trade_price_24h": index,
                    }
                    for index in range(35)
                ]
            )

    sleeps = []
    monkeypatch.setattr("upbit_paper_trader.time.sleep", sleeps.append)
    from upbit_paper_trader import UpbitPublicAPI

    markets = UpbitPublicAPI(
        delay_seconds=0.1,
        session=FakeSession(),
    ).get_top_markets()

    assert len(markets) == 30
    assert markets[0]["ticker"] == "KRW-C34"
    assert markets[-1]["ticker"] == "KRW-C05"
    assert sleeps == [0.1, 0.1]


@pytest.mark.parametrize("trade_date", ["20261212", "20261213"])
def test_crypto_start_date_is_strictly_after_baseline(tmp_path, trade_date):
    path = tmp_path / "upbit_paper.json"

    account = update_account(trade_date, candidate(), {}, path)

    assert account["cash"] == INITIAL_CAPITAL
    assert account["history"] == []
    assert not path.exists()


def test_entry_supports_fractional_quantity_and_persists_buy_log(tmp_path):
    path = tmp_path / "upbit_paper.json"

    account = update_account(TRADE_DATE, candidate(), {}, path)

    holding = account["holdings"]["KRW-ETH"]
    assert holding["shares"] > 0
    assert holding["shares"] != int(holding["shares"])
    assert holding["shares"] * holding["buy_price"] <= INITIAL_CAPITAL * 0.2
    assert holding["buy_fee"] > 0
    assert account["trade_logs"][0]["fee_tax"] == pytest.approx(holding["buy_fee"])
    assert len(account["trade_logs"]) == 1
    assert account["trade_logs"][0]["side"] == "매수"
    assert account["trade_logs"][0]["reason"] == "스캔 통과 진입"
    assert load_account(path)["trade_logs"] == account["trade_logs"]


@pytest.mark.parametrize(
    ("daily_bar", "expected_price", "expected_reason"),
    [
        (bar(opening=12300, high=12400, low=11900), 12000, "손절"),
        (bar(opening=13100, high=13300, low=12500), 13100, "목표익절"),
        (bar(opening=11900, high=12300, low=11800), 11900, "손절"),
        (bar(opening=12345, high=13500, low=11900), 12000, "손절"),
    ],
)
def test_stop_and_target_exits_append_closed_trade_and_log(
    tmp_path,
    daily_bar,
    expected_price,
    expected_reason,
):
    path = tmp_path / "upbit_paper.json"
    update_account(TRADE_DATE, candidate(), {}, path)

    account = update_account(
        "20261215",
        pd.DataFrame(),
        {"KRW-ETH": daily_bar},
        path,
    )

    assert "KRW-ETH" not in account["holdings"]
    assert account["closed_trades"][-1]["sell_price"] == expected_price
    assert account["closed_trades"][-1]["reason"] == expected_reason
    assert account["trade_logs"][-1]["side"] == expected_reason
    assert account["trade_logs"][-1]["realized_pnl"] is not None
    assert len(account["trade_logs"]) == 2
    assert account["trade_logs"][0]["timestamp"] < account["trade_logs"][1]["timestamp"]


def test_same_date_update_does_not_duplicate_buy_or_snapshot(tmp_path):
    path = tmp_path / "upbit_paper.json"
    first = update_account(TRADE_DATE, candidate(), {}, path)

    repeated = update_account(
        TRADE_DATE,
        candidate("KRW-SOL"),
        {},
        path,
    )

    assert repeated == first
    assert "KRW-SOL" not in repeated["holdings"]
    assert len(repeated["history"]) == 1
    assert len(repeated["trade_logs"]) == 1
