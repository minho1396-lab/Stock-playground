import json

import pandas as pd
import pytest

from paper_trader import INITIAL_CAPITAL, load_account, update_account

TRADE_DATE = "20261214"


class FakeStockApi:
    def __init__(self, daily_bars):
        self.daily_bars = daily_bars
        self.calls = []

    def get_market_ohlcv(self, start_date, end_date, ticker):
        self.calls.append((start_date, end_date, ticker))
        bar = self.daily_bars[ticker]
        return pd.DataFrame([bar], index=pd.to_datetime([start_date]))


def candidate(ticker="005930"):
    return pd.DataFrame(
        [
            {
                "티커": ticker,
                "종목명": "테스트",
                "현재가": 1000,
                "추천손절(-2ATR)": 980,
                "1차익절(+3ATR)": 1030,
                "외인(억)": 10,
            }
        ]
    )


def bar(opening=1000, high=1010, low=990, close=1000):
    return {"시가": opening, "고가": high, "저가": low, "종가": close}


def test_entry_respects_cap_and_records_first_snapshot(tmp_path):
    path = tmp_path / "minhobot_paper.json"

    account = update_account(TRADE_DATE, candidate(), FakeStockApi({}), path)

    holding = account["holdings"]["005930"]
    assert 0 < holding["shares"] * holding["buy_price"] <= INITIAL_CAPITAL * 0.2
    assert holding["buy_date"] == TRADE_DATE
    assert account["cash"] < INITIAL_CAPITAL
    assert account["history"][-1]["date"] == TRADE_DATE
    assert json.loads(path.read_text(encoding="utf-8"))["last_updated_date"] == TRADE_DATE


@pytest.mark.parametrize(
    ("daily_bar", "expected_price", "expected_reason"),
    [
        (bar(opening=985, high=1000, low=970), 980, "손절"),
        (bar(opening=1000, high=1040, low=990), 1030, "목표익절"),
        (bar(opening=950, high=1000, low=940), 950, "손절"),
        (bar(opening=1000, high=1040, low=970), 980, "손절"),
    ],
)
def test_stop_target_gap_and_same_day_priority(
    tmp_path, daily_bar, expected_price, expected_reason
):
    path = tmp_path / "paper.json"
    initial = update_account(TRADE_DATE, candidate(), FakeStockApi({}), path)
    initial_shares = initial["holdings"]["005930"]["shares"]

    closed = update_account(
        "20261215",
        pd.DataFrame(),
        FakeStockApi({"005930": daily_bar}),
        path,
    )

    trade = closed["closed_trades"][-1]
    assert "005930" not in closed["holdings"]
    assert trade["sell_price"] == expected_price
    assert trade["reason"] == expected_reason
    assert trade["shares"] == initial_shares
    assert len(closed["trade_logs"]) == 2
    assert closed["trade_logs"][-1]["side"] == expected_reason
    assert closed["trade_logs"][-1]["realized_pnl"] is not None
    assert closed["trade_logs"][0]["timestamp"] < closed["trade_logs"][1]["timestamp"]


def test_same_date_update_is_idempotent(tmp_path):
    path = tmp_path / "paper.json"
    first = update_account(TRADE_DATE, candidate(), FakeStockApi({}), path)
    unchanged = update_account(
        TRADE_DATE,
        candidate("000660"),
        FakeStockApi({"005930": bar()}),
        path,
    )

    assert unchanged == first
    assert "000660" not in unchanged["holdings"]
    assert len(unchanged["history"]) == 1
    assert load_account(path) == first


@pytest.mark.parametrize("trade_date", ["20251230", "20251231"])
def test_updates_before_first_eligible_day_do_not_create_records(tmp_path, trade_date):
    path = tmp_path / "paper.json"

    account = update_account(
        trade_date,
        candidate(),
        FakeStockApi({}),
        path,
    )

    assert account["cash"] == INITIAL_CAPITAL
    assert account["history"] == []
    assert not path.exists()


def test_legacy_trade_history_is_migrated_to_closed_trades(tmp_path):
    path = tmp_path / "paper.json"
    legacy_trade = {"ticker": "005930", "realized_pnl": 500}
    path.write_text(
        json.dumps(
            {
                "initial_capital": INITIAL_CAPITAL,
                "cash": INITIAL_CAPITAL,
                "holdings": {},
                "history": [],
                "trades": [legacy_trade],
                "last_updated_date": None,
            }
        ),
        encoding="utf-8",
    )

    account = load_account(path)

    assert account["closed_trades"] == [legacy_trade]
    assert account["trade_logs"] == []
    assert "trades" not in account


def test_only_five_top_foreign_flow_candidates_are_bought(tmp_path):
    rows = candidate().to_dict("records")
    rows[0]["티커"] = "000001"
    rows[0]["외인(억)"] = 1
    for ticker, foreign in (("000002", 2), ("000003", 3), ("000004", 4), ("000005", 5), ("000006", 6)):
        rows.append(
            {
                **rows[0],
                "티커": ticker,
                "외인(억)": foreign,
            }
        )

    account = update_account(
        TRADE_DATE,
        pd.DataFrame(rows),
        FakeStockApi({}),
        tmp_path / "paper.json",
    )

    assert set(account["holdings"]) == {
        "000002",
        "000003",
        "000004",
        "000005",
        "000006",
    }


def test_kr_short_swing_breakeven_trailing_timestop_and_double_buy_rank():
    from datetime import date
    from paper_trader import _rank_kr_short_swing_candidates, evaluate_kr_short_swing_exit

    # 1. +3.5% gain ratchets stop above buy price (+0.5% tax/fee buffer)
    pos = {"buy_price": 100_000.0, "stop_price": 96_000.0, "buy_date": "20261220"}
    ex, _, new_stop = evaluate_kr_short_swing_exit(
        pos, {"시가": 102_000.0, "고가": 104_000.0, "저가": 101_000.0, "종가": 103_500.0}, date(2026, 12, 22)
    )
    assert ex is False and new_stop is not None and new_stop >= 100_500.0

    # 2. 7 calendar days (~5 KRX trading days) stagnant (<+1.5%) fires short-swing time-stop
    ex_t, r_t, _ = evaluate_kr_short_swing_exit(
        pos, {"시가": 100_500.0, "고가": 101_000.0, "저가": 99_500.0, "종가": 100_500.0}, date(2026, 12, 28)
    )
    assert ex_t is True and "시간청산" in r_t

    # 3. Double-buy (외인>0 & 기관>0 쌍끌이) ranks ahead of single-sided flow with same 3-day score
    ranked = _rank_kr_short_swing_candidates(
        pd.DataFrame(
            [
                {"티커": "000001", "3일 점수": 72, "외인(억)": 50, "기관(억)": -30},
                {"티커": "000002", "3일 점수": 72, "외인(억)": 40, "기관(억)": 35},
            ]
        )
    )
    assert ranked.iloc[0]["티커"] == "000002"


def test_kr_partial_tp1_sells_half_and_converts_remainder_to_breakeven_runner(tmp_path):
    path = tmp_path / "kr_tp1.json"
    cands = candidate()
    day1 = update_account(TRADE_DATE, cands, FakeStockApi({}), path, enable_partial_tp=True)
    orig_shares = day1["holdings"]["005930"]["shares"]
    orig_target = float(day1["holdings"]["005930"]["target_price"])
    assert orig_shares >= 2

    # TP1 target hit -> sells 50% and keeps remaining 50% as breakeven+tax runner!
    day2 = update_account(
        "20261215",
        pd.DataFrame(),
        FakeStockApi({"005930": bar(opening=orig_target - 10, high=orig_target + 20, low=orig_target - 15, close=orig_target + 10)}),
        path,
        enable_partial_tp=True,
    )
    assert "005930" in day2["holdings"]
    runner = day2["holdings"]["005930"]
    assert runner["tp1_taken"] is True
    assert runner["shares"] == orig_shares - (orig_shares // 2)
    assert runner["stop_price"] >= runner["buy_price"] * 1.005
    assert runner["target_price"] > orig_target
    assert day2["closed_trades"][-1]["reason"] == "분할익절(TP1)"

    # Runner hits expanded TP2 target -> closes remaining 50% cleanly
    tp2 = runner["target_price"]
    day3 = update_account(
        "20261216",
        pd.DataFrame(),
        FakeStockApi({"005930": bar(opening=tp2 - 5, high=tp2 + 15, low=tp2 - 10, close=tp2 + 10)}),
        path,
        enable_partial_tp=True,
    )
    assert "005930" not in day3["holdings"]
    assert len(day3["closed_trades"]) == 2
    assert day3["closed_trades"][-1]["reason"] == "목표익절"

@pytest.fixture(autouse=True)
def simulated_approval(monkeypatch):
    """These tests check accounting, fees and order sequencing after a valid decision."""
    import paper_trader as paper
    from ai_decider import AIDecision
    def approve(**kw):
        verdict = dict(status="ok",approved=True,score=88)
        return AIDecision(True,88,"fixture","mock-astra",False,dict(gpt_primary=verdict,gpt_shadow=verdict))
    monkeypatch.setattr(paper,"evaluate_trade_candidate_sync",approve)
    monkeypatch.setattr(paper,"evaluate_gpt_exit_candidate_sync",approve)

    from functools import partial
    monkeypatch.setitem(globals(),"update_account",partial(paper.update_account,ai_evaluator=approve))
