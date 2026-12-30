import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from market_briefing import (
    _clean_classifications,
    fetch_market_briefing,
    _quote_from_closes,
    _summarize_breadth,
    _top_sector_performance,
)


def test_quote_calculates_change_and_twenty_day_trend():
    closes = pd.Series(range(100, 121))

    quote = _quote_from_closes(closes, include_sma20=True)

    assert quote.close == 120.0
    assert quote.change_pct == pytest.approx((120 / 119 - 1) * 100)
    assert quote.above_sma20 is True


def test_quote_rejects_too_little_history_for_trend():
    with pytest.raises(ValueError, match="21개 미만"):
        _quote_from_closes(pd.Series([100.0, 101.0]), include_sma20=True)


def test_market_breadth_counts_advancers_decliners_and_flats():
    frame = pd.DataFrame({"등락률": [1.0, -0.5, 0.0, 2.0]})

    breadth = _summarize_breadth([frame], ("KOSPI",))

    assert (breadth.advancing, breadth.declining, breadth.unchanged) == (2, 1, 1)
    assert breadth.advance_ratio == pytest.approx(2 / 3)


def test_top_sectors_use_market_cap_weighted_returns():
    frame = pd.DataFrame(
        {
            "종목명": ["A", "B", "C"],
            "업종명": ["반도체", "반도체", "은행"],
            "등락률": [10.0, 0.0, 5.0],
            "시가총액": [100.0, 300.0, 200.0],
        }
    )

    leaders = _top_sector_performance([_clean_classifications(frame)])

    assert leaders[0].name == "은행"
    assert leaders[0].change_pct == pytest.approx(5.0)
    assert leaders[1].name == "반도체"
    assert leaders[1].change_pct == pytest.approx(2.5)


def test_briefing_keeps_other_indicators_when_sources_fail(monkeypatch):
    def index_history(code,day):
        if code=="001":
            raise RuntimeError("KOSPI unavailable")
        return pd.DataFrame({"close":range(100,121)})

    def sector_classifications(day,saved_only):
        return pd.DataFrame({"시장":["KOSDAQ","KOSDAQ"],"종목명":["A","B"],
            "업종명":["반도체","은행"],"등락률":[1.,-1.],"시가총액":[1e8,1e8]})

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            assert kwargs["period"] == "1mo"
            return pd.DataFrame(
                {"Close": [100.0, 101.0]},
                index=pd.date_range("2026-12-10", periods=2),
            )

    fake_stock = SimpleNamespace(index=index_history,market_table=sector_classifications)
    monkeypatch.setattr("market_briefing.get_market",lambda:fake_stock)
    day=SimpleNamespace(bizdate="20261211")
    flows=SimpleNamespace(kospi=day,kosdaq=day,total_foreign_eok=None,
                          total_institution_eok=2.,total_individual_eok=1.)
    monkeypatch.setattr("market_briefing.fetch_realtime_kr_flows",lambda:flows)
    monkeypatch.setitem(
        sys.modules,
        "yfinance",
        SimpleNamespace(Ticker=FakeTicker),
    )

    briefing = fetch_market_briefing("20261211")

    assert briefing.quotes["kospi"] is None
    assert briefing.quotes["kosdaq"].close == 120.0
    assert briefing.quotes["usdkrw"].close == 101.0
    assert briefing.flows_eok["외국인"] is None
    assert briefing.flows_eok["기관"] == 2.0
    assert briefing.breadth.advancing == 1
    assert briefing.markets == ("KOSDAQ",)
    assert briefing.sectors[0].name == "반도체"


def test_briefing_survives_kiwoom_unavailable(monkeypatch):
    def missing():
        raise RuntimeError("offline")
    monkeypatch.setattr("market_briefing.get_market",missing)
    monkeypatch.setattr("market_briefing.fetch_realtime_kr_flows",missing)
    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            return pd.DataFrame(
                {"Close": [1400.0, 1410.0]},
                index=pd.date_range("2026-12-23", periods=2),
            )

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=FakeTicker))

    briefing = fetch_market_briefing("20261224")

    assert briefing.quotes["kospi"] is None
    assert briefing.quotes["usdkrw"].close == 1410.0
    assert briefing.flows_eok["외국인"] is None
    assert briefing.breadth is None
