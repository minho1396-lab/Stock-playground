import pytest

from kr_realtime_flow import (
    fetch_realtime_kr_flows,
    fetch_stock_realtime_flow,
    parse_index_flow,
    parse_stock_realtime_flow,
)


def test_parse_index_flow_parses_signed_commas_and_basic_info():
    snap = parse_index_flow(
        "KOSPI",
        {
            "bizdate": "20261224",
            "foreignValue": "-4,089",
            "institutionalValue": "+15,420",
            "personalValue": "-11,802",
        },
        {
            "closePrice": "5,246.43",
            "fluctuationsRatio": "0.44",
            "marketStatus": "OPEN",
            "localTradedAt": "2026-12-24T10:30:00+09:00",
        },
    )
    assert snap.market == "KOSPI"
    assert snap.foreign_eok == pytest.approx(-4089.0)
    assert snap.institution_eok == pytest.approx(15420.0)
    assert snap.individual_eok == pytest.approx(-11802.0)
    assert snap.close == pytest.approx(5246.43)
    assert snap.change_pct == pytest.approx(0.44)
    assert snap.market_status == "OPEN"


def test_fetch_realtime_kr_flows_aggregates_kospi_and_kosdaq():
    class FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    class FakeSession:
        def get(self, url, **kwargs):
            if "KOSPI/trend" in url:
                return FakeResp(
                    {
                        "bizdate": "20261224",
                        "foreignValue": "+1,200",
                        "institutionalValue": "+800",
                        "personalValue": "-2,000",
                    }
                )
            if "KOSDAQ/trend" in url:
                return FakeResp(
                    {
                        "bizdate": "20261224",
                        "foreignValue": "+300",
                        "institutionalValue": "-100",
                        "personalValue": "-200",
                    }
                )
            if "KOSPI/integration" in url:
                return FakeResp(
                    {
                        "upDownStockInfo": {
                            "upperCount": "5",
                            "riseCount": "495",
                            "lowerCount": "2",
                            "fallCount": "348",
                            "steadyCount": "70",
                        },
                        "programTrendInfo": {"indexTotalReal": "+2,150"},
                    }
                )
            if "KOSDAQ/integration" in url:
                return FakeResp(
                    {
                        "upDownStockInfo": {
                            "upperCount": "3",
                            "riseCount": "797",
                            "lowerCount": "1",
                            "fallCount": "799",
                            "steadyCount": "110",
                        },
                        "programTrendInfo": {"indexTotalReal": "-350"},
                    }
                )
            return FakeResp(
                {
                    "closePrice": "2,600.00",
                    "fluctuationsRatio": "0.50",
                    "marketStatus": "OPEN",
                }
            )

    flows = fetch_realtime_kr_flows(session=FakeSession())
    assert flows.total_foreign_eok == pytest.approx(1500.0)
    assert flows.total_institution_eok == pytest.approx(700.0)
    assert flows.total_individual_eok == pytest.approx(-2200.0)
    assert flows.total_program_eok == pytest.approx(1800.0)
    assert flows.total_rising == 1300
    assert flows.total_falling == 1150
    assert flows.total_steady == 180
    assert flows.kospi is not None and flows.kosdaq is not None


def test_parse_and_fetch_stock_realtime_flow():
    class FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    class FakeSession:
        def get(self, url, **kwargs):
            if "/integration" in url:
                return FakeResp(
                    {
                        "stockName": "삼성전자",
                        "dealTrendInfos": [
                            {
                                "bizdate": "20261224",
                                "closePrice": "183,800",
                                "foreignerPureBuyQuant": "+918,557",
                                "organPureBuyQuant": "+1,333,235",
                                "individualPureBuyQuant": "-2,284,593",
                                "foreignerHoldRatio": "45.56%",
                            }
                        ],
                    }
                )
            return FakeResp(
                {
                    "stockName": "삼성전자",
                    "closePrice": "183,800",
                    "fluctuationsRatio": "1.66",
                    "marketStatus": "OPEN",
                    "localTradedAt": "2026-12-24T14:20:00+09:00",
                }
            )

    flow = fetch_stock_realtime_flow("KRX:005930", session=FakeSession())
    assert flow.code == "005930"
    assert flow.name == "삼성전자"
    assert flow.price == pytest.approx(183800.0)
    assert flow.rows[0].foreign_qty == 918557
    assert flow.rows[0].institution_qty == 1333235
    assert flow.rows[0].foreign_hold_ratio == "45.56%"

    parsed = parse_stock_realtime_flow("005930", {"stockName": "삼성전자", "dealTrendInfos": []})
    assert parsed.rows == ()
