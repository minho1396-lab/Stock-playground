import pytest

from live_market_tracker import (
    fetch_live_bot_prices,
    search_symbol_live,
)


def test_search_symbol_live_resolves_korean_names_without_us_fallback():
    # Built-in 30 Korean leaders resolve offline cleanly
    kakao = search_symbol_live("카카오", allow_network=False)
    assert kakao is not None
    assert kakao["tv"] == "KRX:035720"
    assert kakao["data"] == "035720.KS"
    assert kakao["currency"] == "KRW"

    celltrion = search_symbol_live("셀트리온", allow_network=False)
    assert celltrion is not None
    assert celltrion["tv"] == "KRX:068270"

    btc = search_symbol_live("비트코인", allow_network=False)
    assert btc is not None
    assert btc["tv"] == "UPBIT:BTCKRW"

    # Unknown Hangul text NEVER gets sent as a broken US symbol
    assert search_symbol_live("존재하지않는종목테스트", allow_network=False) is None


def test_search_symbol_live_uses_naver_autocomplete_for_unlisted_korean_stock():
    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "items": [
                    {
                        "code": "293490",
                        "name": "카카오게임즈",
                        "typeCode": "KOSDAQ",
                        "nationCode": "KOR",
                        "category": "stock",
                    }
                ]
            }

    class FakeSession:
        def get(self, url, **kwargs):
            return FakeResp()

    hit = search_symbol_live("카카오게임즈", session=FakeSession(), allow_network=True)
    assert hit is not None
    assert hit["tv"] == "KRX:293490"
    assert hit["data"] == "293490.KQ"
    assert hit["name"] == "카카오게임즈"


def test_fetch_live_bot_prices_parses_upbit_and_krx_quotes():
    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    class FakeUpbitSession:
        def get(self, url, **kwargs):
            return FakeResp(
                [
                    {"market": "KRW-BTC", "trade_price": 135000000.0, "signed_change_rate": 0.025},
                    {"market": "KRW-ETH", "trade_price": 4800000.0, "signed_change_rate": -0.012},
                ]
            )

    upbit_quotes = fetch_live_bot_prices("UPBIT", ["KRW-BTC", "KRW-ETH"], session=FakeUpbitSession())
    assert upbit_quotes["KRW-BTC"].price == pytest.approx(135000000.0)
    assert upbit_quotes["KRW-BTC"].change_pct == pytest.approx(2.5)
    assert upbit_quotes["KRW-ETH"].change_pct == pytest.approx(-1.2)

    class FakeNaverSession:
        def get(self, url, **kwargs):
            return FakeResp(
                {
                    "closePrice": "183,900",
                    "fluctuationsRatio": "1.71",
                    "marketStatus": "CLOSE",
                }
            )

    kr_quotes = fetch_live_bot_prices("KRX", ["005930"], session=FakeNaverSession())
    assert kr_quotes["005930"].price == pytest.approx(183900.0)
    assert kr_quotes["005930"].change_pct == pytest.approx(1.71)
