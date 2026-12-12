import pandas as pd

from scan_presentation import add_scan_presentation_columns


def test_scan_presentation_adds_reason_and_tradingview_url():
    results = pd.DataFrame(
        [
            {
                "티커": "005930",
                "현재가": 100_000,
                "RSI14": 28.0,
                "외인(억)": 120,
                "기관(억)": -15,
                "추천손절(-2ATR)": 90_000,
                "1차익절(+3ATR)": 115_000,
            }
        ]
    )

    presented = add_scan_presentation_columns(results)

    reason = presented.loc[0, "추천 사유"]
    assert "외인 +120억 순매수" in reason
    assert "기관 -15억 순매도" in reason
    assert "RSI14 28.0 (과매도)" in reason
    assert "손익비 1.50:1" in reason
    assert presented.loc[0, "차트"] == (
        "https://www.tradingview.com/chart/?symbol=KRX:005930"
    )


def test_recommendation_reason_labels_pullback_rsi():
    row = pd.DataFrame(
        [
            {
                "티커": "000660",
                "현재가": 100,
                "RSI14": 42.0,
                "외인(억)": 0,
                "기관(억)": 0,
                "추천손절(-2ATR)": 90,
                "1차익절(+3ATR)": 115,
            }
        ]
    )

    presented = add_scan_presentation_columns(row)

    assert "RSI14 42.0 (눌림·반등 구간)" in presented.loc[0, "추천 사유"]


def test_empty_scan_results_still_have_display_columns():
    presented = add_scan_presentation_columns(pd.DataFrame())

    assert "추천 사유" in presented.columns
    assert "차트" in presented.columns
    assert presented.empty
