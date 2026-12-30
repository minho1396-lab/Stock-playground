import numpy as np
import pandas as pd
import pytest

from kr_swing_scanner import (
    ScannerConfig,
    _format_alert,
    _report_no_results,
    add_indicators,
    find_swing_candidate,
    get_recent_business_day,
    get_recent_supply_start,
    send_telegram,
)


def test_add_indicators_returns_finite_rsi_for_uninterrupted_rise():
    close = np.arange(100.0, 180.0)
    frame = pd.DataFrame(
        {
            "시가": close - 0.5,
            "고가": close + 1.0,
            "저가": close - 1.0,
            "종가": close,
            "거래량": np.full(close.size, 1000),
        }
    )

    result = add_indicators(frame)

    assert result["RSI14"].iloc[-1] == pytest.approx(100.0)
    assert np.isfinite(result["ATR14"].iloc[-1])


def test_find_swing_candidate_returns_levels_for_valid_pullback_bounce():
    close = np.arange(100.0, 170.0)
    frame = pd.DataFrame(
        {
            "시가": close - 1.0,
            "고가": close + 2.0,
            "저가": close - 2.0,
            "종가": close,
            "거래량": np.full(close.size, 1000),
        }
    )
    frame.loc[65, "고가"] = 166.0
    frame.loc[65, "저가"] = 150.0
    frame.loc[65, "거래량"] = 1500
    frame.loc[68, ["시가", "고가", "저가", "종가"]] = [160.0, 162.0, 159.0, 161.0]
    frame.loc[69, ["시가", "고가", "저가", "종가"]] = [168.0, 171.0, 167.0, 169.0]
    frame.loc[69, "거래량"] = 2000

    result = find_swing_candidate(
        ticker="005930",
        name="테스트",
        data=frame,
        foreign_net_value=500_000_000,
        institution_net_value=300_000_000,
        config=ScannerConfig(),
    )

    assert result is not None
    assert result["티커"] == "005930"
    assert result["외인(억)"] == 5
    assert result["기관(억)"] == 3
    assert result["등락률(%)"] == pytest.approx(
        (frame.loc[69, "종가"] / frame.loc[68, "종가"] - 1.0) * 100.0,
        abs=0.01,
    )
    assert result["추천손절(-2ATR)"] < result["현재가"] < result["1차익절(+3ATR)"]


def test_find_swing_candidate_skips_insufficient_history():
    frame = pd.DataFrame(
        {
            "시가": [10.0] * 69,
            "고가": [11.0] * 69,
            "저가": [9.0] * 69,
            "종가": [10.0] * 69,
            "거래량": [1000] * 69,
        }
    )

    assert (
        find_swing_candidate("005930", "테스트", frame, 1, 1, ScannerConfig())
        is None
    )


def test_config_requires_both_telegram_values():
    with pytest.raises(ValueError, match="모두 설정"):
        ScannerConfig(telegram_token="token")


def test_telegram_failure_is_not_silently_ignored(monkeypatch):
    class FailedResponse:
        def raise_for_status(self):
            raise RuntimeError("HTTP failure")

    monkeypatch.setattr(
        "kr_swing_scanner.requests.post",
        lambda *args, **kwargs: FailedResponse(),
    )
    config = ScannerConfig(telegram_token="token", telegram_chat_id="chat")

    with pytest.raises(RuntimeError, match="HTTP failure"):
        send_telegram("test", config)


def test_alert_is_plain_text_and_contains_levels():
    result = pd.DataFrame(
        [
            {
                "종목명": "테스트",
                "티커": "005930",
                "현재가": 70000,
                "RSI14": 42.0,
                "외인(억)": 10,
                "기관(억)": 3,
                "추천손절(-2ATR)": 68000,
                "1차익절(+3ATR)": 73000,
            }
        ]
    )

    message = _format_alert("20261212", result)

    assert message.startswith("[민호 놀이터]")
    assert "테스트 (005930)" in message
    assert "참고 손절가(-2ATR): 68,000원" in message


def test_no_results_telegram_alert_starts_with_brand(monkeypatch):
    sent_messages = []
    monkeypatch.setattr(
        "kr_swing_scanner.send_telegram",
        lambda message, config: sent_messages.append(message),
    )

    result = _report_no_results("20261212", ScannerConfig(), send_alert=True)

    assert result.empty
    assert sent_messages[0].startswith("[민호 놀이터]")


def test_recent_business_day_uses_stock_api():
    class StockApi:
        @staticmethod
        def get_nearest_business_day_in_a_week():
            return "20261211"

    assert get_recent_business_day(StockApi()) == "20261211"


def test_supply_start_fails_clearly_if_market_calendar_is_empty(monkeypatch):
    class EmptyStockApi:
        @staticmethod
        def get_market_ohlcv(*args):
            return pd.DataFrame()

    monkeypatch.setattr(
        "kr_swing_scanner._get_stock_api",
        lambda: EmptyStockApi(),
    )

    with pytest.raises(RuntimeError, match="거래일 데이터를 찾지 못했습니다"):
        get_recent_supply_start("20261212", 5)


def test_scanner_requires_kiwoom_quotes(monkeypatch):
    monkeypatch.setattr("kiwoom_market._instance",None)
    for key in ("KIWOOM_APP_KEY","KIWOOM_APP_SECRET","KIWOOM_SECRET_KEY"):
        monkeypatch.delenv(key,raising=False)
    from kr_swing_scanner import run_scanner

    with pytest.raises(RuntimeError, match="키움 시세용 앱 키"):
        run_scanner(ScannerConfig(), end_date="20261211", send_alert=False)
