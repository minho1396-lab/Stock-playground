import os
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

os.environ["WEBHOOK_SECRET"] = "test-secret-for-webhook-tests-123456789"
os.environ["LIVE_TRADING"] = "false"
os.environ["AI_ENABLED"] = "false"

from app import _parse_cnn_fear_and_greed, _render_paper_dashboard, app

client = TestClient(app)


def test_parse_cnn_fear_and_greed_payload():
    payload = {
        "fear_and_greed": {
            "score": 24.5,
            "rating": "extreme fear",
            "timestamp": "2026-12-11T23:59:50+00:00",
        }
    }

    assert _parse_cnn_fear_and_greed(payload) == (
        24.5,
        "extreme fear",
        "2026-12-11",
    )


def test_parse_cnn_fear_and_greed_rejects_out_of_range_score():
    payload = {
        "fear_and_greed": {
            "score": 101,
            "rating": "extreme greed",
            "timestamp": "2026-12-11T23:59:50+00:00",
        }
    }

    with pytest.raises(ValueError, match="유효 범위"):
        _parse_cnn_fear_and_greed(payload)


def test_invalid_secret_is_rejected():
    response = client.post(
        "/webhook/tradingview",
        json={"secret": "wrong", "action": "BUY", "symbol": "AAPL", "price": 200},
    )
    assert response.status_code == 401


def test_dry_run_buy_is_accepted():
    response = client.post(
        "/webhook/tradingview",
        json={
            "secret": "test-secret-for-webhook-tests-123456789",
            "action": "BUY",
            "symbol": "AAPL",
            "price": 200,
        },
    )
    assert response.status_code == 200
    assert response.json()["accepted"] is True
    assert response.json()["dry_run"] is True


def test_duplicate_event_is_rejected():
    payload = {
        "secret": "test-secret-for-webhook-tests-123456789",
        "action": "BUY",
        "symbol": "MSFT",
        "price": 400,
    }
    first = client.post("/webhook/tradingview", json=payload)
    second = client.post("/webhook/tradingview", json=payload)
    assert first.json()["accepted"] is True
    assert second.json()["duplicate"] is True


def test_live_orders_are_blocked(monkeypatch):
    monkeypatch.setenv("LIVE_TRADING", "true")
    response = client.post(
        "/webhook/tradingview",
        json={
            "secret": "test-secret-for-webhook-tests-123456789",
            "action": "BUY",
            "symbol": "NVDA",
            "price": 100,
            "event_id": "live-mode-test",
        },
    )
    assert response.status_code == 200
    assert response.json()["accepted"] is False
    assert "Kiwoom API adapter is verified" in response.json()["reason"]


@pytest.mark.parametrize(
    ("title", "chart_exchange", "expected_log_number_format"),
    [
        ("민호봇 가상투자 (한국주식)", "KRX", "%,.0f"),
        ("민호봇 가상투자 (가상화폐)", "UPBIT", "%,.8f"),
    ],
)
def test_paper_dashboard_is_read_only_and_formats_trade_logs(
    title, chart_exchange, expected_log_number_format
):
    st = MagicMock()
    st.columns.side_effect = lambda count: [MagicMock() for _ in range(count)]
    st.column_config.NumberColumn.side_effect = lambda **kwargs: kwargs["format"]
    account = {
        "history": [],
        "holdings": {},
        "closed_trades": [],
        "trade_logs": [
            {
                "timestamp": "2026-12-14T09:00:00+09:00",
                "side": "매수",
                "ticker": "005930",
                "name": "삼성전자",
                "fill_price": 70000,
                "quantity": 1,
                "amount": 70000,
                "fee_tax": 10,
                "reason": "테스트",
                "realized_pnl": None,
                "return_pct": None,
            }
        ],
        "cash": 10_000_000,
        "last_updated_date": None,
    }

    _render_paper_dashboard(
        st,
        title=title,
        start_date_label="2026.12.12",
        chart_exchange=chart_exchange,
        account_loader=lambda: account,
    )

    st.button.assert_not_called()
    st.checkbox.assert_not_called()
    columns = st.dataframe.call_args.kwargs["column_config"]
    assert columns["체결가"] == expected_log_number_format
    assert columns["수량"] == expected_log_number_format
