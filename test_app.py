import os

import pytest
from fastapi.testclient import TestClient

os.environ["WEBHOOK_SECRET"] = "test-secret-for-webhook-tests-123456789"
os.environ["LIVE_TRADING"] = "false"
os.environ["AI_ENABLED"] = "false"

from app import (
    TRADINGVIEW_WATCHLIST,
    _build_bot_holdings_watchlist,
    _build_tv_heatmap_html,
    _build_tv_superchart_html,
    _build_tv_ta_gauge_html,
    _build_tv_ticker_tape_html,
    _parse_cnn_fear_and_greed,
    _resolve_symbol_query,
    _summarize_bot_account,
    _tradingview_chart_url,
    app,
)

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
    monkeypatch.delenv("KIS_APP_KEY", raising=False)
    monkeypatch.delenv("KIS_APP_SECRET", raising=False)
    monkeypatch.delenv("KIS_ACCOUNT_NO", raising=False)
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
    assert "Kiwoom API adapter" in response.json()["reason"]


def test_tradingview_chart_url_supports_kr_us_and_upbit():
    assert _tradingview_chart_url("KRX", "005930") == (
        "https://www.tradingview.com/chart/?symbol=KRX:005930"
    )
    assert _tradingview_chart_url("US", "NVDA") == (
        "https://www.tradingview.com/chart/?symbol=NVDA"
    )
    assert _tradingview_chart_url("UPBIT", "KRW-BTC") == (
        "https://www.tradingview.com/chart/?symbol=UPBIT:BTCKRW"
    )


def test_summarize_bot_account_computes_return_and_counts():
    summary = _summarize_bot_account(
        lambda: {
            "initial_capital": 10_000.0,
            "cash": 4_000.0,
            "holdings": {"NVDA": {}},
            "closed_trades": [{"realized_pnl": 200.0}],
            "history": [{"date": "20261218", "equity": 10_500.0}],
            "last_updated_date": "20261218",
        },
        default_initial=10_000.0,
        currency="USD",
    )
    assert summary["ok"] is True
    assert summary["equity"] == pytest.approx(10_500.0)
    assert summary["return_pct"] == pytest.approx(5.0)
    assert summary["holdings_count"] == 1
    assert summary["last_updated"] == "20261218"


def test_tradingview_terminal_widgets_use_native_dark_embeds():
    tape = _build_tv_ticker_tape_html()
    assert "embed-widget-ticker-tape.js" in tape
    assert '"colorTheme": "dark"' in tape
    assert "UPBIT:BTCKRW" in tape
    assert "AMEX:EWY" in tape
    assert "KRX:" not in tape

    chart = _build_tv_superchart_html("NASDAQ:NVDA", interval="D", height=680)
    assert "embed-widget-advanced-chart.js" in chart
    assert '"symbol": "NASDAQ:NVDA"' in chart
    assert '"hide_side_toolbar": false' in chart
    assert '"backgroundColor": "#131722"' in chart

    gauge = _build_tv_ta_gauge_html("UPBIT:BTCKRW")
    assert "embed-widget-technical-analysis.js" in gauge
    assert '"symbol": "UPBIT:BTCKRW"' in gauge

    heatmap = _build_tv_heatmap_html()
    assert "embed-widget-stock-heatmap.js" in heatmap
    assert "SPX500" in heatmap
    assert set(TRADINGVIEW_WATCHLIST.keys()) == {"🇺🇸 미국주식", "🪙 코인", "🇰🇷 한국주식"}


def test_resolve_symbol_query_supports_korean_names_coins_and_tickers():
    assert _resolve_symbol_query("삼성전자", allow_network=False)["tv"] == "KRX:005930"
    assert _resolve_symbol_query("카카오", allow_network=False)["tv"] == "KRX:035720"
    assert _resolve_symbol_query("셀트리온", allow_network=False)["tv"] == "KRX:068270"
    assert _resolve_symbol_query("비트코인", allow_network=False)["tv"] == "UPBIT:BTCKRW"
    assert _resolve_symbol_query("btc", allow_network=False)["tv"] == "UPBIT:BTCKRW"
    assert _resolve_symbol_query("000660", allow_network=False)["tv"] == "KRX:000660"
    assert _resolve_symbol_query("AMD", allow_network=False)["tv"] == "AMD"
    assert _resolve_symbol_query("존재하지않는종목", allow_network=False) is None
    assert _resolve_symbol_query("   ", allow_network=False) is None


def test_build_bot_holdings_watchlist_maps_all_three_bots():
    wl = _build_bot_holdings_watchlist(
        kr_account={
            "holdings": {
                "005930": {"name": "삼성전자", "buy_price": 80000, "stop_price": 76000, "target_price": 88000},
                "196170": {"name": "알테오젠", "buy_price": 300000, "stop_price": 280000, "target_price": 340000},
            }
        },
        us_account={
            "holdings": {
                "NVDA": {"name": "엔비디아", "buy_price": 140.0, "stop_price": 130.0, "target_price": 160.0},
                "CRWD": {"name": "크라우드스트라이크", "buy_price": 350.0, "stop_price": 330.0, "target_price": 390.0},
            }
        },
        coin_account={
            "holdings": {
                "KRW-PIEVERSE": {"name": "파이버스", "buy_price": 5990.0, "stop_price": 5930.0, "target_price": 6088.0},
                "KRW-ETH": {"name": "이더리움", "buy_price": 4500000.0, "stop_price": 4400000.0, "target_price": 4650000.0},
            }
        },
    )
    assert len(wl["🇰🇷 한국주식"]) == 2
    assert wl["🇰🇷 한국주식"][0]["tv"] == "KRX:005930"
    assert wl["🇰🇷 한국주식"][0]["data"] == "005930.KS"
    assert wl["🇰🇷 한국주식"][1]["data"] == "196170.KQ"

    assert len(wl["🇺🇸 미국주식"]) == 2
    assert wl["🇺🇸 미국주식"][0]["tv"] == "NASDAQ:NVDA"
    assert wl["🇺🇸 미국주식"][1]["tv"] == "CRWD"

    assert len(wl["🪙 코인"]) == 2
    assert wl["🪙 코인"][0]["tv"] == "UPBIT:PIEVERSEKRW"
    assert wl["🪙 코인"][0]["data"] == "KRW-PIEVERSE"
    assert wl["🪙 코인"][0]["is_holding"] is True


def test_security_headers_and_disabled_api_docs():
    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 404
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 404
    assert docs_resp.headers.get("x-content-type-options") == "nosniff"
    assert docs_resp.headers.get("x-frame-options") == "DENY"
    assert docs_resp.headers.get("referrer-policy") == "no-referrer"
    assert docs_resp.headers.get("cache-control") == "no-store"


def test_webhook_respects_kill_switch(monkeypatch):
    monkeypatch.setenv("TRADING_KILL_SWITCH", "true")
    response = client.post(
        "/webhook/tradingview",
        json={
            "secret": "test-secret-for-webhook-tests-123456789",
            "action": "BUY",
            "symbol": "TSLA",
            "price": 250,
            "event_id": "kill-switch-test-1",
        },
    )
    assert response.status_code == 200
    assert response.json()["accepted"] is False
    assert "Kill switch" in response.json()["reason"]


def test_error_sanitizer_and_security_posture():
    from pathlib import Path
    from app import _constant_time_equals, _evaluate_security_posture, _sanitize_error_message

    assert _constant_time_equals("abc123", "abc123") is True
    assert _constant_time_equals("abc123", "abc124") is False

    raw = "HTTP 401 Bearer eyJhbGciOiJIUzI1NiJ9.abcdef with AQ.Ab8RN6JxdVfFTQDN054fQJnZ and appsecret=mySecret999"
    cleaned = _sanitize_error_message(raw)
    assert "eyJhbGci" not in cleaned
    assert "AQ.Ab8RN6" not in cleaned
    assert "mySecret999" not in cleaned
    assert "[REDACTED_TOKEN]" in cleaned
    assert "[REDACTED_GEMINI_KEY]" in cleaned

    posture = _evaluate_security_posture()
    assert len(posture) == 6
    assert all({"보안 항목", "상태", "권장 조치"}.issubset(row.keys()) for row in posture)

    cfg = (Path(__file__).with_name(".streamlit") / "config.toml").read_text(encoding="utf-8")
    assert "enableXsrfProtection = true" in cfg
    assert "showErrorDetails = false" in cfg

    gi = Path(__file__).with_name(".gitignore").read_text(encoding="utf-8")
    for sensitive in (".env", "data/us_paper.json", "data/upbit_realtime_status.json", "data/upbit_regime_cache.json"):
        assert sensitive in gi


def test_streamlit_app_discovery_keeps_script_mode():
    from pathlib import Path
    try:
        from streamlit.web.server.app_discovery import discover_asgi_app
    except ImportError:
        return
    result = discover_asgi_app(Path(__file__).with_name("app.py"))
    assert result.is_asgi_app is False, (
        f"app.py must run as a Streamlit script, not ASGI mode (detected {result.import_string})"
    )


def test_app_py_has_no_undefined_global_names():
    import ast
    import builtins
    from pathlib import Path

    src = Path(__file__).with_name("app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    defined = set(dir(builtins)) | {"__file__", "__name__"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)

    missing = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id not in defined
    }
    assert missing == set(), f"Undefined names in app.py: {sorted(missing)}"

