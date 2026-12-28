import asyncio
import hmac
import html
import json
import logging
import os
import re
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from plotly.subplots import make_subplots

from ai_decider import (
    evaluate_trade_candidate_sync,
    evaluate_gpt_swing_screener_candidate_sync,
    get_gemini_quota_status,
    get_gpt_quota_status,
    resolve_gemini_model,
)
from broker_adapters import (
    KISBrokerAdapter,
    KiwoomBrokerAdapter,
    OrderGuard,
    RiskGuardConfig,
    UpbitBrokerAdapter,
    resolve_stock_broker,
)
from live_executor import (
    execute_signal_order,
    get_execution_status,
    set_ui_kill_switch,
)
from security_guard import (
    append_security_event,
    check_auth_lockout,
    get_recent_security_events,
    record_auth_failure,
    reset_auth_failures,
)
from kr_fast_scanner import (
    KR_LEADER_UNIVERSE,
    KRFast3DayConfig,
    format_kr_3day_alert,
    run_kr_fast_3day_scanner,
)
from kr_realtime_flow import (
    RealtimeKRFlows,
    fetch_realtime_kr_flows,
    fetch_stock_realtime_flow,
)
from kr_swing_scanner import (
    ScannerConfig,
    _format_alert,
    get_recent_business_day,
    run_scanner,
    send_telegram,
)
from live_market_tracker import (
    LiveQuote,
    fetch_live_bot_prices,
    fetch_live_ohlcv,
    fetch_live_ticker_ribbon,
    fetch_sector_heatmap_data,
    get_market_session_badges,
    search_symbol_live,
)
from market_briefing import MarketBriefing, fetch_market_briefing
from models import OrderResult, WebhookEvent
from quant_ml_engine import (
    ALL_MODEL_FEATURES,
    HAS_LIGHTGBM,
    QuantMLConfig,
    VERIFIED_QUANT_SOURCES,
    load_saved_ml_report,
    train_market_model_live,
)
from paper_trader import (
    INITIAL_CAPITAL,
    load_account,
    reset_account,
    run_daily_update,
)
from rate_spread import RateSpread, fetch_rate_spread
from scan_presentation import add_scan_presentation_columns
from tv_strategies import (
    TVConfluenceResult,
    TradeSignalPoint,
    analyze_tv_strategies,
    extract_numbered_trade_points,
)
from upbit_paper_trader import (
    KST,
    UpbitPublicAPI,
    load_account as load_upbit_account,
    reset_account as reset_upbit_account,
    run_daily_update as run_upbit_daily_update,
)
from upbit_realtime_scalper import (
    load_realtime_status,
    run_hybrid_once_sync,
)
from us_paper_trader import (
    INITIAL_CAPITAL as US_INITIAL_CAPITAL,
    USMarketDataAPI,
    load_account as load_us_account,
    reset_account as reset_us_account,
    run_daily_update as run_us_daily_update,
)
from us_stock_scanner import (
    US_SCAN_UNIVERSE,
    USScannerConfig,
    format_us_scan_alert,
    run_us_scanner,
)
from strategy_feedback import summarize_gpt_shadow_outcomes

MODERN_PINE_PATH = (
    Path(__file__).parent
    / "Pine Script 최신 멀티전략 (SMC+Squeeze+SuperTrend+UTBot).pine"
)

load_dotenv(Path(__file__).with_name(".env"))

LOGGER = logging.getLogger(__name__)
CNN_FEAR_AND_GREED_URL = (
    "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
)
CNN_FEAR_AND_GREED_LABELS = {
    "extreme fear": ("극단적 공포", "fear"),
    "fear": ("공포", "fear"),
    "neutral": ("중립", "neutral"),
    "greed": ("탐욕", "greed"),
    "extreme greed": ("극단적 탐욕", "greed"),
}

TRADINGVIEW_ECONOMIC_CALENDAR_HTML = """
<!doctype html>
<html>
<head>
  <style>
    html, body {
      background: transparent;
      margin: 0;
      padding: 0;
      overflow: hidden;
      width: 100%;
      height: 460px;
    }
    .tradingview-widget-container {
      width: 100%;
      height: 460px;
      background: transparent;
    }
    .tradingview-widget-container__widget {
      width: 100%;
      height: 460px;
    }
  </style>
</head>
<body>
  <div class="tradingview-widget-container">
    <div class="tradingview-widget-container__widget"></div>
    <script
      type="text/javascript"
      src="https://s3.tradingview.com/external-embedding/embed-widget-events.js"
      async>
    {
      "colorTheme": "dark",
      "isTransparent": true,
      "width": "100%",
      "height": "460",
      "locale": "kr",
      "importanceFilter": "0,1",
      "countryFilter": "us,kr,jp,eu,cn"
    }
    </script>
  </div>
</body>
</html>
"""


TRADINGVIEW_WATCHLIST: dict[str, tuple[dict[str, str], ...]] = {
    "🇺🇸 미국주식": (
        {"tv": "NASDAQ:NVDA", "data": "NVDA", "code": "NVDA", "name": "엔비디아", "currency": "USD"},
        {"tv": "NASDAQ:TSLA", "data": "TSLA", "code": "TSLA", "name": "테슬라", "currency": "USD"},
        {"tv": "NASDAQ:AAPL", "data": "AAPL", "code": "AAPL", "name": "애플", "currency": "USD"},
        {"tv": "NASDAQ:MSFT", "data": "MSFT", "code": "MSFT", "name": "마이크로소프트", "currency": "USD"},
        {"tv": "NASDAQ:PLTR", "data": "PLTR", "code": "PLTR", "name": "팔란티어", "currency": "USD"},
        {"tv": "NASDAQ:META", "data": "META", "code": "META", "name": "메타", "currency": "USD"},
        {"tv": "NASDAQ:AMZN", "data": "AMZN", "code": "AMZN", "name": "아마존", "currency": "USD"},
        {"tv": "AMEX:SPY", "data": "SPY", "code": "SPY", "name": "S&P 500 ETF", "currency": "USD"},
        {"tv": "NASDAQ:QQQ", "data": "QQQ", "code": "QQQ", "name": "나스닥 100 ETF", "currency": "USD"},
    ),
    "🪙 코인": (
        {"tv": "UPBIT:BTCKRW", "data": "KRW-BTC", "code": "BTC", "name": "비트코인 (KRW)", "currency": "KRW"},
        {"tv": "UPBIT:ETHKRW", "data": "KRW-ETH", "code": "ETH", "name": "이더리움 (KRW)", "currency": "KRW"},
        {"tv": "UPBIT:SOLKRW", "data": "KRW-SOL", "code": "SOL", "name": "솔라나 (KRW)", "currency": "KRW"},
        {"tv": "UPBIT:XRPKRW", "data": "KRW-XRP", "code": "XRP", "name": "리플 (KRW)", "currency": "KRW"},
        {"tv": "UPBIT:DOGEKRW", "data": "KRW-DOGE", "code": "DOGE", "name": "도지코인 (KRW)", "currency": "KRW"},
        {"tv": "BINANCE:BTCUSDT", "data": "KRW-BTC", "code": "BTCUSDT", "name": "BTC / USDT", "currency": "KRW"},
    ),
    "🇰🇷 한국주식": (
        {"tv": "KRX:005930", "data": "005930.KS", "code": "005930", "name": "삼성전자", "currency": "KRW"},
        {"tv": "KRX:000660", "data": "000660.KS", "code": "000660", "name": "SK하이닉스", "currency": "KRW"},
        {"tv": "KRX:035420", "data": "035420.KS", "code": "035420", "name": "NAVER", "currency": "KRW"},
        {"tv": "KRX:005380", "data": "005380.KS", "code": "005380", "name": "현대차", "currency": "KRW"},
        {"tv": "KRX:373220", "data": "373220.KS", "code": "373220", "name": "LG에너지솔루션", "currency": "KRW"},
        {"tv": "KRX:069500", "data": "069500.KS", "code": "069500", "name": "KODEX 200", "currency": "KRW"},
    ),
}


def _build_bot_holdings_watchlist(
    kr_account: dict[str, Any] | None,
    us_account: dict[str, Any] | None,
    coin_account: dict[str, Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Build Chart-tab Watchlist dynamically from the 3 live trading bots' current holdings."""
    us_tv_lookup = {
        item["code"].upper(): item["tv"]
        for item in TRADINGVIEW_WATCHLIST["🇺🇸 미국주식"]
    }
    kr_yf_lookup = {item[0]: item[1] for item in KR_LEADER_UNIVERSE}

    us_items: list[dict[str, Any]] = []
    for raw_t, pos in (us_account or {}).get("holdings", {}).items():
        if not isinstance(pos, dict):
            continue
        code = str(raw_t).strip().upper()
        us_items.append(
            {
                "tv": us_tv_lookup.get(code, code),
                "data": code,
                "code": code,
                "name": str(pos.get("name") or code),
                "currency": "USD",
                "buy_price": float(pos.get("buy_price") or 0.0),
                "stop_price": float(pos.get("stop_price") or 0.0),
                "target_price": float(pos.get("target_price") or 0.0),
                "is_holding": True,
            }
        )

    coin_items: list[dict[str, Any]] = []
    for raw_t, pos in (coin_account or {}).get("holdings", {}).items():
        if not isinstance(pos, dict):
            continue
        market_code = str(raw_t).strip().upper()
        short_code = market_code.split("-", 1)[1] if "-" in market_code else market_code
        coin_items.append(
            {
                "tv": f"UPBIT:{short_code}KRW",
                "data": market_code if "-" in market_code else f"KRW-{short_code}",
                "code": short_code,
                "name": str(pos.get("name") or short_code),
                "currency": "KRW",
                "buy_price": float(pos.get("buy_price") or 0.0),
                "stop_price": float(pos.get("stop_price") or 0.0),
                "target_price": float(pos.get("target_price") or 0.0),
                "is_holding": True,
            }
        )

    kr_items: list[dict[str, Any]] = []
    for raw_t, pos in (kr_account or {}).get("holdings", {}).items():
        if not isinstance(pos, dict):
            continue
        code = str(raw_t).strip().zfill(6)
        kr_items.append(
            {
                "tv": f"KRX:{code}",
                "data": kr_yf_lookup.get(code, f"{code}.KS"),
                "code": code,
                "name": str(pos.get("name") or code),
                "currency": "KRW",
                "buy_price": float(pos.get("buy_price") or 0.0),
                "stop_price": float(pos.get("stop_price") or 0.0),
                "target_price": float(pos.get("target_price") or 0.0),
                "is_holding": True,
            }
        )

    return {
        "🇺🇸 미국주식": us_items,
        "🪙 코인": coin_items,
        "🇰🇷 한국주식": kr_items,
    }


def _resolve_symbol_query(query: str, *, allow_network: bool = True) -> dict[str, str] | None:
    """Resolve Korean names, US names, crypto aliases, or tickers via local universe + Naver autocomplete."""
    return search_symbol_live(query, TRADINGVIEW_WATCHLIST, allow_network=allow_network)


def _embed_html(st: Any, components: Any, markup: str, *, height: int) -> None:
    """Embed third-party HTML via st.iframe when available to avoid v1 deprecation warnings."""
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:
        components.html(markup, height=height, scrolling=False)


def _build_tv_ticker_tape_html() -> str:
    config = {
        "symbols": [
            {"proName": "NASDAQ:NVDA", "title": "NVDA"},
            {"proName": "NASDAQ:TSLA", "title": "TSLA"},
            {"proName": "NASDAQ:AAPL", "title": "AAPL"},
            {"proName": "FOREXCOM:SPXUSD", "title": "S&P 500"},
            {"proName": "FOREXCOM:NSXUSD", "title": "NASDAQ 100"},
            {"proName": "UPBIT:BTCKRW", "title": "BTC/KRW"},
            {"proName": "UPBIT:ETHKRW", "title": "ETH/KRW"},
            {"proName": "UPBIT:SOLKRW", "title": "SOL/KRW"},
            {"proName": "AMEX:EWY", "title": "한국 ETF(EWY)"},
            {"proName": "FX_IDC:USDKRW", "title": "USD/KRW"},
        ],
        "showSymbolLogo": True,
        "isTransparent": False,
        "displayMode": "compact",
        "colorTheme": "dark",
        "locale": "kr",
    }
    return f"""<!doctype html>
<html>
<head>
  <style>
    html, body {{ margin: 0; padding: 0; background: #131722; overflow: hidden; width: 100%; height: 50px; }}
  </style>
</head>
<body>
  <div class="tradingview-widget-container">
    <div class="tradingview-widget-container__widget"></div>
    <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-ticker-tape.js" async>
    {json.dumps(config, ensure_ascii=False)}
    </script>
  </div>
</body>
</html>"""


def _build_tv_superchart_html(
    tv_symbol: str,
    interval: str = "D",
    height: int = 660,
) -> str:
    config = {
        "width": "100%",
        "height": height,
        "autosize": False,
        "symbol": tv_symbol,
        "interval": interval,
        "timezone": "Asia/Seoul",
        "theme": "dark",
        "style": "1",
        "locale": "kr",
        "backgroundColor": "#131722",
        "gridColor": "rgba(42, 46, 57, 0.55)",
        "hide_top_toolbar": False,
        "hide_side_toolbar": False,
        "hide_legend": False,
        "allow_symbol_change": True,
        "save_image": True,
        "withdateranges": True,
        "calendar": False,
        "studies": ["STD;Supertrend", "STD;VWAP"],
        "support_host": "https://www.tradingview.com",
    }
    return f"""<!doctype html>
<html>
<head>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: {height}px;
      background: #131722;
      overflow: hidden;
    }}
    .tradingview-widget-container {{
      width: 100%;
      height: {height}px;
    }}
    .tradingview-widget-container__widget {{
      width: 100%;
      height: {height}px;
    }}
  </style>
</head>
<body>
  <div class="tradingview-widget-container">
    <div class="tradingview-widget-container__widget"></div>
    <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
    {json.dumps(config, ensure_ascii=False)}
    </script>
  </div>
</body>
</html>"""


def _build_tv_ta_gauge_html(
    tv_symbol: str,
    interval: str = "1D",
    height: int = 360,
) -> str:
    config = {
        "interval": interval,
        "width": "100%",
        "isTransparent": True,
        "height": height,
        "symbol": tv_symbol,
        "showIntervalTabs": True,
        "displayMode": "single",
        "locale": "kr",
        "colorTheme": "dark",
    }
    return f"""<!doctype html>
<html>
<head>
  <style>
    html, body {{ margin: 0; padding: 0; background: #131722; overflow: hidden; width: 100%; height: {height}px; }}
  </style>
</head>
<body>
  <div class="tradingview-widget-container">
    <div class="tradingview-widget-container__widget"></div>
    <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-technical-analysis.js" async>
    {json.dumps(config, ensure_ascii=False)}
    </script>
  </div>
</body>
</html>"""


def _build_tv_heatmap_html(height: int = 480) -> str:
    config = {
        "exchanges": [],
        "dataSource": "SPX500",
        "grouping": "sector",
        "blockSize": "market_cap_basic",
        "blockColor": "change",
        "locale": "kr",
        "symbolUrl": "",
        "colorTheme": "dark",
        "hasTopBar": True,
        "isDataSetEnabled": True,
        "isZoomEnabled": True,
        "hasSymbolTooltip": True,
        "isMonoSize": False,
        "width": "100%",
        "height": height,
    }
    return f"""<!doctype html>
<html>
<head>
  <style>
    html, body {{ margin: 0; padding: 0; background: #131722; overflow: hidden; width: 100%; height: {height}px; }}
  </style>
</head>
<body>
  <div class="tradingview-widget-container">
    <div class="tradingview-widget-container__widget"></div>
    <script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-stock-heatmap.js" async>
    {json.dumps(config, ensure_ascii=False)}
    </script>
  </div>
</body>
</html>"""


_SECRET_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AQ\.[A-Za-z0-9_.\-]{10,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"AIza[A-Za-z0-9_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9_.\-+/=]{12,}"), r"\1[REDACTED_TOKEN]"),
    (
        re.compile(
            r"(?i)((?:appkey|appsecret|secretkey|access[_-]?key|secret[_-]?key|secret|api[_-]?key|x-goog-api-key|token|password)\s*[:=]\s*)([^\s,;\"'&]+)"
        ),
        r"\1[REDACTED]",
    ),
)


def _constant_time_equals(candidate: str, expected: str) -> bool:
    """Compare secrets/passwords in constant time to mitigate timing attacks."""
    return hmac.compare_digest(
        str(candidate or "").encode("utf-8"),
        str(expected or "").encode("utf-8"),
    )


def _sanitize_error_message(exc: Exception | str) -> str:
    """Strip any accidentally echoed API keys, tokens, or secrets from UI error text."""
    text = str(exc or "").strip()
    for pattern, replacement in _SECRET_REDACT_PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > 260:
        text = text[:257] + "..."
    return text


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _evaluate_security_posture() -> list[dict[str, str]]:
    """Return a live structured security checklist for the dashboard & webhook API."""
    exec_st = get_execution_status()
    has_login_pw = len(os.getenv("APP_ACCESS_PASSWORD", "").strip()) >= 8
    has_admin_pin = len(os.getenv("APP_ADMIN_PIN", "").strip()) >= 4
    wh_secret = os.getenv("WEBHOOK_SECRET", "").strip()
    wh_strong = len(wh_secret) >= 32 and wh_secret != "change-this-secret"
    docs_disabled = not env_bool("ENABLE_API_DOCS", False)
    cfg_toml = Path(__file__).with_name(".streamlit") / "config.toml"
    xsrf_ok = cfg_toml.exists() and "enableXsrfProtection = true" in cfg_toml.read_text(encoding="utf-8", errors="ignore")
    gitignore_p = Path(__file__).with_name(".gitignore")
    gi_txt = gitignore_p.read_text(encoding="utf-8", errors="ignore") if gitignore_p.exists() else ""
    env_ignored = ".env" in gi_txt and "data/us_paper.json" in gi_txt

    return [
        {
            "보안 항목": "대시보드 접속 비밀번호 (APP_ACCESS_PASSWORD)",
            "상태": "✅ 잠금 ON" if has_login_pw else "⚠️ 미설정 (공개 접속)",
            "권장 조치": "8자 이상 비밀번호 + 서버 영구 브루트포스 잠금 활성" if has_login_pw else ".env에 APP_ACCESS_PASSWORD(8자+) 설정 필수 권장",
        },
        {
            "보안 항목": "민감 작업 관리자 PIN (APP_ADMIN_PIN)",
            "상태": "✅ 보호 ON" if has_admin_pin else "⚠️ 미설정",
            "권장 조치": "계좌초기화·킬스위치·잔고점검·실주문 PIN 보호 활성" if has_admin_pin else "실주문 전환 전 .env에 APP_ADMIN_PIN(4자+) 추가 필수",
        },
        {
            "보안 항목": "일일 누적 주문한도 · 10분 폭주 · 연속오류 자동킬",
            "상태": "✅ 다중 서킷브레이커 ON",
            "권장 조치": (
                f"일일 누적 ₩{exec_st['daily_max_notional_krw']:,.0f} / ${exec_st['daily_max_notional_usd']:,.0f} · "
                f"10분 {exec_st['max_orders_per_10min']}회 · 연속오류 {exec_st['max_consecutive_order_errors']}회 자동 킬스위치"
            ),
        },
        {
            "보안 항목": "실주문 잠금 강제 가드 (LIVE_TRADING_REQUIRE_DASHBOARD_LOCK)",
            "상태": "✅ 강제 ON" if exec_st.get("require_dashboard_lock_for_live") else "⚠️ 비활성",
            "권장 조치": "비밀번호·PIN 미설정 시 수동 실주문 원천 차단" if exec_st.get("require_dashboard_lock_for_live") else "실주문 시 true 유지 권장",
        },
        {
            "보안 항목": "TradingView 웹훅 인증 (HMAC 상수시간 + 킬스위치)",
            "상태": "✅ 강함 (32자+)" if wh_strong else "⚠️ 약함/차단(503)",
            "권장 조치": "상수시간 검증 및 킬스위치 연동 활성" if wh_strong else "32자 미만이라 현재 웹훅 자동 차단 중 (사용 시 32자+ 랜덤키 설정)",
        },
        {
            "보안 항목": "FastAPI 문서 차단 & 보안 헤더",
            "상태": "✅ 차단됨" if docs_disabled else "⚠️ /docs 노출",
            "권장 조치": "/docs·/openapi.json 비활성 + nosniff/DENY 헤더 적용" if docs_disabled else "운영환경에서는 ENABLE_API_DOCS=false 권장",
        },
        {
            "보안 항목": "실주문 리스크 가드 & 킬스위치",
            "상태": "🚨 킬스위치 정지" if exec_st["kill_switch"] else ("🟡 LIVE ON" if exec_st["live_trading"] else "✅ DRY RUN 안전"),
            "권장 조치": f"1회 한도 ₩{exec_st['max_order_krw']:,.0f} / ${exec_st['max_order_usd']:,.0f} (오늘 ₩{exec_st['daily_notional_krw_used']:,.0f} / ${exec_st['daily_notional_usd_used']:,.0f})",
        },
        {
            "보안 항목": "Streamlit XSRF · 시크릿 마스킹 · Git 제외 · 감사로그",
            "상태": "✅ 적용됨" if (xsrf_ok and env_ignored) else "⚠️ 일부 미적용",
            "권장 조치": "XSRF 활성, 에러 키 마스킹, .env·보안로그 Git 제외 및 0600 권한",
        },
    ]


def _is_admin_unlocked(st: Any) -> bool:
    """Return True if APP_ADMIN_PIN is unset or already unlocked in this browser session."""
    pin = os.getenv("APP_ADMIN_PIN", "").strip()
    if not pin:
        return True
    return bool(st.session_state.get("mv_admin_unlocked", False))


def _attach_security_headers(api_app: FastAPI) -> FastAPI:
    @api_app.middleware("http")
    async def _security_headers_middleware(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    return api_app


def _create_fastapi_app() -> FastAPI:
    enable_docs = env_bool("ENABLE_API_DOCS", False)
    return _attach_security_headers(
        FastAPI(
            title="TradingView webhook trading bot",
            docs_url="/docs" if enable_docs else None,
            redoc_url="/redoc" if enable_docs else None,
            openapi_url="/openapi.json" if enable_docs else None,
        )
    )


app = _create_fastapi_app()

processed_events: dict[str, datetime] = {}
order_count = 0
order_count_date = date.today().isoformat()
lock = asyncio.Lock()


def event_key(event: WebhookEvent) -> str:
    if event.event_id:
        return event.event_id
    return f"{event.symbol}:{event.action}:{datetime.now().strftime('%Y%m%d%H%M')}"


def _parse_cnn_fear_and_greed(payload: object) -> tuple[float, str, str]:
    if not isinstance(payload, dict):
        raise ValueError("CNN 응답 형식이 올바르지 않습니다.")
    index = payload.get("fear_and_greed")
    if not isinstance(index, dict):
        raise ValueError("CNN 응답에 Fear & Greed 데이터가 없습니다.")

    try:
        score = float(index.get("score"))
    except (TypeError, ValueError) as exc:
        raise ValueError("CNN Fear & Greed 점수를 숫자로 읽지 못했습니다.") from exc
    rating_value = index.get("rating")
    timestamp_value = index.get("timestamp")
    if not 0.0 <= score <= 100.0:
        raise ValueError("CNN Fear & Greed 점수가 유효 범위를 벗어났습니다.")
    if (
        not isinstance(rating_value, str)
        or rating_value.lower() not in CNN_FEAR_AND_GREED_LABELS
    ):
        raise ValueError("CNN Fear & Greed 상태값을 확인할 수 없습니다.")
    if not isinstance(timestamp_value, str):
        raise ValueError("CNN Fear & Greed 기준 시각이 없습니다.")

    try:
        updated_date = datetime.fromisoformat(
            timestamp_value.replace("Z", "+00:00")
        ).date().isoformat()
    except ValueError as exc:
        raise ValueError("CNN Fear & Greed 기준 시각 형식이 올바르지 않습니다.") from exc
    return score, rating_value.lower(), updated_date


def _fetch_cnn_fear_and_greed() -> tuple[float, str, str]:
    response = requests.get(
        CNN_FEAR_AND_GREED_URL,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
            ),
            "Referer": "https://www.cnn.com/markets/fear-and-greed",
            "Accept": "application/json, text/plain, */*",
        },
        timeout=12,
    )
    response.raise_for_status()
    return _parse_cnn_fear_and_greed(response.json())


@app.post("/webhook/tradingview", response_model=OrderResult)
async def tradingview_webhook(event: WebhookEvent) -> OrderResult:
    global order_count, order_count_date

    expected_secret = os.getenv("WEBHOOK_SECRET", "").strip()
    if len(expected_secret) < 32 or expected_secret == "change-this-secret":
        raise HTTPException(status_code=503, detail="Set a strong WEBHOOK_SECRET before use")
    if not _constant_time_equals(event.secret, expected_secret):
        raise HTTPException(status_code=401, detail="Invalid webhook secret")

    if env_bool("TRADING_KILL_SWITCH", False) or get_execution_status().get("kill_switch", False):
        return OrderResult(
            accepted=False,
            dry_run=not env_bool("LIVE_TRADING"),
            reason="Kill switch is active; webhook orders are blocked",
        )

    async with lock:
        today_iso = date.today().isoformat()
        if order_count_date != today_iso:
            order_count = 0
            order_count_date = today_iso
        key = event_key(event)
        if key in processed_events:
            return OrderResult(
                accepted=False,
                dry_run=not env_bool("LIVE_TRADING"),
                reason="Duplicate event ignored",
                duplicate=True,
            )
        processed_events[key] = datetime.now()
        if len(processed_events) > 1000:
            oldest_key = min(processed_events, key=lambda item: processed_events[item])
            del processed_events[oldest_key]

    if event.price is None or not math.isfinite(float(event.price)) or float(event.price) <= 0:
        return OrderResult(accepted=False, dry_run=not env_bool("LIVE_TRADING"), reason="Astra 심사에 필요한 유효 가격이 없어 주문을 보류했습니다.")
    market = "UPBIT" if event.symbol.upper().startswith("KRW-") else ("KRX" if event.symbol.isdigit() else "US")
    decision = evaluate_trade_candidate_sync(
        market=market,
        action=event.action,
        symbol=event.symbol,
        name=event.symbol,
        price=float(event.price),
        force=True,
        extra_context=f"TradingView 웹훅 신호 · source={event.source}",
        deep_analysis=True,
        caller_source="TRADINGVIEW_WEBHOOK",
    )
    if decision.skipped or not decision.approved:
        return OrderResult(
            accepted=False,
            dry_run=not env_bool("LIVE_TRADING"),
            reason=f"GPT Astra 최종판정 보류: {decision.reason}",
        )

    daily_limit = int(os.getenv("DAILY_MAX_ORDER_COUNT", "5"))
    if order_count >= daily_limit:
        return OrderResult(accepted=False, dry_run=False, reason="Daily order limit reached")

    if env_bool("LIVE_TRADING"):
        sym_clean = event.symbol.strip().upper()
        stock_broker = resolve_stock_broker()
        stock_ready = KiwoomBrokerAdapter().is_configured if stock_broker == "KIWOOM" else KISBrokerAdapter().is_configured
        if sym_clean.startswith("KRW-"):
            wh_market = "UPBIT"
            broker_ready = UpbitBrokerAdapter().is_configured
        elif sym_clean.isdigit() and len(sym_clean) == 6:
            wh_market = "KRX"
            broker_ready = stock_ready
        else:
            wh_market = "US"
            broker_ready = stock_ready
        if not broker_ready:
            return OrderResult(
                accepted=False,
                dry_run=False,
                reason="Live orders are disabled until Upbit/Kiwoom/KIS API keys (or Kiwoom API adapter) are configured",
            )
        ref_price = float(event.price) if event.price and event.price > 0 else 1.0
        rec = execute_signal_order(
            market=wh_market,
            symbol=sym_clean,
            name=sym_clean,
            side=event.action,
            price=ref_price,
            quantity=1.0,
            krw_amount=float(os.getenv("MAX_ORDER_KRW", "100000")) if wh_market == "UPBIT" else None,
            source="WEBHOOK",
            signal_reason=f"Astra 승인 {decision.score}점 · TradingView Webhook {event.action} · {decision.reason}",
            idempotency_key=f"WEBHOOK:{key}",
        )
        if rec.get("accepted"):
            order_count += 1
        return OrderResult(
            accepted=bool(rec.get("accepted")),
            dry_run=bool(rec.get("dry_run")),
            reason=f"Astra 승인 {decision.score}점 · {rec.get('message') or ''}",
            duplicate=bool(rec.get("duplicate", False)),
        )

    order_count += 1
    return OrderResult(
        accepted=True,
        dry_run=True,
        reason=f"DRY RUN: {event.action} {event.symbol}",
    )


def _recent_weekday_fallback() -> date:
    result = date.today()
    while result.weekday() >= 5:
        result -= timedelta(days=1)
    return result


def _signed_number_style(value: float) -> str:
    if value > 0:
        return "color: #089981; font-variant-numeric: tabular-nums;"
    if value < 0:
        return "color: #F23645; font-variant-numeric: tabular-nums;"
    return "font-variant-numeric: tabular-nums;"


def _signed_text_style(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("+"):
        return "color: #089981; font-variant-numeric: tabular-nums;"
    if text.startswith("-"):
        return "color: #F23645; font-variant-numeric: tabular-nums;"
    return "color: #64748B; font-variant-numeric: tabular-nums;"


def _build_rate_spread_figure(history: pd.DataFrame) -> go.Figure:
    grid_color = "#2A2E39"
    korean_rate = history["한국 단기금리"]
    us_rate = history["미국 연방기금 실효금리"]
    spread = history["한-미 스프레드"]
    customdata = history[
        ["한국 단기금리", "미국 연방기금 실효금리", "한-미 스프레드"]
    ].to_numpy()
    hovertemplate = (
        "<b>%{x|%Y-%m}</b><br>"
        "한국 금리: %{customdata[0]:.2f}%<br>"
        "미국 금리: %{customdata[1]:.2f}%<br>"
        "한-미 스프레드: %{customdata[2]:+.2f}%p"
        "<extra></extra>"
    )
    figure = go.Figure()
    for values, color, fillcolor, showlegend in (
        (
            spread.where(spread >= 0),
            "#089981",
            "rgba(8, 153, 129, 0.14)",
            True,
        ),
        (
            spread.where(spread < 0),
            "#F23645",
            "rgba(242, 54, 69, 0.14)",
            False,
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=history["날짜"],
                y=values,
                mode="lines",
                name="스프레드",
                line={"color": color, "width": 1.6},
                fill="tozeroy",
                fillcolor=fillcolor,
                connectgaps=False,
                customdata=customdata,
                hovertemplate=hovertemplate,
                showlegend=showlegend,
            )
        )

    for name, values, color in (
        ("한국", korean_rate, "#2962FF"),
        ("미국", us_rate, "#D1D4DC"),
    ):
        figure.add_trace(
            go.Scatter(
                x=history["날짜"],
                y=values,
                mode="lines",
                name=name,
                line={"color": color, "width": 2},
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    figure.update_layout(
        height=235,
        margin={"l": 10, "r": 10, "t": 30, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#D1D4DC", "family": "Arial, sans-serif", "size": 11},
        hovermode="closest",
        hoverlabel={
            "bgcolor": "#1E222D",
            "bordercolor": grid_color,
            "font": {"color": "#D1D4DC", "size": 12},
        },
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.08,
            "font": {"color": "#D1D4DC", "size": 9},
        },
        xaxis={
            "showgrid": False,
            "linecolor": grid_color,
            "tickfont": {"color": "#9598A1", "size": 10},
            "tickformat": "%Y-%m",
        },
        yaxis={
            "gridcolor": grid_color,
            "zerolinecolor": grid_color,
            "tickfont": {"color": "#9598A1", "size": 10},
            "tickformat": ".1f",
        },
        uirevision="rate-spread",
    )
    return figure


def _render_scanner_tab(
    st: Any,
    scan_date: date,
    min_market_cap_eok: int,
    min_trade_value_eok: int,
    supply_days: int,
    rsi_pullback_max: int,
) -> None:
    if st.button("[스캔 시작]", type="primary", width="stretch"):
        st.session_state["scan_complete"] = False
        try:
            config = replace(
                ScannerConfig.from_environment(),
                min_market_cap=int(min_market_cap_eok * 100_000_000),
                min_trade_value=int(min_trade_value_eok * 100_000_000),
                supply_days=supply_days,
                rsi_pullback_max=float(rsi_pullback_max),
                request_delay_seconds=0.0,
            )
            end_date = scan_date.strftime("%Y%m%d")
            with st.spinner("PyKRX 수급 상위 종목 병렬 스캔 중 (최대 25초)..."):
                results = run_scanner(
                    config,
                    end_date=end_date,
                    send_alert=False,
                    max_duration_seconds=25.0,
                )
                if results.empty:
                    recent_bday = get_recent_business_day()
                    if recent_bday != end_date:
                        results = run_scanner(
                            config,
                            end_date=recent_bday,
                            send_alert=False,
                            max_duration_seconds=25.0,
                        )
                        end_date = recent_bday
                        st.info(f"선택일 마감 데이터가 없어 최근 영업일({end_date[:4]}.{end_date[4:6]}.{end_date[6:]}) 기준으로 자동 조회했습니다.")
            st.session_state["scan_results"] = add_scan_presentation_columns(results)
            st.session_state["scan_date"] = end_date
            st.session_state["scan_complete"] = True
        except Exception as exc:
            LOGGER.exception("Streamlit 스윙 검색 실패")
            st.error(f"스캔을 완료하지 못했습니다: {exc}")

    if not st.session_state.get("scan_complete"):
        st.info("스윙 후보를 확인하려면 스캔을 실행하세요.")
        return

    results = add_scan_presentation_columns(st.session_state["scan_results"])
    st.session_state["scan_results"] = results
    scanned_date = st.session_state["scan_date"]
    st.markdown('<div class="section-kicker">SCAN RESULTS</div>', unsafe_allow_html=True)
    st.header(f"{scanned_date} 검색 결과")
    if results.empty:
        st.info("조건에 맞는 종목이 없습니다. 검색 기준을 조정해 다시 시도해 보세요.")
        return

    st.metric("후보 종목", f"{len(results)}개")
    view_mode = st.radio(
        "결과 보기",
        ("카드 보기(모바일 추천)", "표 보기(PC)"),
        horizontal=True,
        key=f"result_view_{scanned_date}",
    )
    display_columns = [
        "종목명",
        "티커",
        "현재가",
        "RSI14",
        "외인(억)",
        "기관(억)",
        "추천손절(-2ATR)",
        "1차익절(+3ATR)",
        "추천 사유",
        "차트",
    ]
    if "등락률(%)" in results.columns:
        display_columns.insert(3, "등락률(%)")

    if view_mode.startswith("카드"):
        for _, row in results.iterrows():
            name = html.escape(str(row.get("종목명", "")))
            ticker = html.escape(str(row.get("티커", "")).zfill(6))
            close = float(row["현재가"])
            rsi = float(row["RSI14"])
            foreign = float(row["외인(억)"])
            institution = float(row["기관(억)"])
            change_pct = float(row["등락률(%)"]) if "등락률(%)" in results else 0.0
            change_class = (
                "flow-positive"
                if change_pct > 0
                else "flow-negative"
                if change_pct < 0
                else "flow-neutral"
            )
            reason = html.escape(str(row["추천 사유"]))
            chart_url = html.escape(str(row["차트"]), quote=True)
            st.markdown(
                f"""
                <article class="scan-card">
                  <div><strong>{name}</strong> <span>{ticker}</span></div>
                  <div class="scan-card-grid">
                    <div>현재가<br><strong>{close:,.0f}원</strong></div>
                    <div>등락률<br><strong class="{change_class}">{change_pct:+.2f}%</strong></div>
                    <div>RSI14<br><strong>{rsi:.1f}</strong></div>
                    <div>외인 / 기관<br><strong>{foreign:+,.0f}억 / {institution:+,.0f}억</strong></div>
                  </div>
                  <div>{reason}</div>
                  <a href="{chart_url}" target="_blank" rel="noopener noreferrer">트레이딩뷰 차트 열기 ↗</a>
                </article>
                """,
                unsafe_allow_html=True,
            )
    else:
        display_results = results.loc[:, display_columns].style.map(
            _signed_number_style,
            subset=["외인(억)", "기관(억)"]
            + (["등락률(%)"] if "등락률(%)" in results else []),
        )
        table_column_config = {
            "종목명": st.column_config.TextColumn("종목명", width="medium"),
            "티커": st.column_config.TextColumn("코드", width="small"),
            "현재가": st.column_config.NumberColumn(
                "현재가", format="%,d원", width="small"
            ),
            "RSI14": st.column_config.NumberColumn(
                "RSI14", format="%.1f", width="small"
            ),
            "외인(억)": st.column_config.NumberColumn(
                "외인 수급", format="%+,.0f억", width="small"
            ),
            "기관(억)": st.column_config.NumberColumn(
                "기관 수급", format="%+,.0f억", width="small"
            ),
            "추천손절(-2ATR)": st.column_config.NumberColumn(
                "손절가", format="%,d원", width="small"
            ),
            "1차익절(+3ATR)": st.column_config.NumberColumn(
                "목표가", format="%,d원", width="small"
            ),
            "추천 사유": st.column_config.TextColumn(
                "추천 사유",
                width="large",
                help="수급, RSI 구간, 현재가 대비 목표·손절 손익비를 요약합니다.",
            ),
            "차트": st.column_config.LinkColumn(
                "차트",
                display_text="열기 ↗",
                width="small",
                help="TradingView에서 해당 종목 차트를 새 탭으로 엽니다.",
            ),
        }
        if "등락률(%)" in results:
            table_column_config["등락률(%)"] = st.column_config.NumberColumn(
                "등락률", format="%+.2f%%", width="small"
            )
        st.dataframe(
            display_results,
            width="stretch",
            hide_index=True,
            column_config=table_column_config,
        )

    telegram_config = ScannerConfig.from_environment()
    telegram_col, csv_col = st.columns(2)
    with telegram_col:
        if st.button(
            "[텔레그램으로 전송]",
            disabled=not telegram_config.telegram_enabled,
            width="stretch",
        ):
            try:
                send_telegram(_format_alert(scanned_date, results), telegram_config)
                st.success("텔레그램으로 검색 결과를 전송했습니다.")
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                LOGGER.exception("텔레그램 알림 전송 실패")
                st.error(f"텔레그램 전송에 실패했습니다: {exc}")
    with csv_col:
        csv_data = results.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "[CSV 다운로드]",
            data=csv_data,
            file_name=f"minho_playground_swing_scan_{scanned_date}.csv",
            mime="text/csv",
            width="stretch",
        )
    if not telegram_config.telegram_enabled:
        st.caption("텔레그램 전송을 사용하려면 .env에 TELEGRAM_TOKEN과 TELEGRAM_CHAT_ID를 설정하세요.")


def _build_native_sector_treemap(df: pd.DataFrame, market: str = "US") -> go.Figure:
    """Build a crisp zero-iframe Plotly sector treemap heatmap colored by live daily % change."""
    is_kr = market.upper() == "KR"
    root_label = "🇰🇷 한국 주도주 30" if is_kr else "🇺🇸 미국 주도주 40"
    ids: list[str] = [root_label]
    labels: list[str] = [root_label]
    parents: list[str] = [""]
    values: list[float] = [0.0]
    colors: list[float] = [0.0]
    custom_texts: list[str] = [""]

    for sector, grp in df.groupby("sector", sort=False):
        sec_id = f"sec::{sector}"
        sec_avg = float(grp["change_pct"].mean())
        ids.append(sec_id)
        labels.append(f"<b>{sector}</b> ({sec_avg:+.2f}%)")
        parents.append(root_label)
        values.append(0.0)
        colors.append(sec_avg)
        custom_texts.append(f"{sector} 평균 {sec_avg:+.2f}% ({len(grp)}종목)")

        for _, r in grp.iterrows():
            chg = float(r["change_pct"])
            p_str = f"₩{float(r['price']):,.0f}" if is_kr else f"${float(r['price']):,.2f}"
            ids.append(f"stk::{r['ticker']}")
            labels.append(f"<b>{r['name']}</b><br>{r['ticker']}<br>{chg:+.2f}%")
            parents.append(sec_id)
            values.append(float(r["weight"]))
            colors.append(chg)
            custom_texts.append(f"{r['name']} ({r['ticker']}) · {p_str} ({chg:+.2f}%)")

    fig = go.Figure(
        go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="remainder",
            marker={
                "colors": colors,
                "colorscale": [
                    [0.0, "#881337"],
                    [0.28, "#BE123C"],
                    [0.5, "#1E2536"],
                    [0.72, "#047857"],
                    [1.0, "#10B981"],
                ],
                "cmid": 0.0,
                "cmin": -4.0,
                "cmax": 4.0,
                "line": {"color": "#090C12", "width": 1.8},
            },
            textinfo="label",
            textfont={"color": "#F8FAFC", "family": "Pretendard, Inter, sans-serif", "size": 12},
            hovertext=custom_texts,
            hovertemplate="%{hovertext}<extra></extra>",
            pathbar={"visible": False},
        )
    )
    fig.update_layout(
        height=460,
        margin={"l": 4, "r": 4, "t": 8, "b": 4},
        paper_bgcolor="#111622",
        plot_bgcolor="#111622",
        font={"color": "#F8FAFC", "family": "Pretendard, Inter, sans-serif"},
    )
    return fig


def _render_swing_podium(st: Any, df: pd.DataFrame, *, is_us: bool) -> None:
    """Render Champagne Gold Top-3 Swing Podium highlight cards."""
    if df.empty:
        return
    top3 = df.head(3)
    medals = ("🥇 1위", "🥈 2위", "🥉 3위")
    cards = []
    for idx, (_, row) in enumerate(top3.iterrows()):
        medal = medals[idx]
        name = html.escape(str(row["종목명"]))
        ticker = html.escape(str(row["티커"]))
        score = int(row["TV 점수"] if is_us else row["3일 점수"])
        setup = html.escape(str(row.get("셋업 유형", "단기 스윙")))
        chg = float(row["등락률(%)"])
        chg_cls = "flow-positive" if chg > 0 else ("flow-negative" if chg < 0 else "flow-neutral")
        if is_us:
            price_txt = f"${float(row['현재가($)']):,.2f}"
            stop_txt = f"${float(row['추천손절($)']):,.2f}"
            tgt_txt = f"${float(row['목표가($)']):,.2f}"
        else:
            price_txt = f"₩{int(row['현재가']):,}"
            stop_txt = f"₩{int(row['추천손절']):,}"
            tgt_txt = f"₩{int(row['3일목표가']):,}"
        exp_move = float(row.get("3일 기대폭(%)", 0.0))
        sepa_val = str(row.get("SEPA") or "")
        ml_wp = row.get("ML 승률(%)")
        extra_bits = []
        if sepa_val and sepa_val != "—":
            extra_bits.append(f"SEPA {html.escape(sepa_val)}")
        if ml_wp is not None and pd.notna(ml_wp):
            extra_bits.append(f"ML {float(ml_wp):.1f}%")
        extra_html = f' · {" · ".join(extra_bits)}' if extra_bits else ""
        gpt_score = row.get("GPT 점수")
        gpt_score_text = f"{int(gpt_score)}점" if pd.notna(gpt_score) else "미평가"
        gpt_verdict_text = html.escape(str(row.get("GPT 판정", "미평가")))
        top_cls = " podium-gold" if idx == 0 else ""
        cards.append(
            f'<div class="podium-card{top_cls}">'
            f'  <div class="podium-top">'
            f'    <span class="podium-medal">{medal}</span>'
            f'    <span class="podium-setup">{setup}</span>'
            f'    <span class="podium-score">{score}점</span>'
            f'  </div>'
            f'  <div class="podium-name">{name} <span>{ticker}</span></div>'
            f'  <div class="podium-levels"><strong>Astra 최종판정</strong> {gpt_verdict_text} &nbsp;·&nbsp; <strong>Astra 점수</strong> {gpt_score_text}</div>'
            f'  <div class="podium-price-row">'
            f'    <strong>{price_txt}</strong>'
            f'    <span class="{chg_cls}">{chg:+.2f}%</span>'
            f'    <span class="podium-move">3일 기대 ±{exp_move:.1f}%</span>'
            f'  </div>'
            f'  <div class="podium-levels">손절 {stop_txt} &nbsp;·&nbsp; 3일 목표 {tgt_txt}{extra_html}</div>'
            f'</div>'
        )
    st.markdown('<div class="podium-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def _render_quant_execution_plan(
    st: Any,
    top_row: pd.Series,
    *,
    budget: float,
    is_us: bool,
) -> None:
    """Render an institutional Half-Kelly + ATR execution sheet for the #1 ranked candidate."""
    if budget <= 0:
        return
    name = str(top_row.get("종목명", ""))
    ticker = str(top_row.get("티커", ""))
    price = float(top_row["현재가($)"] if is_us else top_row["현재가"])
    stop = float(top_row["추천손절($)"] if is_us else top_row["추천손절"])
    t1 = float(top_row["목표가($)"] if is_us else top_row["3일목표가"])
    t2 = float(top_row.get("2차목표($)" if is_us else "2차목표가") or (price + (t1 - price) * 1.65))
    sepa = str(top_row.get("SEPA") or "—")
    ml_wp = top_row.get("ML 승률(%)")
    kelly_w = top_row.get("Half-Kelly(%)")
    rec_qty = int(top_row.get("추천 주수") or 0)
    rec_amt = float(top_row.get("추천 금액($)" if is_us else "추천 금액") or 0.0)
    rem_cash = max(0.0, budget - rec_amt)

    t1_pct = (t1 / price - 1.0) * 100.0 if price > 0 else 0.0
    t2_pct = (t2 / price - 1.0) * 100.0 if price > 0 else 0.0
    sl_pct = (stop / price - 1.0) * 100.0 if price > 0 else 0.0
    rr = (t1 - price) / max(price - stop, 1e-6) if t1 > price > stop else 0.0

    fmt_p = (lambda v: f"${v:,.2f}") if is_us else (lambda v: f"₩{v:,.0f}")
    fmt_m = (lambda v: f"${v:,.0f}") if is_us else (lambda v: f"₩{v:,.0f}")
    ml_txt = f"ML 승률 {float(ml_wp):.1f}%" if (ml_wp is not None and pd.notna(ml_wp)) else "퀀트 기준 산출"
    kelly_txt = f"{float(kelly_w):.1f}%" if (kelly_w is not None and pd.notna(kelly_w)) else "—"
    qty_plan = (
        f"{rec_qty}주 ({fmt_m(rec_amt)} · 잔여 {fmt_m(rem_cash)})"
        if rec_qty > 0
        else f"비중 {kelly_txt} (예산 대비 최소 1주 미만 — 분할/관망)"
    )

    with st.container(border=True):
        st.markdown(
            f'<div class="bot-header-meta" style="margin-bottom:6px;">'
            f'  <span class="sub-label" style="margin:0;">🏆 검증 기준 1순위 실행표 (Half-Kelly · 변동성 타겟 · ATR 분할청산)</span>'
            f'  <span class="soft-pill">예산 {html.escape(fmt_m(budget))}</span>'
            f'  <span class="soft-pill">SEPA {html.escape(sepa)} · {html.escape(ml_txt)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        e1, e2, e3, e4 = st.columns(4, gap="small")
        e1.metric("1순위 후보", f"{name} ({ticker})", f"현재가 {fmt_p(price)}", delta_color="off", delta_arrow="off")
        e2.metric("Half-Kelly 매수 계획", f"비중 {kelly_txt}", qty_plan, delta_color="off", delta_arrow="off")
        e3.metric("1차 · 2차 익절 기준", f"{fmt_p(t1)} ({t1_pct:+.1f}%)", f"2차 확장 {fmt_p(t2)} ({t2_pct:+.1f}%)", delta_color="off", delta_arrow="off")
        e4.metric("ATR 칼손절 기준", f"{fmt_p(stop)} ({sl_pct:+.1f}%)", f"1차 손익비 {rr:.2f} : 1", delta_color="off", delta_arrow="off")


def _render_inline_swing_chart(
    st: Any,
    *,
    key_prefix: str,
    rows: list[tuple[str, str, str]],
    currency: str,
) -> None:
    """Allow instant inline inspection of any scanned swing candidate with Buy/Sell 1,2,3 markers."""
    if not rows:
        return
    with st.expander("📈 검색된 스윙 종목 · 매수·매도 1·2·3 포인트 차트 바로 보기", expanded=False):
        label_map = {lbl: (data_sym, tv_sym) for lbl, data_sym, tv_sym in rows}
        picked_lbl = st.selectbox(
            "분석할 종목 선택",
            options=list(label_map.keys()),
            key=f"inline_chart_pick_{key_prefix}",
        )
        if picked_lbl:
            data_sym, tv_sym = label_map[picked_lbl]
            try:
                with st.spinner(f"{picked_lbl} RSI·MACD 매수·매도 포인트 분석 중..."):
                    ohlcv = fetch_live_ohlcv(data_sym, "일봉")
                    tv_res = analyze_tv_strategies(ohlcv)
                    pts, assess = extract_numbered_trade_points(tv_res.enriched)
                fmt = (lambda v: f"${v:,.2f}") if currency == "USD" else (lambda v: f"₩{v:,.0f}")
                k1, k2, k3 = st.columns(3, gap="small")
                k1.metric("매수 적정성", f"{assess['buy_score']} / 100", assess["verdict"], delta_color="off", delta_arrow="off")
                k2.metric("현재가 · RSI/MACD", fmt(tv_res.close), f"RSI {assess['rsi14']:.1f} · {assess['macd_state']}", delta_color="off", delta_arrow="off")
                k3.metric("동적 손절 / 목표", f"{fmt(tv_res.dynamic_stop)} / {fmt(tv_res.dynamic_target)}", f"컨플루언스 {tv_res.confluence_score}점", delta_color="off", delta_arrow="off")
                st.plotly_chart(
                    _build_tv_pro_chart(tv_res, tv_sym, currency=currency, trade_points=pts),
                    width="stretch",
                    config={"displayModeBar": False, "responsive": True},
                )
            except Exception as exc:
                st.warning(f"차트 데이터를 불러오지 못했습니다: {exc}")


def _apply_gpt_primary_screener_review(
    st: Any, frame: pd.DataFrame, *, market: str, key: str, holding_days: int = 5
) -> pd.DataFrame:
    """Make GPT the final AI gate for a bounded shortlist and expose its score on scan rows."""
    def show_verdict_summary(reviewed: pd.DataFrame) -> None:
        if "GPT 판정" not in reviewed.columns:
            return
        approved = reviewed[reviewed["GPT 판정"] == "승인"]
        if not approved.empty:
            st.success(f"Astra 승인 {len(approved)}개 · 점수는 승률 예측치가 아니라 셋업 품질 점수입니다.")
            return
        scored = reviewed.dropna(subset=["GPT 점수"]) if "GPT 점수" in reviewed.columns else pd.DataFrame()
        if scored.empty:
            return
        best = scored.sort_values("GPT 점수", ascending=False).iloc[0]
        ticker = str(best.get("티커", ""))
        name = str(best.get("종목명", ticker))
        reason = str(best.get("GPT 근거", ""))
        st.info(
            f"Astra 승인 후보는 0개입니다. 참고 검토 1순위: {name} ({ticker}) · "
            f"{int(best['GPT 점수'])}점 · 최종판정 {best['GPT 판정']}. "
            f"이 표시는 GPT 승인이 아니며, 점수는 승률 예측치가 아닙니다. 근거: {reason}"
        )

    cache_key = (market, tuple(
        (str(row.get("티커", "")), str(row.get("현재가", row.get("현재가($)", ""))),
         str(row.get("3일 점수", row.get("TV 점수", ""))))
        for _, row in frame.iterrows()
    ), holding_days)
    cached_review = st.session_state.get(f"{key}_gpt_primary_cache")
    if isinstance(cached_review, dict) and cached_review.get("key") == cache_key:
        st.caption("GPT Astra가 최종 AI 후보 우선순위로 표시됩니다. 상위 5개 후보를 심사하며, 이 결과는 자동 주문을 실행하지 않습니다.")
        cached_frame = cached_review["frame"].copy()
        show_verdict_summary(cached_frame)
        return cached_frame
    result_frame = frame.copy()
    result_frame["GPT 판정"] = "미평가"
    result_frame["GPT 점수"] = pd.NA
    result_frame["GPT 근거"] = ""
    gpt_front = ["GPT 점수", "GPT 판정", "GPT 근거"]
    result_frame = result_frame[gpt_front + [column for column in result_frame.columns if column not in gpt_front]]
    if not os.getenv("OPENAI_API_KEY", "").strip():
        result_frame["GPT 판정"] = "키 미설정 · 보류"
        st.warning("OPENAI_API_KEY가 없어 검색 후보를 GPT 최종 심사하지 못했습니다. GPT 점수는 미산정입니다.")
        st.session_state[f"{key}_gpt_primary_cache"] = {"key": cache_key, "frame": result_frame.copy()}
        return result_frame

    score_col = "3일 점수" if "3일 점수" in result_frame.columns else ("TV 점수" if "TV 점수" in result_frame.columns else None)
    shortlist = result_frame.sort_values(score_col, ascending=False).head(5) if score_col else result_frame.head(5)
    reviewed_indices: list[Any] = []
    with st.spinner(f"GPT Astra가 상위 {len(shortlist)}개 후보를 최종 심사합니다 · {holding_days}거래일 기준 (호출 한도 적용)..."):
        for idx, candidate in shortlist.iterrows():
            metrics = {
                column: candidate[column]
                for column in (
                    "현재가", "현재가($)", "등락률(%)", "3일 점수", "TV 점수", "RSI14", "RVOL",
                    "3일 기대폭(%)", "3일 외인(억)", "3일 기관(억)", "추천손절", "추천손절($)",
                    "3일목표가", "목표가($)", "SEPA", "셋업 유형", "추천 사유",
                )
                if column in candidate.index and pd.notna(candidate[column])
            }
            result = evaluate_gpt_swing_screener_candidate_sync(
                market=market,
                ticker=str(candidate.get("티커", "")),
                name=str(candidate.get("종목명", candidate.get("티커", ""))),
                metrics=metrics,
                holding_days=holding_days,
                primary=True,
            ) or {"status": "unavailable", "reason": "GPT 판정 결과 없음"}
            reviewed_indices.append(idx)
            if result.get("status") == "ok":
                result_frame.at[idx, "GPT 판정"] = "승인" if result.get("approved") else "보류"
                result_frame.at[idx, "GPT 점수"] = int(result.get("score", 0))
                result_frame.at[idx, "GPT 근거"] = str(result.get("reason", ""))
            else:
                result_frame.at[idx, "GPT 판정"] = f"호출 {result.get('status', '실패')} · 보류"
                result_frame.at[idx, "GPT 근거"] = str(result.get("reason", "GPT 호출 제한 또는 오류"))
    result_frame["_gpt_approved_rank"] = result_frame["GPT 판정"].map({"승인": 0, "보류": 1}).fillna(2)
    result_frame = result_frame.sort_values(
        by=["_gpt_approved_rank", "GPT 점수", score_col] if score_col else ["_gpt_approved_rank", "GPT 점수"],
        ascending=[True, False, False] if score_col else [True, False],
        na_position="last",
        kind="stable",
    ).drop(columns=["_gpt_approved_rank"]).reset_index(drop=True)
    gpt_front = [column for column in ("GPT 점수", "GPT 판정", "GPT 근거") if column in result_frame.columns]
    result_frame = result_frame[gpt_front + [column for column in result_frame.columns if column not in gpt_front]]
    st.caption("GPT 판정이 최종 AI 후보 우선순위입니다. 기존 기술·퀀트 조건은 후보군을 좁히는 선별 단계이며, GPT 보류 종목은 아래에 이유와 함께 표시합니다. 상위 5개만 심사해 호출 한도를 보호하며, 이 결과는 자동 주문을 실행하지 않습니다.")
    show_verdict_summary(result_frame)
    st.session_state[f"{key}_gpt_primary_cache"] = {"key": cache_key, "frame": result_frame.copy()}
    return result_frame


def _render_kr_3day_scanner_tab(
    st: Any,
    scan_date: date,
    min_market_cap_eok: int,
    min_trade_value_eok: int,
    supply_days: int,
    rsi_pullback_max: int,
) -> None:
    st.markdown(
        """
        <div class="bot-banner" style="border-left: 3px solid #D4AF63;">
          <div class="bot-banner-top">
            <span class="section-kicker" style="margin:0;">KR 3-TRADING-DAY SWING SCREENER</span>
            <span class="pill-chip">3거래일 단기 스윙 · CONNORS RSI(2) · 변동성 응축 · 3일 외인·기관 수급</span>
          </div>
          <h3>🇰🇷 한국주식 3거래일 스윙 검색기</h3>
          <p>3거래일 안에 목표 수익에 도달하기 좋은 종목(단기 눌림 스냅백 · 응축 돌파 · 3일 외인/기관 수급 · 타이트 -1.2ATR 손절 / +1.8ATR 목표)을 선별합니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kr_source = st.segmented_control(
        "스캔 대상",
        options=["fast_30", "krx_all"],
        format_func=lambda k: "⚡ 주도주 30종목 · 실시간 3일 스윙 (빠른 스캔)" if k == "fast_30" else "🏛️ KRX 전종목 수급 스캔 (PyKRX 마감)",
        default="fast_30",
        label_visibility="collapsed",
        key="kr_scanner_source_seg",
    ) or "fast_30"

    filter_col1, filter_col2 = st.columns(2, gap="small")
    with filter_col1:
        require_ichimoku = st.checkbox(
            "일목 추세 확인 (전환선>기준선 · 종가>구름)",
            value=False,
            key="kr_swing_require_ichimoku",
            help="일봉 기준입니다. KRX 전종목은 선택일 마감값, 빠른 검색은 당일 잠정값이 들어올 수 있습니다. 현재 날짜에 보이는 구름을 사용합니다.",
        )
    with filter_col2:
        require_dmi_adx = st.checkbox(
            "DMI 추세 확인 (+DI>-DI · ADX≥18)",
            value=False,
            key="kr_swing_require_dmi_adx",
            help="사진의 +DI 단독 30 이상 대신 방향과 추세 강도를 함께 확인합니다.",
        )

    if kr_source == "krx_all":
        krx_mode = st.segmented_control(
            "전종목 판단 기준",
            options=["swing_3d", "classic"],
            format_func=lambda k: "⚡ 3거래일 스윙 점수 (62점+)" if k == "swing_3d" else "클래식 눌림목 (RSI/20·60MA)",
            default="swing_3d",
            label_visibility="collapsed",
            key="krx_all_mode_seg",
        ) or "swing_3d"
        summary_columns = st.columns(3, gap="small")
        summary_columns[0].metric("기준일", scan_date.strftime("%Y.%m.%d"))
        summary_columns[1].metric(
            "유동성 기준",
            f"시총 {min_market_cap_eok:,}억 · 거래대금 {min_trade_value_eok:,}억",
        )
        summary_columns[2].metric(
            "3일 수급 · 판단 기준",
            f"최근 {supply_days}거래일 · {'3일 스윙 점수 62+' if krx_mode == 'swing_3d' else f'RSI {rsi_pullback_max} 이하'}",
        )
        if krx_mode == "swing_3d":
            if st.button("🔍 KRX 전종목 3일 스윙 스캔 시작", type="primary", width="stretch", key="run_krx_3d_all"):
                st.session_state["scan_complete"] = False
                try:
                    config = replace(
                        ScannerConfig.from_environment(),
                        min_market_cap=int(min_market_cap_eok * 100_000_000),
                        min_trade_value=int(min_trade_value_eok * 100_000_000),
                        supply_days=supply_days,
                        rsi_pullback_max=float(rsi_pullback_max),
                        strategy_mode="swing_3d",
                        min_3day_score=62,
                        require_ichimoku=bool(require_ichimoku),
                        require_dmi_adx=bool(require_dmi_adx),
                        request_delay_seconds=0.0,
                    )
                    end_date = scan_date.strftime("%Y%m%d")
                    with st.spinner("KRX 수급 상위 종목 3거래일 스윙 병렬 분석 중 (최대 25초)..."):
                        results = run_scanner(
                            config,
                            end_date=end_date,
                            send_alert=False,
                            max_duration_seconds=25.0,
                        )
                        if results.empty:
                            recent_bday = get_recent_business_day()
                            if recent_bday != end_date:
                                results = run_scanner(
                                    config,
                                    end_date=recent_bday,
                                    send_alert=False,
                                    max_duration_seconds=25.0,
                                )
                                end_date = recent_bday
                                st.info(f"선택일 마감 데이터가 없어 최근 영업일({end_date[:4]}.{end_date[4:6]}.{end_date[6:]}) 기준으로 자동 조회했습니다.")
                    if not results.empty and "3일 점수" in results.columns:
                        results = results.sort_values("3일 점수", ascending=False).reset_index(drop=True)
                    st.session_state["scan_results"] = add_scan_presentation_columns(results)
                    st.session_state["scan_date"] = end_date
                    st.session_state["scan_complete"] = True
                except Exception as exc:
                    LOGGER.exception("KRX 3일 스윙 스캔 실패")
                    st.error(f"스캔을 완료하지 못했습니다: {exc}")
            if st.session_state.get("scan_complete"):
                results = st.session_state["scan_results"]
                if results.empty:
                    st.info("조건에 맞는 종목이 없습니다. 좌측 사이드바에서 시가총액·거래대금·수급 집계일 조건을 완화해 보세요.")
                else:
                    results = _apply_gpt_primary_screener_review(st, results, market="KRX", key="krx_swing")
                    km1, km2, km3 = st.columns(3, gap="small")
                    km1.metric("KRX 3일 스윙 후보", f"{len(results)}개")
                    top_score = int(results["3일 점수"].max()) if "3일 점수" in results.columns else 0
                    km2.metric(
                        "최고 3일 점수",
                        f"{top_score}점",
                        str(results.iloc[0]["종목명"]),
                        delta_color="off",
                        delta_arrow="off",
                    )
                    avg_flow = (
                        float(results["외인(억)"].mean() + results["기관(억)"].mean())
                        if {"외인(억)", "기관(억)"}.issubset(results.columns)
                        else 0.0
                    )
                    km3.metric("평균 외인+기관", f"{avg_flow:+,.0f}억")

                    signed_cols = [c for c in ("등락률(%)", "외인(억)", "기관(억)") if c in results.columns]
                    st.dataframe(
                        results.style.map(_signed_number_style, subset=signed_cols) if signed_cols else results,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "현재가": st.column_config.NumberColumn("현재가", format="%,d원", width="small"),
                            "등락률(%)": st.column_config.NumberColumn("등락률", format="%+.2f%%", width="small"),
                            "3일 점수": st.column_config.NumberColumn("3일 점수", format="%d점", width="small"),
                            "GPT 판정": st.column_config.TextColumn("GPT Astra 최종판정", width="small"),
                            "GPT 점수": st.column_config.NumberColumn("GPT 점수", format="%d점", width="small"),
                            "GPT 근거": st.column_config.TextColumn("GPT 최종 근거", width="large"),
                            "셋업 유형": st.column_config.TextColumn("셋업", width="medium"),
                            "RSI14": st.column_config.NumberColumn("RSI14", format="%.1f", width="small"),
                            "일목추세": st.column_config.TextColumn("일목추세", width="small"),
                            "+DI": st.column_config.NumberColumn("+DI", format="%.1f", width="small"),
                            "-DI": st.column_config.NumberColumn("-DI", format="%.1f", width="small"),
                            "ADX14": st.column_config.NumberColumn("ADX14", format="%.1f", width="small"),
                            "외인(억)": st.column_config.NumberColumn("외인 수급", format="%+,.0f억", width="small"),
                            "기관(억)": st.column_config.NumberColumn("기관 수급", format="%+,.0f억", width="small"),
                            "추천손절(-2ATR)": st.column_config.NumberColumn("3일 손절", format="%,d원", width="small"),
                            "1차익절(+3ATR)": st.column_config.NumberColumn("3일 목표", format="%,d원", width="small"),
                            "추천 사유": st.column_config.TextColumn("추천 사유", width="large"),
                            "차트": st.column_config.LinkColumn("차트", display_text="열기 ↗", width="small"),
                        },
                    )
                    krx_chart_rows = [
                        (f"{r['종목명']} ({str(r['티커']).zfill(6)}) · {int(r.get('3일 점수', 0))}점", f"{str(r['티커']).zfill(6)}.KS", f"KRX:{str(r['티커']).zfill(6)}")
                        for _, r in results.head(15).iterrows()
                    ]
                    _render_inline_swing_chart(st, key_prefix="krx_all_3d", rows=krx_chart_rows, currency="KRW")
                    st.download_button(
                        "📥 KRX 3일 스윙 CSV 다운로드",
                        data=results.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"minhoview_krx_all_3d_{st.session_state.get('scan_date', '')}.csv",
                        mime="text/csv",
                        width="stretch",
                        key="dl_krx_all_3d_csv",
                    )
            else:
                st.info("KRX 마감 확정 데이터로 전종목 3거래일 스윙 후보를 찾으려면 스캔을 실행하세요.")
        else:
            _render_scanner_tab(
                st,
                scan_date,
                min_market_cap_eok,
                min_trade_value_eok,
                supply_days,
                rsi_pullback_max,
            )
        return

    # Fast 30 Korean Leaders 3-Day Swing Scanner
    all_kr_sectors = sorted({item[3] for item in KR_LEADER_UNIVERSE})
    c1, c2, c3, c4 = st.columns([0.9, 0.9, 1.3, 0.95], vertical_alignment="bottom", gap="small")
    with c1:
        kr_min_score = st.slider("최소 3일 스윙 점수", 45, 85, 60, 2, key="kr_fast_min_score")
    with c2:
        kr_min_rvol = st.slider("최소 RVOL", 0.3, 2.5, 0.6, 0.1, key="kr_fast_min_rvol")
    with c3:
        kr_sectors = st.multiselect("섹터 필터 (전체 30종목)", all_kr_sectors, default=[], key="kr_fast_sectors")
    with c4:
        kr_pos_flow = st.checkbox("외인+기관 순매수만", value=False, key="kr_fast_pos_flow")

    if st.button("🔍 한국주식 3일 스윙 스캔 시작", type="primary", width="stretch", key="run_kr_fast_3d"):
        st.session_state["kr_fast_complete"] = False
        st.session_state["kr_fast_relaxed"] = False
        try:
            cfg = KRFast3DayConfig(
                min_score=int(kr_min_score),
                min_rvol=float(kr_min_rvol),
                require_positive_flow=bool(kr_pos_flow),
                sectors=tuple(kr_sectors),
                require_ichimoku=bool(require_ichimoku),
                require_dmi_adx=bool(require_dmi_adx),
            )
            with st.spinner("한국 주도주 30종목 3거래일 스윙 + SEPA·ML·Half-Kelly·실시간 수급 분석 중..."):
                kr_res = run_kr_fast_3day_scanner(cfg)
                if kr_res.empty:
                    relaxed_cfg = KRFast3DayConfig(
                        min_score=40,
                        min_rvol=0.0,
                        require_positive_flow=False,
                        sectors=tuple(kr_sectors),
                        require_ichimoku=bool(require_ichimoku),
                        require_dmi_adx=bool(require_dmi_adx),
                    )
                    kr_res = run_kr_fast_3day_scanner(relaxed_cfg).head(5)
                    st.session_state["kr_fast_relaxed"] = not kr_res.empty
            st.session_state["kr_fast_results"] = kr_res
            st.session_state["kr_fast_complete"] = True
        except Exception as exc:
            LOGGER.exception("한국주식 3일 스윙 스캔 실패")
            st.error(f"한국주식 스캔에 실패했습니다: {exc}")

    if not st.session_state.get("kr_fast_complete"):
        st.info("장중에도 즉시 조회됩니다. 스캔을 실행해 눌림 반등·응축 돌파 등 3일 스윙 후보를 확인하세요.")
        return

    kr_res: pd.DataFrame = st.session_state["kr_fast_results"]
    if kr_res.empty:
        st.info("조건을 충족하는 한국주식 3일 스윙 종목이 없습니다. 섹터 필터를 비우거나 다시 시도해 보세요.")
        return
    if st.session_state.get("kr_fast_relaxed"):
        st.info("설정한 엄격 기준을 통과한 종목이 없어, 현재 시점 3일 스윙 점수 상위 5개 참고 후보를 표시합니다.")
    kr_res = kr_res.drop(columns=["Half-Kelly(%)", "추천 주수", "추천 금액"], errors="ignore")
    kr_res = _apply_gpt_primary_screener_review(st, kr_res, market="KRX", key="kr_fast_swing")

    m1, m2, m3 = st.columns(3, gap="small")
    m1.metric("3일 스윙 후보", f"{len(kr_res)}개")
    m2.metric("최고 3일 점수", f"{int(kr_res['3일 점수'].max())}점", str(kr_res.iloc[0]["종목명"]), delta_color="off", delta_arrow="off")
    m3.metric("평균 3일 기대폭", f"±{float(kr_res['3일 기대폭(%)'].mean()):.1f}%")
    _render_swing_podium(st, kr_res, is_us=False)

    view_mode = st.segmented_control(
        "보기 방식",
        options=["표 보기 (PC)", "카드 보기 (모바일)"],
        default="표 보기 (PC)",
        key="kr_fast_view_mode",
        label_visibility="collapsed",
    ) or "표 보기 (PC)"

    if view_mode.startswith("카드"):
        for _, row in kr_res.iterrows():
            chg = float(row["등락률(%)"])
            chg_cls = "flow-positive" if chg > 0 else ("flow-negative" if chg < 0 else "flow-neutral")
            gpt_score = row.get("GPT 점수")
            gpt_score_text = f"{int(gpt_score)}점" if pd.notna(gpt_score) else "미평가"
            gpt_verdict_text = html.escape(str(row.get("GPT 판정", "미평가")))
            st.markdown(
                f"""
                <article class="scan-card">
                  <div><strong>{html.escape(str(row['종목명']))}</strong> <span style="color:#94A3B8;">{html.escape(str(row['티커']))} · {html.escape(str(row['섹터']))}</span> <span class="soft-pill" style="float:right;">3일 {int(row['3일 점수'])}점 · {html.escape(str(row['셋업 유형']))}</span></div>
                  <div class="podium-levels"><strong>Astra 최종판정</strong> {gpt_verdict_text} &nbsp;·&nbsp; <strong>Astra 점수</strong> {gpt_score_text}</div>
                  <div class="scan-card-grid">
                    <div>현재가<br><strong>{int(row['현재가']):,}원</strong></div>
                    <div>등락률<br><strong class="{chg_cls}">{chg:+.2f}%</strong></div>
                    <div>3일 외인 / 기관<br><strong>{float(row['3일 외인(억)']):+,.0f}억 / {float(row['3일 기관(억)']):+,.0f}억</strong></div>
                    <div>손절 / 3일목표<br><strong>{int(row['추천손절']):,} / {int(row['3일목표가']):,}</strong></div>
                  </div>
                  <div style="color:#CBD5E1; font-size:.8rem;">{html.escape(str(row['추천 사유']))}</div>
                  <a href="{html.escape(str(row['차트']), quote=True)}" target="_blank" rel="noopener noreferrer">트레이딩뷰 차트 열기 ↗</a>
                </article>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.dataframe(
            kr_res.style.map(
                _signed_number_style,
                subset=["등락률(%)", "3일 외인(억)", "3일 기관(억)"],
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "GPT 점수": st.column_config.NumberColumn("Astra 점수", format="%d점", width="small"),
                "GPT 판정": st.column_config.TextColumn("Astra 최종판정", width="small"),
                "GPT 근거": st.column_config.TextColumn("Astra 판단 근거", width="large"),
                "현재가": st.column_config.NumberColumn("현재가", format="%,d원", width="small"),
                "등락률(%)": st.column_config.NumberColumn("등락률", format="%+.2f%%", width="small"),
                "3일 점수": st.column_config.NumberColumn("3일 점수", format="%d점", width="small"),
                "SEPA": st.column_config.TextColumn("SEPA", width="small"),
                "ML 승률(%)": st.column_config.NumberColumn("ML 승률", format="%.1f%%", width="small"),
                "Half-Kelly(%)": st.column_config.NumberColumn("Kelly 비중", format="%.1f%%", width="small"),
                "추천 주수": st.column_config.NumberColumn("추천 주수", format="%d주", width="small"),
                "추천 금액": st.column_config.NumberColumn("추천 금액", format="%,d원", width="small"),
                "RSI(2)": st.column_config.NumberColumn("RSI(2)", format="%.1f", width="small"),
                "RVOL": st.column_config.NumberColumn("RVOL", format="%.2fx", width="small"),
                "일목추세": st.column_config.TextColumn("일목추세", width="small"),
                "+DI": st.column_config.NumberColumn("+DI", format="%.1f", width="small"),
                "-DI": st.column_config.NumberColumn("-DI", format="%.1f", width="small"),
                "ADX14": st.column_config.NumberColumn("ADX14", format="%.1f", width="small"),
                "3일 기대폭(%)": st.column_config.NumberColumn("3일 기대폭", format="±%.1f%%", width="small"),
                "3일 외인(억)": st.column_config.NumberColumn("3일 외인", format="%+,.0f억", width="small"),
                "3일 기관(억)": st.column_config.NumberColumn("3일 기관", format="%+,.0f억", width="small"),
                "추천손절": st.column_config.NumberColumn("3일 손절", format="%,d원", width="small"),
                "3일목표가": st.column_config.NumberColumn("1차 목표", format="%,d원", width="small"),
                "2차목표가": st.column_config.NumberColumn("2차 목표", format="%,d원", width="small"),
                "추천 사유": st.column_config.TextColumn("3일 스윙 판단 사유", width="large"),
                "차트": st.column_config.LinkColumn("차트", display_text="열기 ↗", width="small"),
            },
        )

    kr_yf_map = {item[0]: item[1] for item in KR_LEADER_UNIVERSE}
    kr_chart_rows = [
        (
            f"{r['종목명']} ({r['티커']}) · {int(r['3일 점수'])}점 ({r['셋업 유형']})",
            kr_yf_map.get(str(r["티커"]), f"{r['티커']}.KS"),
            f"KRX:{r['티커']}",
        )
        for _, r in kr_res.head(15).iterrows()
    ]
    _render_inline_swing_chart(st, key_prefix="kr_fast_3d", rows=kr_chart_rows, currency="KRW")

    telegram_config = ScannerConfig.from_environment()
    tg_col, csv_col = st.columns(2, gap="small")
    with tg_col:
        if st.button(
            "📨 텔레그램으로 전송",
            disabled=not telegram_config.telegram_enabled,
            width="stretch",
            key="send_kr_3d_tg",
        ):
            try:
                send_telegram(format_kr_3day_alert(kr_res), telegram_config)
                st.success("텔레그램으로 한국주식 3일 스윙 결과를 전송했습니다.")
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                LOGGER.exception("한국주식 3일 스윙 텔레그램 전송 실패")
                st.error(f"텔레그램 전송에 실패했습니다: {exc}")
    with csv_col:
        st.download_button(
            "📥 CSV 다운로드",
            data=kr_res.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"minhoview_kr_3day_swing_{date.today():%Y%m%d}.csv",
            mime="text/csv",
            width="stretch",
            key="dl_kr_3d_csv",
        )


def _render_us_scanner_tab(st: Any) -> None:
    st.markdown(
        """
        <div class="bot-banner" style="border-left: 3px solid #D4AF63;">
          <div class="bot-banner-top">
            <span class="section-kicker" style="margin:0;">US 3-TRADING-DAY SWING SCREENER · 40 LEADERS</span>
            <span class="pill-chip">3거래일 단기 스윙 · CONNORS RSI(2) · NR4 응축 · OBV/RVOL</span>
          </div>
          <h3>🇺🇸 미국주식 3거래일 스윙 검색기</h3>
          <p>엔비디아·애플·테슬라·팔란티어 등 미국 대표 40대 주도주 중 <strong>3거래일 단기 스윙</strong>에 최적화된 종목(스냅백·응축 돌파·타이트 손익비)을 즉시 선별합니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_sectors = sorted({item[2] for item in US_SCAN_UNIVERSE})
    f1, f2, f3, f4 = st.columns([1.85, 0.95, 0.95, 0.95], gap="small")
    with f1:
        mode_map = {
            "swing_3d": "⚡ 3일 스윙 최적",
            "tv_modern": "TV 5대 전략",
            "pullback": "눌림목 스윙",
        }
        us_mode = st.segmented_control(
            "검색 전략",
            options=list(mode_map.keys()),
            format_func=lambda k: mode_map[k],
            default="swing_3d",
            key="us_scan_mode",
        ) or "swing_3d"
    with f2:
        min_score = st.slider(
            "최소 스윙 점수",
            min_value=40,
            max_value=90,
            value=60,
            step=2,
            disabled=(us_mode == "pullback"),
            key="us_scan_min_score",
        )
    with f3:
        max_rsi = st.slider(
            "최대 RSI14",
            min_value=30,
            max_value=85,
            value=74 if us_mode != "pullback" else 52,
            step=1,
            key="us_scan_max_rsi",
        )
    with f4:
        min_rvol = st.slider(
            "최소 RVOL",
            min_value=0.3,
            max_value=2.5,
            value=0.6,
            step=0.1,
            key="us_scan_min_rvol",
        )

    opt_col1, opt_col2, opt_col3 = st.columns([1.7, 0.95, 1.15], vertical_alignment="bottom", gap="small")
    with opt_col1:
        selected_sectors = st.multiselect(
            "섹터 필터 (미선택 시 전체 40종목)",
            options=all_sectors,
            default=[],
            key="us_scan_sectors",
        )
    with opt_col2:
        req_supertrend = st.checkbox(
            "SuperTrend 상승만",
            value=False,
            disabled=(us_mode == "pullback"),
            key="us_scan_req_st",
        )
    with opt_col3:
        run_clicked = st.button("🔍 미국주식 3일 스윙 스캔", type="primary", width="stretch", key="run_us_scan_btn")

    if run_clicked:
        st.session_state["us_scan_complete"] = False
        st.session_state["us_scan_relaxed"] = False
        try:
            cfg = USScannerConfig(
                mode=us_mode,
                min_confluence_score=int(min_score),
                require_supertrend_bull=bool(req_supertrend),
                max_rsi=float(max_rsi),
                min_rvol=float(min_rvol),
                sectors=tuple(selected_sectors),
            )
            with st.spinner("미국 대표 주도주 스윙 위치 + 추세·유동성·퀀트 검증 분석 중..."):
                us_results = run_us_scanner(cfg)
                if us_results.empty:
                    relaxed_cfg = USScannerConfig(
                        mode="swing_3d",
                        min_confluence_score=40,
                        require_supertrend_bull=False,
                        max_rsi=85.0,
                        min_rvol=0.0,
                        sectors=tuple(selected_sectors),
                    )
                    us_results = run_us_scanner(relaxed_cfg).head(5)
                    st.session_state["us_scan_relaxed"] = not us_results.empty
            st.session_state["us_scan_results"] = us_results
            st.session_state["us_scan_complete"] = True
        except Exception as exc:
            LOGGER.exception("미국주식 스캔 실패")
            st.error(f"미국주식 스캔을 완료하지 못했습니다: {exc}")

    if not st.session_state.get("us_scan_complete"):
        st.info("상단 조건을 선택한 뒤 스캔을 실행해 눌림 반등·응축 돌파 등 스윙 후보를 검색하세요.")
        return

    us_results: pd.DataFrame = st.session_state["us_scan_results"]
    if us_results.empty:
        st.info("조건을 충족하는 미국주식 종목이 없습니다. 섹터 필터를 비우거나 다시 검색해 보세요.")
        return
    if st.session_state.get("us_scan_relaxed"):
        st.info("설정한 엄격 조건 통과 종목이 없어, 현재 기준 3일 스윙 점수 상위 5개 참고 후보를 표시합니다.")

    us_results = us_results.drop(columns=["Half-Kelly(%)", "추천 주수", "추천 금액($)"], errors="ignore")

    us_results = _apply_gpt_primary_screener_review(st, us_results, market="US", key="us_swing")

    top_m1, top_m2, top_m3 = st.columns(3, gap="small")
    top_m1.metric("3일 스윙 후보", f"{len(us_results)}개")
    top_m2.metric("최고 스윙 점수", f"{int(us_results['TV 점수'].max())}점", str(us_results.iloc[0]["티커"]), delta_color="off", delta_arrow="off")
    top_m3.metric(
        "평균 3일 기대폭",
        f"±{float(us_results['3일 기대폭(%)'].mean()):.1f}%" if "3일 기대폭(%)" in us_results else f"{float(us_results['RVOL'].mean()):.2f}x",
    )
    _render_swing_podium(st, us_results, is_us=True)

    view_mode = st.segmented_control(
        "보기 방식",
        options=["표 보기 (PC)", "카드 보기 (모바일)"],
        default="표 보기 (PC)",
        key="us_scan_view_mode",
        label_visibility="collapsed",
    ) or "표 보기 (PC)"

    if view_mode.startswith("카드"):
        for _, row in us_results.iterrows():
            name = html.escape(str(row["종목명"]))
            ticker = html.escape(str(row["티커"]))
            sector = html.escape(str(row["섹터"]))
            price = float(row["현재가($)"])
            chg = float(row["등락률(%)"])
            chg_cls = "flow-positive" if chg > 0 else ("flow-negative" if chg < 0 else "flow-neutral")
            tv_score = int(row["TV 점수"])
            gpt_score = row.get("GPT 점수")
            gpt_verdict_text = html.escape(str(row.get("GPT 판정", "미평가")))
            gpt_score_text = f"{int(gpt_score)}점" if pd.notna(gpt_score) else "미평가"
            setup = html.escape(str(row.get("셋업 유형", "")))
            rsi2 = float(row.get("RSI(2)", row["RSI14"]))
            rvol = float(row["RVOL"])
            stop = float(row["추천손절($)"])
            target = float(row["목표가($)"])
            reason = html.escape(str(row["추천 사유"]))
            chart_url = html.escape(str(row["차트"]), quote=True)
            st.markdown(
                f"""
                <article class="scan-card">
                  <div><strong>{name}</strong> <span style="color:#94A3B8;">{ticker} · {sector}</span> <span class="soft-pill" style="float:right;">{tv_score}점 · {setup}</span></div>
                  <div class="podium-levels"><strong>Astra 최종판정</strong> {gpt_verdict_text} &nbsp;·&nbsp; <strong>Astra 점수</strong> {gpt_score_text}</div>
                  <div class="scan-card-grid">
                    <div>현재가<br><strong>${price:,.2f}</strong></div>
                    <div>등락률<br><strong class="{chg_cls}">{chg:+.2f}%</strong></div>
                    <div>RSI(2) / RVOL<br><strong>{rsi2:.1f} / {rvol:.2f}x</strong></div>
                    <div>3일 손절 / 목표<br><strong>${stop:,.2f} / ${target:,.2f}</strong></div>
                  </div>
                  <div style="color:#CBD5E1; font-size:.8rem;">{reason}</div>
                  <a href="{chart_url}" target="_blank" rel="noopener noreferrer">트레이딩뷰 차트 열기 ↗</a>
                </article>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.dataframe(
            us_results.style.map(_signed_number_style, subset=["등락률(%)"]),
            width="stretch",
            hide_index=True,
            column_config={
                "종목명": st.column_config.TextColumn("종목명", width="medium"),
                "티커": st.column_config.TextColumn("티커", width="small"),
                "섹터": st.column_config.TextColumn("섹터", width="medium"),
                "현재가($)": st.column_config.NumberColumn("현재가", format="$%,.2f", width="small"),
                "등락률(%)": st.column_config.NumberColumn("등락률", format="%+.2f%%", width="small"),
                "TV 점수": st.column_config.NumberColumn("3일 점수", format="%d점", width="small"),
                "GPT 점수": st.column_config.NumberColumn("Astra 점수", format="%d점", width="small"),
                "GPT 판정": st.column_config.TextColumn("Astra 최종판정", width="small"),
                "GPT 근거": st.column_config.TextColumn("Astra 판단 근거", width="large"),
                "셋업 유형": st.column_config.TextColumn("셋업", width="medium"),
                "SEPA": st.column_config.TextColumn("SEPA", width="small"),
                "ML 승률(%)": st.column_config.NumberColumn("ML 승률", format="%.1f%%", width="small"),
                "Half-Kelly(%)": st.column_config.NumberColumn("Kelly 비중", format="%.1f%%", width="small"),
                "추천 주수": st.column_config.NumberColumn("추천 주수", format="%d주", width="small"),
                "추천 금액($)": st.column_config.NumberColumn("추천 금액", format="$%,.2f", width="small"),
                "RSI(2)": st.column_config.NumberColumn("RSI(2)", format="%.1f", width="small"),
                "RSI14": st.column_config.NumberColumn("RSI14", format="%.1f", width="small"),
                "RVOL": st.column_config.NumberColumn("RVOL", format="%.2fx", width="small"),
                "3일 기대폭(%)": st.column_config.NumberColumn("3일 기대폭", format="±%.1f%%", width="small"),
                "추천손절($)": st.column_config.NumberColumn("3일 손절", format="$%,.2f", width="small"),
                "목표가($)": st.column_config.NumberColumn("1차 목표", format="$%,.2f", width="small"),
                "2차목표($)": st.column_config.NumberColumn("2차 목표", format="$%,.2f", width="small"),
                "추천 사유": st.column_config.TextColumn("3일 스윙 판단 사유", width="large"),
                "차트": st.column_config.LinkColumn("차트", display_text="열기 ↗", width="small"),
            },
        )

    us_chart_rows = [
        (
            f"{r['종목명']} ({r['티커']}) · {int(r['TV 점수'])}점 ({r.get('셋업 유형', '')})",
            str(r["티커"]),
            str(r["티커"]),
        )
        for _, r in us_results.head(15).iterrows()
    ]
    _render_inline_swing_chart(st, key_prefix="us_3d", rows=us_chart_rows, currency="USD")

    telegram_config = ScannerConfig.from_environment()
    tg_col, csv_col = st.columns(2, gap="small")
    with tg_col:
        if st.button(
            "📨 텔레그램으로 전송",
            disabled=not telegram_config.telegram_enabled,
            width="stretch",
            key="send_us_scan_tg",
        ):
            try:
                send_telegram(format_us_scan_alert(us_results), telegram_config)
                st.success("텔레그램으로 미국주식 스캔 결과를 전송했습니다.")
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                LOGGER.exception("미국주식 텔레그램 전송 실패")
                st.error(f"텔레그램 전송에 실패했습니다: {exc}")
    with csv_col:
        st.download_button(
            "📥 CSV 다운로드",
            data=us_results.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"minhoview_us_scan_{date.today():%Y%m%d}.csv",
            mime="text/csv",
            width="stretch",
            key="dl_us_scan_csv",
        )


def _format_money(amount: float, currency: str, signed: bool = False) -> str:
    sign = "+" if signed else ""
    if currency == "USD":
        return f"{amount:{sign},.2f} USD" if not signed else f"${amount:+,.2f}"
    return f"{amount:{sign},.0f}원"


def _tradingview_chart_url(chart_exchange: str, ticker: str) -> str:
    if chart_exchange == "US":
        return f"https://www.tradingview.com/chart/?symbol={ticker}"
    if chart_exchange == "UPBIT" and ticker.startswith("KRW-"):
        coin = ticker.split("-", 1)[1]
        return f"https://www.tradingview.com/chart/?symbol=UPBIT:{coin}KRW"
    return f"https://www.tradingview.com/chart/?symbol={chart_exchange}:{ticker}"


def _summarize_bot_account(
    loader: Any,
    *,
    default_initial: float,
    currency: str,
    live_quotes: dict[str, LiveQuote] | None = None,
) -> dict[str, Any]:
    try:
        account = loader()
    except Exception:
        return {
            "ok": False,
            "equity": default_initial,
            "pnl": 0.0,
            "return_pct": 0.0,
            "holdings_count": 0,
            "closed_count": 0,
            "last_updated": "오류",
            "currency": currency,
            "is_live": False,
            "holdings_tickers": (),
        }
    initial = float(account.get("initial_capital", default_initial))
    history = account.get("history", [])
    holdings = account.get("holdings", {}) or {}
    is_live = False
    if holdings and live_quotes:
        live_holdings_val = 0.0
        for ticker, pos in holdings.items():
            q = live_quotes.get(ticker)
            if q is not None and q.price > 0:
                price = q.price
                is_live = True
            else:
                price = float(pos.get("current_price", pos.get("buy_price", 0.0)))
            live_holdings_val += price * float(pos.get("shares", 0.0))
        equity = float(account.get("cash", 0.0)) + live_holdings_val
    else:
        equity = float(history[-1]["equity"]) if history else float(account.get("cash", initial))
    pnl = equity - initial
    return_pct = (pnl / initial * 100.0) if initial else 0.0
    return {
        "ok": True,
        "equity": equity,
        "pnl": pnl,
        "return_pct": return_pct,
        "holdings_count": len(holdings),
        "closed_count": len(account.get("closed_trades", account.get("trades", []))),
        "last_updated": account.get("last_updated_date") or "대기 중",
        "currency": currency,
        "is_live": is_live,
        "holdings_tickers": tuple(sorted(holdings.keys())),
        "invested_ratio": max(0.0, min(100.0, (1.0 - float(account.get("cash", 0.0)) / equity) * 100.0)) if equity > 0 else 0.0,
    }


def _render_paper_dashboard(
    st: Any,
    *,
    account_id: str,
    title: str,
    subtitle: str,
    accent_color: str,
    start_date_label: str,
    chart_exchange: str,
    currency: str = "KRW",
    initial_capital: float = float(INITIAL_CAPITAL),
    account_loader: Any,
    update_runner: Any,
    reset_runner: Any,
    supports_tv_mode: bool = False,
    supports_scalp_mode: bool = False,
    supports_mid_long_mode: bool = False,
    bot_position_badge: str = "",
    live_quotes_provider: Any | None = None,
    clear_live_quotes: Any | None = None,
) -> None:
    try:
        account = account_loader()
    except RuntimeError as exc:
        LOGGER.exception("가상계좌 상태 읽기 실패")
        st.error(str(exc))
        return

    is_usd = currency == "USD"
    crypto_format = chart_exchange == "UPBIT"
    base_capital = float(account.get("initial_capital", initial_capital))
    history = account["history"]
    holdings = account["holdings"]
    trades = account.get("closed_trades", account.get("trades", []))
    trade_logs = account.get("trade_logs", [])
    if is_usd:
        price_format = "$%,.2f"
        pnl_col_format = "$%+,.2f"
        amount_col_format = "$%,.2f"
        fee_col_format = "$%,.2f"
        qty_col_format = "%,.4f"
        capital_label = f"${base_capital:,.0f}"
        equity_unit = "USD"
    elif crypto_format:
        price_format = "%,.4f원"
        pnl_col_format = "%+,.0f원"
        amount_col_format = "%,.0f원"
        fee_col_format = "%,.2f원"
        qty_col_format = "%,.6f"
        capital_label = f"{base_capital:,.0f}원"
        equity_unit = "원"
    else:
        price_format = "%,d원"
        pnl_col_format = "%+,.0f원"
        amount_col_format = "%,.0f원"
        fee_col_format = "%,.0f원"
        qty_col_format = "%,d"
        capital_label = f"{base_capital:,.0f}원"
        equity_unit = "원"

    # Real-time mark-to-market price tracking overlay for held positions
    live_quotes: dict[str, LiveQuote] = {}
    if holdings and live_quotes_provider is not None:
        try:
            live_quotes = live_quotes_provider(chart_exchange, tuple(sorted(holdings.keys())))
        except Exception as exc:
            LOGGER.warning("%s 실시간 시세 트래킹 실패: %s", title, exc)
            live_quotes = {}

    live_tracked = bool(holdings and any(t in live_quotes for t in holdings))
    live_time = next((q.fetched_at for q in live_quotes.values() if q.fetched_at), "")

    if live_tracked:
        live_holdings_val = sum(
            (live_quotes[t].price if t in live_quotes else float(pos["current_price"])) * float(pos["shares"])
            for t, pos in holdings.items()
        )
        equity = float(account["cash"]) + live_holdings_val
    else:
        equity = float(history[-1]["equity"]) if history else float(account["cash"])
    pnl = equity - base_capital
    return_pct = (pnl / base_capital * 100.0) if base_capital else 0.0
    account_start_date = str(account.get("start_date", start_date_label)).replace("-", ".")
    winning_trades = sum(float(trade["realized_pnl"]) > 0 for trade in trades)
    win_rate = winning_trades / len(trades) * 100.0 if trades else 0.0
    cash_ratio = float(account["cash"]) / equity * 100.0 if equity else 0.0

    mode_state_key = f"bot_strategy_mode_{account_id}"
    default_mode = (
        "scalp"
        if supports_scalp_mode
        else ("swing_mid_long" if supports_mid_long_mode else ("tv_modern" if supports_tv_mode else "swing_3d"))
    )
    selected_mode = st.session_state.get(mode_state_key, default_mode)

    # Show persisted feedback from previous update click (never lost on st.rerun!)
    feedback_key = f"bot_update_feedback_{account_id}"
    feedback = st.session_state.pop(feedback_key, None)
    if feedback:
        level, msg = feedback
        if level == "success":
            st.success(msg)
        elif level == "info":
            st.info(msg)
        else:
            st.warning(msg)

    tracking_pill = (
        f'<span class="soft-pill" style="color:#10B981;border-color:rgba(16,185,129,0.35);">🟢 실시간 시세 트래킹 · {html.escape(live_time)}</span>'
        if live_tracked
        else '<span class="soft-pill">대기/종가 기준</span>'
    )
    exec_st = get_execution_status()
    broker_ready_here = exec_st["upbit_configured"] if chart_exchange == "UPBIT" else exec_st["stock_broker_configured"]
    if exec_st["kill_switch"]:
        broker_pill = '<span class="soft-pill" style="color:#F43F5E;border-color:rgba(244,63,94,0.4);">🚨 킬스위치 정지</span>'
    elif exec_st["live_trading"] and broker_ready_here:
        if chart_exchange != "UPBIT" and exec_st["stock_broker_is_paper"]:
            mode_lbl = (
                "🟡 키움 모의(MOCK) 실주문 ON"
                if exec_st.get("stock_broker") == "KIWOOM"
                else "🟡 한투 모의(VTS) 실주문 ON"
            )
        else:
            mode_lbl = "🟢 브로커 실주문 ON"
        broker_pill = f'<span class="soft-pill" style="color:#E8C67A;border-color:rgba(232,198,122,0.45);">{mode_lbl}</span>'
    else:
        broker_pill = '<span class="soft-pill">🔒 브로커 DRY RUN · 시그널 매도 ON</span>'

    scalp_pill = ""
    rt_status: dict[str, Any] = {}
    eff_scalp_ai_mode = "per_trade"
    if supports_scalp_mode:
        rt_status = load_realtime_status()
        if rt_status.get("is_live"):
            ws_tag = "WS 연결" if rt_status.get("ws_connected") else "재연결 중"
            watched_cnt = int(rt_status.get("watched_count") or 0)
            scalp_lbl = f"🟢 1초 실시간 데몬 ON ({ws_tag} · {watched_cnt}종목)"
            scalp_pill = f'<span class="soft-pill" style="color:#10B981;border-color:rgba(16,185,129,0.45);">{html.escape(scalp_lbl)}</span>'
        else:
            last_bar_disp = str(account.get("last_scalp_bar") or "").replace("T", " ")[:16]
            scalp_lbl = f"⚡ 하이브리드 초단타 · {last_bar_disp}" if last_bar_disp else "⚡ 하이브리드 초단타 (1초 청산 · 1분봉+호가)"
            scalp_pill = f'<span class="soft-pill" style="color:#E8C67A;border-color:rgba(232,198,122,0.45);">{html.escape(scalp_lbl)}</span>'
        ai_pill_txt = "🧠 Astra 건별 최종심사 · Gemini/퀀트 자문"
        scalp_pill += f'<span class="soft-pill" style="color:#93C5FD;border-color:rgba(147,197,253,0.4);">{html.escape(ai_pill_txt)}</span>'
        circuit_until = str(account.get("scalp_circuit_until") or "")
        if circuit_until:
            try:
                c_dt = datetime.fromisoformat(circuit_until)
                if c_dt.tzinfo is None:
                    c_dt = c_dt.replace(tzinfo=KST)
                else:
                    c_dt = c_dt.astimezone(KST)
                if datetime.now(KST) < c_dt:
                    scalp_pill += f'<span class="soft-pill" style="color:#FB7185;border-color:rgba(244,63,94,0.45);">🧊 냉각기 ({c_dt.strftime("%H:%M")}까지)</span>'
            except ValueError:
                pass
    elif bot_position_badge:
        scalp_pill = f'<span class="soft-pill" style="color:#E8C67A;border-color:rgba(232,198,122,0.45);">{html.escape(bot_position_badge)}</span>'

    # Intuitive top bar: Bot info on left, immediate primary + live refresh buttons on right
    head_left, head_mid, head_right = st.columns([3.0, 0.95, 1.05], vertical_alignment="center")
    with head_left:
        pills_html = "".join(
            p for p in (
                f'<span class="soft-pill">초기자본 {html.escape(capital_label)}</span>',
                f'<span class="soft-pill">확정 반영: {html.escape(str(account["last_updated_date"] or "대기 중"))}</span>',
                scalp_pill,
                tracking_pill,
                broker_pill,
            )
            if p
        )
        st.markdown(
            f'<div class="bot-header-clean">'
            f'<div class="bot-header-meta">'
            f'<span class="accent-dot" style="background:{accent_color};"></span>'
            f'<span class="bot-header-title">{html.escape(title)}</span>'
            f'{pills_html}'
            f'</div>'
            f'<p class="bot-header-sub">{html.escape(subtitle)} · 시작일 {html.escape(account_start_date)}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with head_mid:
        if st.button(
            "⚡ 시세 갱신",
            key=f"refresh_live_{account_id}",
            width="stretch",
        ):
            if clear_live_quotes is not None:
                clear_live_quotes()
            st.session_state[feedback_key] = ("info", f"{title} 보유 종목 실시간 시세를 새로 조회했습니다.")
            st.rerun()
    with head_right:
        if st.button(
            "↻ 지금 업데이트",
            key=f"manual_update_{account_id}",
            type="primary",
            width="stretch",
        ):
            prev_date = account.get("last_updated_date")
            prev_scalp = account.get("last_scalp_bar")
            prev_count = len(holdings)
            prev_closed = len(trades)
            try:
                spin_msg = (
                    f"{title} 하이브리드 1분봉·호가 스캘핑 스캔 및 실시간 청산 점검 중..."
                    if selected_mode == "scalp"
                    else f"{title} 최신 확정 데이터 및 전략 스캔 반영 중..."
                )
                hybrid_res: dict[str, Any] | None = None
                with st.spinner(spin_msg):
                    if supports_scalp_mode and selected_mode == "scalp":
                        hybrid_res = run_hybrid_once_sync(ai_mode=eff_scalp_ai_mode)
                        updated = hybrid_res["account"]
                    elif supports_tv_mode or supports_scalp_mode or supports_mid_long_mode:
                        updated = update_runner(strategy_mode=selected_mode, force_rescan=True)
                    else:
                        updated = update_runner(strategy_mode="swing_3d")
                if clear_live_quotes is not None:
                    clear_live_quotes()
                new_date = updated.get("last_updated_date")
                new_scalp = updated.get("last_scalp_bar")
                new_count = len(updated.get("holdings", {}))
                new_closed = len(updated.get("closed_trades", []))
                if selected_mode == "scalp":
                    bar_txt = str(new_scalp or new_date).replace("T", " ")[:19]
                    closed_diff = max(0, new_closed - prev_closed)
                    ai_lbl = "Astra 최종 건별심사"
                    cand_cnt = int((hybrid_res or {}).get("candidates_found", 0))
                    st.session_state[feedback_key] = (
                        "success" if (new_count != prev_count or closed_diff > 0 or new_scalp != prev_scalp) else "info",
                        f"⚡ {title} 하이브리드 스캘핑 완료 ({bar_txt} · AI:{ai_lbl} · 후보 {cand_cnt}건) · 보유 {new_count}/5 · 이번 청산 {closed_diff}건",
                    )
                elif new_count > prev_count:
                    st.session_state[feedback_key] = (
                        "success",
                        f"{title} 업데이트 완료: 신규 {new_count - prev_count}종목 편입 (총 보유 {new_count}/5 · 기준일 {new_date})",
                    )
                elif new_date != prev_date:
                    st.session_state[feedback_key] = (
                        "success",
                        f"{title} 업데이트 완료: 기준일 {new_date} 반영 (보유 {new_count}/5)",
                    )
                elif new_count == 0:
                    st.session_state[feedback_key] = (
                        "info",
                        f"기준일({new_date}) 스캔을 완료했으나 현재 시장 필터·전략 조건을 충족하는 신규 진입 종목이 없습니다.",
                    )
                else:
                    st.session_state[feedback_key] = (
                        "info",
                        f"최신 확정 거래일({new_date})이 이미 반영되어 있으며 보유 {new_count}/5 종목의 실시간 시세를 갱신했습니다.",
                    )
                st.rerun()
            except Exception as exc:
                LOGGER.exception("수동 가상계좌 업데이트 실패")
                st.error(f"가상계좌 업데이트에 실패했습니다: {_sanitize_error_message(exc)}")

    kpis = st.columns(4, gap="small")
    kpis[0].metric(
        f"총 평가자산 ({equity_unit})",
        f"${equity:,.2f}" if is_usd else f"{equity:,.0f}원",
    )
    if is_usd:
        pnl_delta = f"-${abs(pnl):,.2f}" if pnl < -0.005 else (f"+${pnl:,.2f}" if pnl > 0.005 else "$0.00")
        pnl_zero = abs(pnl) <= 0.005
    else:
        pnl_delta = f"{pnl:+,.0f}원" if abs(pnl) >= 0.5 else "0원"
        pnl_zero = abs(pnl) < 0.5
    kpis[1].metric(
        "누적 수익률",
        f"{return_pct:+.2f}%",
        delta=pnl_delta,
        delta_color="off" if pnl_zero else "normal",
        delta_arrow="off" if pnl_zero else "auto",
    )
    kpis[2].metric("승률", f"{win_rate:.1f}%", f"완료 {len(trades)}건", delta_color="off", delta_arrow="off")
    kpis[3].metric("보유 종목", f"{len(holdings)} / 5", f"현금 {cash_ratio:.1f}%", delta_color="off", delta_arrow="off")

    tab_overview, tab_logs, tab_settings = st.tabs(
        ["📊 자산 · 보유종목", "📋 거래 · 체결 로그", "⚙️ 전략 · 계좌 관리"],
        key=f"mv_bot_subtab_{account_id}",
        on_change="rerun",
    )

    def _render_sub_overview() -> None:
        if history:
            frame = pd.DataFrame(history)
            frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
            few_points = len(frame) <= 3
            trace_mode = "lines+markers" if few_points else "lines"
            marker_cfg = {"size": 7} if few_points else None
            figure = make_subplots(specs=[[{"secondary_y": True}]])
            figure.add_trace(
                go.Scatter(
                    x=frame["date"],
                    y=frame["return_pct"],
                    name="누적 수익률",
                    mode=trace_mode,
                    line={"color": accent_color, "width": 2.4},
                    marker=marker_cfg,
                    fill="tozeroy" if not few_points else None,
                    fillcolor="rgba(49, 130, 246, 0.14)",
                    hovertemplate="%{x|%Y-%m-%d}<br>수익률 %{y:+.2f}%<extra></extra>",
                ),
                secondary_y=False,
            )
            equity_hover = (
                "%{x|%Y-%m-%d}<br>평가자산 $%{y:,.2f}<extra></extra>"
                if is_usd
                else "%{x|%Y-%m-%d}<br>평가자산 %{y:,.0f}원<extra></extra>"
            )
            figure.add_trace(
                go.Scatter(
                    x=frame["date"],
                    y=frame["equity"],
                    name="총 평가자산",
                    mode=trace_mode,
                    line={"color": "#00C48C", "width": 2},
                    marker=marker_cfg,
                    hovertemplate=equity_hover,
                ),
                secondary_y=True,
            )
            figure.add_hline(y=base_capital, line_dash="dot", line_color="#475569", secondary_y=True)
            figure.update_layout(
                height=310,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#CBD5E1", "family": "Pretendard, Inter, sans-serif"},
                legend={"orientation": "h", "y": 1.12, "x": 0},
                margin={"l": 8, "r": 8, "t": 28, "b": 16},
                hovermode="x unified",
            )
            xaxis_kwargs: dict[str, Any] = {
                "gridcolor": "rgba(148, 163, 184, 0.08)",
                "tickformat": "%Y-%m-%d",
            }
            if len(frame) <= 2:
                min_dt = frame["date"].min().to_pydatetime() - timedelta(days=1)
                max_dt = frame["date"].max().to_pydatetime() + timedelta(days=1)
                xaxis_kwargs["range"] = [
                    min_dt.strftime("%Y-%m-%d"),
                    max_dt.strftime("%Y-%m-%d"),
                ]
                xaxis_kwargs["dtick"] = 86_400_000
            figure.update_xaxes(**xaxis_kwargs)

            ret_min, ret_max = float(frame["return_pct"].min()), float(frame["return_pct"].max())
            y1_kwargs: dict[str, Any] = {
                "title_text": "수익률(%)",
                "gridcolor": "rgba(148, 163, 184, 0.08)",
                "tickformat": "+.2f",
            }
            if (ret_max - ret_min) < 0.1:
                y1_kwargs["range"] = [min(ret_min - 2.0, -2.0), max(ret_max + 2.0, 2.0)]
            figure.update_yaxes(**y1_kwargs, secondary_y=False)

            eq_min, eq_max = float(frame["equity"].min()), float(frame["equity"].max())
            y2_kwargs: dict[str, Any] = {
                "title_text": f"자산({equity_unit})",
                "gridcolor": "rgba(148, 163, 184, 0.08)",
                "tickformat": "$,.0f" if is_usd else ",.0f",
            }
            if (eq_max - eq_min) < max(base_capital * 0.001, 1e-6):
                y2_kwargs["range"] = [base_capital * 0.95, base_capital * 1.05]
            figure.update_yaxes(**y2_kwargs, secondary_y=True)
            st.plotly_chart(figure, width="stretch", config={"displayModeBar": False, "responsive": True})
        else:
            st.info("우측 상단 '지금 업데이트'를 누르거나 첫 거래일 마감 후 수익률 곡선이 자동 기록됩니다.")

        st.markdown('<div class="sub-label">현재 보유 포지션 (실시간 시세 트래킹)</div>', unsafe_allow_html=True)
        if holdings:
            holding_rows = []
            track_cards_html: list[str] = []
            p_disp = (lambda v: f"${v:,.2f}") if is_usd else ((lambda v: f"₩{v:,.2f}" if v < 1000 else f"₩{v:,.0f}") if crypto_format else (lambda v: f"₩{v:,.0f}"))
            for ticker, position in holdings.items():
                quantity = float(position["shares"])
                buy_p = float(position["buy_price"])
                buy_cost = buy_p * quantity + float(position["buy_fee"])
                quote = live_quotes.get(ticker)
                live_price = quote.price if (quote is not None and quote.price > 0) else float(position["current_price"])
                marked_value = live_price * quantity
                unrealized_pct = (marked_value / buy_cost - 1.0) * 100.0 if buy_cost else 0.0
                stop_p = float(position["stop_price"])
                target_p = float(position["target_price"])
                to_target = ((target_p / live_price - 1.0) * 100.0) if live_price else 0.0
                to_stop = ((stop_p / live_price - 1.0) * 100.0) if live_price else 0.0
                if live_price <= stop_p:
                    track_status = "🔴 손절가 도달"
                elif live_price >= target_p:
                    track_status = "🟢 목표가 도달"
                elif to_stop > -2.5:
                    track_status = f"⚠️ 손절 근접 ({to_stop:+.1f}%)"
                elif to_target < 3.0:
                    track_status = f"🎯 목표 근접 ({to_target:+.1f}%)"
                else:
                    track_status = f"목표 {to_target:+.1f}% · 손절 {to_stop:+.1f}%"
                if position.get("tp1_taken"):
                    track_status = f"🎯 TP1 분할완료(러너) · {track_status}"

                span = max(target_p - stop_p, 1e-9)
                cur_pos_pct = max(2.0, min(98.0, (live_price - stop_p) / span * 100.0))
                buy_pos_pct = max(5.0, min(95.0, (buy_p - stop_p) / span * 100.0))
                ret_cls = "ret-up" if unrealized_pct > 0.05 else ("ret-down" if unrealized_pct < -0.05 else "ret-flat")
                pin_color = "#10B981" if unrealized_pct >= 0 else "#F43F5E"
                tv_link = html.escape(_tradingview_chart_url(chart_exchange, ticker), quote=True)
                track_cards_html.append(
                    f'<div class="pos-track-card">'
                    f'  <div class="pos-track-head">'
                    f'    <div><strong>{html.escape(str(position["name"]))}</strong> <span class="pos-track-code">{html.escape(str(ticker))}</span></div>'
                    f'    <span class="ret-pill {ret_cls}">{unrealized_pct:+.2f}%</span>'
                    f'  </div>'
                    f'  <div class="pos-track-price-line">'
                    f'    <span class="pos-live-price">{html.escape(p_disp(live_price))}</span>'
                    f'    <a class="pos-tv-link" href="{tv_link}" target="_blank" rel="noopener noreferrer">차트 ↗</a>'
                    f'  </div>'
                    f'  <div class="pos-range-bar">'
                    f'    <div class="pos-range-fill" style="width:{cur_pos_pct:.1f}%;background:linear-gradient(90deg,#F43F5E,#D4AF63,#10B981);"></div>'
                    f'    <div class="pos-buy-tick" style="left:{buy_pos_pct:.1f}%;" title="매수가"></div>'
                    f'    <div class="pos-cur-pin" style="left:{cur_pos_pct:.1f}%;background:{pin_color};"></div>'
                    f'  </div>'
                    f'  <div class="pos-range-labels">'
                    f'    <span>손절 {html.escape(p_disp(stop_p))}</span>'
                    f'    <span style="color:#E2E8F0;">{html.escape(track_status)}</span>'
                    f'    <span>목표 {html.escape(p_disp(target_p))}</span>'
                    f'  </div>'
                    f'</div>'
                )
                row_data: dict[str, Any] = {
                    "종목명(코드)": f"{position['name']} ({ticker})",
                    "매수일": position["buy_date"],
                    "매수가": position["buy_price"],
                    "실시간 현재가": live_price,
                    "평가손익(%)": unrealized_pct,
                    "당일(%)": quote.change_pct if (quote is not None and quote.change_pct is not None) else 0.0,
                    "트래킹 상태": track_status,
                    "손절가": stop_p,
                    "목표가": target_p,
                    "차트": _tradingview_chart_url(chart_exchange, ticker),
                }
                if position.get("tv_score") is not None:
                    row_data["TV 점수"] = f"{int(position['tv_score'])}점 · {position.get('tv_tags', '')}".strip(" ·")
                if position.get("sepa_score"):
                    row_data["SEPA"] = str(position["sepa_score"])
                if position.get("ml_win_prob") is not None:
                    row_data["ML 승률"] = f"{float(position['ml_win_prob']):.1f}%"
                if position.get("ai_score") is not None:
                    row_data["AI 심사"] = f"{int(position['ai_score'])}점 · {position.get('ai_reason', '')}".strip(" ·")
                holding_rows.append(row_data)
            st.markdown('<div class="pos-track-grid">' + "".join(track_cards_html) + "</div>", unsafe_allow_html=True)
            holdings_df = pd.DataFrame(holding_rows)
            st.dataframe(
                holdings_df.style.map(_signed_number_style, subset=["평가손익(%)", "당일(%)"]),
                width="stretch",
                hide_index=True,
                column_config={
                    "매수가": st.column_config.NumberColumn(format=price_format),
                    "실시간 현재가": st.column_config.NumberColumn(format=price_format),
                    "평가손익(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "당일(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "트래킹 상태": st.column_config.TextColumn(width="medium"),
                    "손절가": st.column_config.NumberColumn(format=price_format),
                    "목표가": st.column_config.NumberColumn(format=price_format),
                    "차트": st.column_config.LinkColumn(display_text="차트 ↗", width="small"),
                },
            )
        else:
            empty_hint = "우측 상단 '↻ 지금 업데이트'를 누르면 최신 시그널 조건을 즉시 스캔합니다."
            if supports_scalp_mode:
                if rt_status.get("is_live"):
                    empty_hint = f"Astra가 최종 진입을 승인할 때만 매수합니다. 1초 WebSocket 데몬이 거래대금 상위 {int(rt_status.get('watched_count') or 20)}개 코인을 감시 중입니다."
                else:
                    empty_hint = "후보 조건 충족 후 Gemini·로컬 분석을 Astra에 전달하고, Astra 최종 승인 시에만 진입합니다."
            st.markdown(
                f'<div class="empty-state-card">'
                f'  <div class="empty-state-title">현재 보유 중인 종목이 없습니다</div>'
                f'  <div class="empty-state-desc">{html.escape(empty_hint)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    def _render_sub_logs() -> None:
        st.markdown('<div class="sub-label">완료된 거래 내역</div>', unsafe_allow_html=True)
        if trades:
            pnl_label = f"실현손익({equity_unit})"
            trade_frame = pd.DataFrame(
                [
                    {
                        "매수일": trade["buy_date"],
                        "매도일": trade["sell_date"],
                        "종목명": f"{trade['name']} ({trade['ticker']})",
                        "매수가": trade["buy_price"],
                        "매도가": trade["sell_price"],
                        "수익률(%)": trade["return_pct"],
                        pnl_label: trade["realized_pnl"],
                        "사유": trade["reason"],
                    }
                    for trade in reversed(trades)
                ]
            )
            st.dataframe(
                trade_frame,
                width="stretch",
                hide_index=True,
                column_config={
                    "매수가": st.column_config.NumberColumn(format=price_format),
                    "매도가": st.column_config.NumberColumn(format=price_format),
                    "수익률(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    pnl_label: st.column_config.NumberColumn(format=pnl_col_format),
                },
            )
        else:
            st.caption("아직 청산 완료된 거래가 없습니다.")

        st.markdown('<div class="sub-label" style="margin-top:14px;">전체 체결 로그</div>', unsafe_allow_html=True)
        if trade_logs:
            amt_label = f"체결금액({equity_unit})"
            fee_label = f"수수료({equity_unit})"
            rpnl_label = f"실현손익({equity_unit})"

            def _fmt_opt_pnl(val: Any) -> str:
                if val is None or pd.isna(val):
                    return "—"
                num = float(val)
                if is_usd:
                    return f"-${abs(num):,.2f}" if num < 0 else f"+${num:,.2f}"
                return f"{num:+,.0f}원"

            def _fmt_opt_pct(val: Any) -> str:
                if val is None or pd.isna(val):
                    return "—"
                return f"{float(val):+.2f}%"

            log_frame = pd.DataFrame(
                [
                    {
                        "일시": event["timestamp"][:19].replace("T", " "),
                        "구분": event["side"],
                        "종목": f"{event['name']} ({event['ticker']})",
                        "체결가": event["fill_price"],
                        "수량": event["quantity"],
                        amt_label: event["amount"],
                        fee_label: event["fee_tax"],
                        "사유": event["reason"],
                        rpnl_label: _fmt_opt_pnl(event.get("realized_pnl")),
                        "수익률(%)": _fmt_opt_pct(event.get("return_pct")),
                    }
                    for event in sorted(trade_logs, key=lambda item: item["timestamp"], reverse=True)
                ]
            )
            st.dataframe(
                log_frame.style.map(_signed_text_style, subset=[rpnl_label, "수익률(%)"]),
                width="stretch",
                hide_index=True,
                column_config={
                    "체결가": st.column_config.NumberColumn(format=price_format),
                    "수량": st.column_config.NumberColumn(format=qty_col_format),
                    amt_label: st.column_config.NumberColumn(format=amount_col_format),
                    fee_label: st.column_config.NumberColumn(format=fee_col_format),
                    rpnl_label: st.column_config.TextColumn(),
                    "수익률(%)": st.column_config.TextColumn(),
                },
            )
        else:
            st.caption("기록된 체결 로그가 없습니다.")

        ai_decisions = account.get("ai_decisions", [])
        if ai_decisions:
            st.markdown('<div class="sub-label" style="margin-top:14px;">Astra 최종 매수·매도 판정 로그</div>', unsafe_allow_html=True)
            ai_df = pd.DataFrame(
                [
                    {
                        "일시": d.get("timestamp", "")[:19].replace("T", " "),
                        "종목": f"{d.get('name', '')} ({d.get('ticker', '')})",
                        "주문": "매도" if d.get("action") == "SELL" else "매수",
                        "Astra 최종판정": "✅ 승인" if d.get("approved") else "⛔ 보류",
                        "Astra 점수": d.get("score"),
                        "사유": d.get("reason", ""),
                        "모델": d.get("model", ""),
                    }
                    for d in reversed(ai_decisions[-30:])
                ]
            )
            st.dataframe(ai_df, width="stretch", hide_index=True)

        broker_orders = account.get("broker_orders", [])
        if broker_orders:
            st.markdown('<div class="sub-label" style="margin-top:14px;">🧾 브로커 주문 전송 내역 (실주문 / DRY RUN)</div>', unsafe_allow_html=True)
            bo_df = pd.DataFrame(
                [
                    {
                        "일시": o.get("timestamp", "")[:19].replace("T", " "),
                        "브로커": o.get("broker", ""),
                        "방향": o.get("side", ""),
                        "종목": f"{o.get('name', '')} ({o.get('symbol', '')})",
                        "가격": o.get("price", 0),
                        "수량": o.get("quantity", 0),
                        "모드": "🧪 DRY RUN" if o.get("dry_run") else ("🟡 VTS 모의" if o.get("paper_account") else "🟢 실주문"),
                        "결과": "✅ 접수" if o.get("accepted") else "⛔ 차단/실패",
                        "메시지": o.get("message", ""),
                    }
                    for o in reversed(broker_orders[-30:])
                ]
            )
            st.dataframe(bo_df, width="stretch", hide_index=True)

    def _render_sub_settings() -> None:
        if supports_tv_mode or supports_scalp_mode or supports_mid_long_mode:
            st.markdown('<div class="sub-label">매매 전략 모드</div>', unsafe_allow_html=True)
            mode_options: dict[str, str] = {}
            if supports_scalp_mode:
                mode_options["scalp"] = "⚡ 하이브리드 실시간 초단타 (1초 WebSocket 청산 · 1분봉+호가·체결강도 진입)"
            if supports_mid_long_mode:
                mode_options["swing_mid_long"] = "📈 중장기 포지션 스윙 (2~8주 · Minervini SEPA · SPY RS · 50일선 Chandelier 트레일링)"
            mode_options["tv_modern"] = "트레이딩뷰 멀티전략 (SMC · Squeeze · SuperTrend · VWAP)"
            mode_options["classic"] = "클래식 눌림목 스윙 (MA20/60 · RSI · 거래량)"
            picked = st.segmented_control(
                "전략 선택",
                options=list(mode_options.keys()),
                format_func=lambda k: mode_options[k],
                default=selected_mode,
                key=f"seg_mode_{account_id}",
                label_visibility="collapsed",
            )
            if picked:
                st.session_state[mode_state_key] = picked
            if supports_scalp_mode:
                st.markdown('<div class="sub-label" style="margin-top:14px;">🧠 AI 주문 구조</div>', unsafe_allow_html=True)
                st.info("Astra가 코인 진입과 재량 청산을 건별 최종 승인합니다. Gemini 장세·에이전트와 로컬 퀀트는 참고 근거로만 전달됩니다. 손절선 도달은 지연 방지를 위해 즉시 실행됩니다.")

                reg_info = rt_status.get("regime") or {}
                daemon_txt = (
                    f"🟢 실시간 WebSocket 데몬 가동 중 (감시 {rt_status.get('watched_count', 0)}종목 · 누적 틱 {int(rt_status.get('ticks_received', 0)):,}건 · 마지막 틱 {str(rt_status.get('last_tick_at') or '-')[:19].replace('T', ' ')})"
                    if rt_status.get("is_live")
                    else "⏸️ 실시간 WebSocket 데몬 대기 중 (로컬 테스트: `python run_upbit_realtime_bot.py` · AWS 배포 시 `minho-upbit-scalper.service` 자동 실행)"
                )
                reg_txt = (
                    f" · Gemini/로컬 장세 자문: **{reg_info.get('regime', '-')}** ({reg_info.get('score', '-')}점 · {reg_info.get('reason', '')})"
                    if reg_info
                    else ""
                )
                st.caption(daemon_txt + reg_txt)
                st.caption(
                    "🪙 코인 봇 포지션: 수수료 방어형 하이브리드 실시간 스캘핑 · 청산 1초 WebSocket 감시(손절 -1.0~-2.0% · 4단계 트레일링 +1.2%→+1.8%→+2.8%→+4.0% · 노이즈 조기투매 차단) · "
                    "진입 A급 74점+ & 목표수익 ≥ 왕복수수료·스프레드 6배(+1.8%+) · 최대 3종목 · 시간당 3회 · 종목 재진입 15분 / 전역 3분 간격 · 연속 3회 손절 시 2시간 냉각기"
                )
            elif supports_mid_long_mode:
                st.caption(
                    "🇺🇸 미국주식 봇 포지션: 2~8주 중장기 포지션 스윙 · Minervini SEPA 5/8+ & SPY 상대강도(RS) · 실적발표 ±3일 자동 회피 · "
                    "1차 목표 50% 분할익절(TP1) + 잔여 50% 50일선·Chandelier 러너 트레일링 · 50일선 2연속 이탈 시 청산"
                )
            else:
                st.caption("선택한 전략은 상단 '지금 업데이트' 버튼 실행 시 즉시 적용됩니다.")
        else:
            st.markdown('<div class="sub-label">매매 전략 포지션</div>', unsafe_allow_html=True)
            st.caption(
                "🇰🇷 한국주식 봇 포지션: 한국장 특성 맞춤 단기스윙 (2~5거래일) · 외인·기관 쌍끌이 수급 + 3일 스윙 점수 우선 · "
                "1차 목표 50% 분할익절(TP1) + 잔여 50% 본절+세금 러너 · +3.0% 본절방어 · 5일선 이탈 · 5거래일 시간청산"
            )

        st.markdown('<div class="sub-label" style="margin-top:14px;">가상계좌 초기화</div>', unsafe_allow_html=True)
        confirm_key = f"confirm_reset_{account_id}"
        reset_clear_flag = f"_clear_{confirm_key}"
        if st.session_state.pop(reset_clear_flag, False):
            st.session_state[confirm_key] = False
        confirmed = st.checkbox(
            f"기존 기록을 비우고 {capital_label}으로 초기화합니다",
            key=confirm_key,
        )
        admin_ok = _is_admin_unlocked(st)
        if not admin_ok:
            st.caption("🔒 관리자 PIN 잠금 상태입니다. 계좌 초기화를 실행하려면 좌측 사이드바에서 PIN을 해제하세요.")
        if st.button(
            f"계좌 초기화 ({capital_label})",
            key=f"reset_paper_{account_id}",
            disabled=(not confirmed) or (not admin_ok),
        ):
            try:
                reset_runner()
                st.session_state[reset_clear_flag] = True
                st.session_state[feedback_key] = (
                    "success",
                    f"{title} 가상계좌를 {capital_label}으로 초기화했습니다.",
                )
                st.rerun()
            except Exception as exc:
                LOGGER.exception("가상계좌 초기화 실패")
                st.error(f"가상계좌 초기화에 실패했습니다: {_sanitize_error_message(exc)}")

    with tab_overview:
        if tab_overview.open:
            _render_sub_overview()
    with tab_logs:
        if tab_logs.open:
            _render_sub_logs()
    with tab_settings:
        if tab_settings.open:
            _render_sub_settings()


def _build_tv_pro_chart(
    result: TVConfluenceResult,
    symbol_label: str,
    currency: str = "USD",
    trade_points: list[TradeSignalPoint] | None = None,
    overlays: set[str] | None = None,
) -> go.Figure:
    """Build a 3-panel dark interactive Pro Chart with numbered Buy/Sell 1,2,3 points, MACD, and RSI."""
    df = result.enriched.tail(90).copy()
    if trade_points is None:
        trade_points, _ = extract_numbered_trade_points(result.enriched)
    active_overlays = (
        {"매수·매도 1·2·3", "SuperTrend", "VWAP", "EMA 21/55", "FVG", "손절·목표선"}
        if overlays is None
        else overlays
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.56, 0.23, 0.21],
    )

    # Panel 1: Candlesticks + SuperTrend + VWAP + EMA + SMC FVG + Numbered Buy/Sell 1,2,3
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=symbol_label,
            increasing_line_color="#26A69A",
            increasing_fillcolor="#26A69A",
            decreasing_line_color="#EF5350",
            decreasing_fillcolor="#EF5350",
        ),
        row=1,
        col=1,
    )
    if "SuperTrend" in active_overlays:
        st_bull = df["supertrend"].where(df["supertrend_dir"] == 1)
        st_bear = df["supertrend"].where(df["supertrend_dir"] == -1)
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=st_bull,
                mode="lines",
                name="SuperTrend ↑",
                line={"color": "#089981", "width": 1.9},
                connectgaps=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=st_bear,
                mode="lines",
                name="SuperTrend ↓",
                line={"color": "#F23645", "width": 1.9},
                connectgaps=False,
            ),
            row=1,
            col=1,
        )
    if "VWAP" in active_overlays:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["vwap20"],
                mode="lines",
                name="20D VWAP",
                line={"color": "#D4AF63", "width": 1.6, "dash": "dot"},
            ),
            row=1,
            col=1,
        )
    if "EMA 21/55" in active_overlays:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["ema21"],
                mode="lines",
                name="EMA 21",
                line={"color": "#3B82F6", "width": 1.25},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["ema55"],
                mode="lines",
                name="EMA 55",
                line={"color": "#A855F7", "width": 1.25},
            ),
            row=1,
            col=1,
        )

    price_fmt = (lambda v: f"${v:,.2f}") if currency == "USD" else (lambda v: f"₩{v:,.0f}")
    buy_pts = [p for p in trade_points if p.side == "BUY"] if "매수·매도 1·2·3" in active_overlays else []
    sell_pts = [p for p in trade_points if p.side == "SELL"] if "매수·매도 1·2·3" in active_overlays else []

    if buy_pts:
        fig.add_trace(
            go.Scatter(
                x=[p.timestamp for p in buy_pts],
                y=[p.marker_price for p in buy_pts],
                mode="markers",
                name="매수 포인트 (1·2·3)",
                marker={
                    "symbol": "triangle-up",
                    "size": 13,
                    "color": "#10B981",
                    "line": {"color": "#FFFFFF", "width": 1.2},
                },
                customdata=[
                    [p.label, p.grade, p.score, price_fmt(p.price), p.rsi14, p.macd_state, " · ".join(p.reasons)]
                    for p in buy_pts
                ],
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]} · %{customdata[2]}점)</b><br>"
                    "가격: %{customdata[3]}<br>"
                    "RSI14: %{customdata[4]} · MACD: %{customdata[5]}<br>"
                    "근거: %{customdata[6]}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        for p in buy_pts:
            fig.add_annotation(
                x=p.timestamp,
                y=p.marker_price,
                text=f"<b>{p.label}</b>",
                showarrow=False,
                yshift=-18,
                font={"color": "#062118", "size": 10},
                bgcolor="#10B981",
                bordercolor="#A7F3D0",
                borderwidth=1,
                borderpad=3,
                row=1,
                col=1,
            )

    if sell_pts:
        fig.add_trace(
            go.Scatter(
                x=[p.timestamp for p in sell_pts],
                y=[p.marker_price for p in sell_pts],
                mode="markers",
                name="매도 포인트 (1·2·3)",
                marker={
                    "symbol": "triangle-down",
                    "size": 13,
                    "color": "#F43F5E",
                    "line": {"color": "#FFFFFF", "width": 1.2},
                },
                customdata=[
                    [p.label, p.grade, p.score, price_fmt(p.price), p.rsi14, p.macd_state, " · ".join(p.reasons)]
                    for p in sell_pts
                ],
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]} · %{customdata[2]}점)</b><br>"
                    "가격: %{customdata[3]}<br>"
                    "RSI14: %{customdata[4]} · MACD: %{customdata[5]}<br>"
                    "근거: %{customdata[6]}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        for p in sell_pts:
            fig.add_annotation(
                x=p.timestamp,
                y=p.marker_price,
                text=f"<b>{p.label}</b>",
                showarrow=False,
                yshift=18,
                font={"color": "#FFFFFF", "size": 10},
                bgcolor="#F43F5E",
                bordercolor="#FECDD3",
                borderwidth=1,
                borderpad=3,
                row=1,
                col=1,
            )

    # Reference dynamic stop & target guides
    if "손절·목표선" in active_overlays:
        fig.add_hline(
            y=result.dynamic_target,
            line_dash="dot",
            line_color="rgba(16, 185, 129, 0.42)",
            annotation_text=f"목표 {price_fmt(result.dynamic_target)}",
            annotation_position="top left",
            annotation_font={"color": "#34D399", "size": 9},
            row=1,
            col=1,
        )
        fig.add_hline(
            y=result.dynamic_stop,
            line_dash="dot",
            line_color="rgba(244, 63, 94, 0.42)",
            annotation_text=f"손절 {price_fmt(result.dynamic_stop)}",
            annotation_position="bottom left",
            annotation_font={"color": "#FB7185", "size": 9},
            row=1,
            col=1,
        )

    first_x = df.index[0]
    last_x = df.index[-1]
    if "FVG" in active_overlays:
        for zone in result.fvg_zones:
            x0 = zone["start_date"]
            if x0 < first_x:
                x0 = first_x
            is_bull = zone["type"] == "BULLISH_FVG"
            fig.add_shape(
                type="rect",
                x0=x0,
                x1=last_x,
                y0=zone["bottom"],
                y1=zone["top"],
                fillcolor="rgba(8, 153, 129, 0.12)" if is_bull else "rgba(242, 54, 69, 0.12)",
                line={"color": "rgba(8, 153, 129, 0.42)" if is_bull else "rgba(242, 54, 69, 0.42)", "width": 1},
                row=1,
                col=1,
            )

    # Panel 2: MACD (12, 26, 9)
    macd_hist = df["macd_hist"].fillna(0.0)
    hist_diff = macd_hist.diff().fillna(0.0)
    hist_colors = [
        "#10B981" if (v >= 0 and d >= 0) else
        "#065F46" if (v >= 0 and d < 0) else
        "#F43F5E" if (v < 0 and d < 0) else
        "#881337"
        for v, d in zip(macd_hist, hist_diff)
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=macd_hist,
            name="MACD Hist",
            marker_color=hist_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    if "macd" in df.columns and "macd_signal" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["macd"],
                mode="lines",
                name="MACD",
                line={"color": "#E8CA86", "width": 1.6},
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["macd_signal"],
                mode="lines",
                name="Signal",
                line={"color": "#60A5FA", "width": 1.3},
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.3)", row=2, col=1)

    # Panel 3: RSI 14
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["rsi14"],
            mode="lines",
            name="RSI 14",
            line={"color": "#A78BFA", "width": 1.8},
        ),
        row=3,
        col=1,
    )
    fig.add_hrect(y0=70, y1=95, fillcolor="rgba(244,63,94,0.08)", line_width=0, row=3, col=1)
    fig.add_hrect(y0=5, y1=30, fillcolor="rgba(16,185,129,0.08)", line_width=0, row=3, col=1)
    for level, color in ((70, "rgba(244,63,94,0.5)"), (50, "rgba(148,163,184,0.3)"), (30, "rgba(16,185,129,0.5)")):
        fig.add_hline(y=level, line_dash="dot", line_color=color, row=3, col=1)

    price_unit = "$" if currency == "USD" else "₩"
    fig.update_layout(
        height=640,
        paper_bgcolor="#050507",
        plot_bgcolor="#050507",
        font={"color": "#E6E4DF", "family": "'Plus Jakarta Sans', 'IBM Plex Sans KR', Pretendard, sans-serif", "size": 11},
        legend={"orientation": "h", "y": 1.07, "x": 0, "font": {"size": 10}},
        margin={"l": 8, "r": 12, "t": 44, "b": 14},
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel={"bgcolor": "#0A0A0E", "bordercolor": "rgba(232,198,122,0.42)", "font": {"color": "#FFFFFF"}},
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.045)", linecolor="rgba(255,255,255,0.09)")
    fig.update_yaxes(title_text=f"Price ({price_unit})", gridcolor="rgba(255,255,255,0.045)", side="right", row=1, col=1)
    fig.update_yaxes(title_text="MACD", gridcolor="rgba(255,255,255,0.045)", side="right", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[10, 90], gridcolor="rgba(255,255,255,0.045)", side="right", row=3, col=1)
    return fig


def _render_superchart_terminal(
    st: Any,
    components: Any,
    *,
    kr_summary: dict[str, Any],
    us_summary: dict[str, Any],
    coin_summary: dict[str, Any],
) -> None:
    """Intuitive, sleek TradingView Supercharts Studio with 3-Bot Holdings Watchlist & TA Gauge."""
    def _safe_load_bot(loader: Any) -> dict[str, Any]:
        try:
            return loader()
        except Exception:
            return {}

    bot_watchlist = _build_bot_holdings_watchlist(
        _safe_load_bot(load_account),
        _safe_load_bot(load_us_account),
        _safe_load_bot(load_upbit_account),
    )

    default_item: dict[str, Any] | None = None
    default_market = "🇺🇸 미국주식"
    for m_key in ("🇺🇸 미국주식", "🪙 코인", "🇰🇷 한국주식"):
        if bot_watchlist[m_key]:
            default_item = dict(bot_watchlist[m_key][0])
            default_market = m_key
            break
    if default_item is None:
        default_item = dict(TRADINGVIEW_WATCHLIST["🇺🇸 미국주식"][0])

    if "active_tv_item" not in st.session_state:
        st.session_state["active_tv_item"] = dict(default_item)
        st.session_state.setdefault("active_tv_market", default_market)
    active = st.session_state["active_tv_item"]

    @st.cache_data(ttl=120, show_spinner=False)
    def _load_quant_ohlcv(data_symbol: str, timeframe: str) -> pd.DataFrame:
        return fetch_live_ohlcv(data_symbol, timeframe)

    @st.cache_data(ttl=300, show_spinner=False)
    def _cached_resolve_symbol(q: str) -> dict[str, str] | None:
        return _resolve_symbol_query(q)

    def _on_search_submit() -> None:
        q = str(st.session_state.get("tv_smart_search") or "").strip()
        if not q:
            st.session_state["_tv_search_error"] = ""
            return
        hit = _cached_resolve_symbol(q)
        if hit is not None:
            st.session_state["active_tv_item"] = dict(hit)
            st.session_state["_tv_search_error"] = ""
        else:
            st.session_state["_tv_search_error"] = (
                f"'{q}' 종목을 찾지 못했습니다. 정확한 한글 종목명(예: 삼성전자, 카카오, 셀트리온) 또는 영문 티커(NVDA, BTC)를 입력해 주세요."
            )

    def _select_watchlist_item(item: dict[str, str]) -> None:
        st.session_state["active_tv_item"] = dict(item)
        st.session_state["tv_smart_search"] = ""
        st.session_state["_tv_search_error"] = ""

    @st.cache_data(ttl=30, show_spinner=False)
    def _cached_wl_quotes(exchange_key: str, tickers_key: tuple[str, ...]) -> dict[str, LiveQuote]:
        return fetch_live_bot_prices(exchange_key, list(tickers_key))

    # Clean, balanced 2-row control strip (prevents clipping at 1024-1280px viewports)
    row1_sym, row1_search = st.columns([2.2, 1.3], gap="small", vertical_alignment="center")
    with row1_search:
        st.text_input(
            "종목 검색",
            placeholder="🔍 종목 검색 (삼성전자, 카카오, TSLA, BTC...)",
            label_visibility="collapsed",
            key="tv_smart_search",
            on_change=_on_search_submit,
        )
    active = st.session_state["active_tv_item"]
    act_exch = "KRX" if active["tv"].startswith("KRX:") else ("UPBIT" if active["data"].startswith("KRW-") else "US")
    act_q_key = active["code"] if act_exch == "KRX" else active["data"]
    act_live_q = _cached_wl_quotes(act_exch, (act_q_key,)).get(act_q_key)
    hero_price_html = ""
    if act_live_q is not None and act_live_q.price > 0:
        p_txt = f"${act_live_q.price:,.2f}" if active["currency"] == "USD" else f"₩{act_live_q.price:,.0f}"
        chg_html = ""
        if act_live_q.change_pct is not None:
            c_cls = "ret-up" if act_live_q.change_pct > 0 else ("ret-down" if act_live_q.change_pct < 0 else "ret-flat")
            chg_html = f'<span class="ret-pill {c_cls}">{act_live_q.change_pct:+.2f}%</span>'
        hero_price_html = f'<span class="studio-live-price">{html.escape(p_txt)}</span>{chg_html}'
    with row1_sym:
        st.markdown(
            f"""
            <div class="studio-symbol">
              <span class="studio-code">{html.escape(active['code'])}</span>
              <span class="studio-name">{html.escape(active['name'])}</span>
              {hero_price_html}
              <span class="studio-exchange">{html.escape(active['tv'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if st.session_state.get("_tv_search_error"):
        st.warning(st.session_state["_tv_search_error"])

    row2_mode, row2_tf = st.columns([1.55, 1.95], gap="small", vertical_alignment="center")
    with row2_mode:
        chart_mode = st.segmented_control(
            "차트 모드",
            options=["매수·매도 포인트 차트", "TradingView 원본"],
            default="매수·매도 포인트 차트",
            label_visibility="collapsed",
            key="tv_chart_mode_seg",
        ) or "매수·매도 포인트 차트"
    with row2_tf:
        tf_map = {"15분": "15", "1시간": "60", "4시간": "240", "일봉": "D", "주봉": "W"}
        tf_choice = st.segmented_control(
            "타임프레임",
            options=list(tf_map.keys()),
            default="일봉",
            label_visibility="collapsed",
            key="tv_timeframe_seg",
        ) or "일봉"

    chart_col, dock_col = st.columns([2.85, 1.0], gap="medium")
    is_krx_symbol = active["tv"].startswith("KRX:")

    with chart_col:
        if chart_mode == "TradingView 원본" and not is_krx_symbol:
            _embed_html(
                st,
                components,
                _build_tv_superchart_html(
                    active["tv"],
                    interval=tf_map[tf_choice],
                    height=665,
                ),
                height=672,
            )
            st.caption(
                f"실시간 TradingView 원본 인터랙티브 차트 ({tf_choice}) · 매수·매도 1·2·3 포인트 표시는 좌측 '매수·매도 포인트 차트' 모드에서 확인하세요."
            )
        else:
            if is_krx_symbol and chart_mode == "TradingView 원본":
                kr_info_col, kr_link_col = st.columns([3.0, 1.1], vertical_alignment="center")
                with kr_info_col:
                    st.caption(
                        f"🇰🇷 한국거래소(KRX) 종목은 TradingView 외부 위젯 제한으로 매수·매도 포인트 차트({tf_choice})로 표시됩니다."
                    )
                with kr_link_col:
                    st.link_button(
                        "TradingView에서 열기 ↗",
                        _tradingview_chart_url("KRX", active["code"]),
                        width="stretch",
                    )
            try:
                with st.spinner(f"{active['name']}({active['code']}) {tf_choice} RSI·MACD 매수·매도 포인트 분석 중..."):
                    raw_df = _load_quant_ohlcv(active["data"], tf_choice)
                    result = analyze_tv_strategies(raw_df)
                    trade_points, assessment = extract_numbered_trade_points(result.enriched)

                fmt = (
                    (lambda v: f"${v:,.2f}")
                    if active["currency"] == "USD"
                    else (lambda v: f"₩{v:,.0f}")
                )
                buy_sc = int(assessment["buy_score"])
                bar_pos = max(3, min(97, buy_sc))
                st.markdown(
                    f"""
                    <div class="suit-wrap">
                      <div class="suit-head">
                        <span class="suit-title">매수 적정성 게이지 ({html.escape(tf_choice)})</span>
                        <span class="suit-verdict">{html.escape(str(assessment['verdict']))} · <strong>{buy_sc}점</strong>/100</span>
                        <span class="suit-drivers">{html.escape(str(assessment['drivers']))}</span>
                      </div>
                      <div class="suit-track">
                        <div class="suit-pin" style="left:{bar_pos}%;"></div>
                      </div>
                      <div class="suit-scale">
                        <span>0 매도/경계</span><span>45 관망</span><span>65 분할매수</span><span>80+ 적극매수</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                overlay_choices = ["매수·매도 1·2·3", "SuperTrend", "VWAP", "EMA 21/55", "FVG", "손절·목표선"]
                picked_overlays = st.pills(
                    "차트 오버레이",
                    options=overlay_choices,
                    default=overlay_choices,
                    selection_mode="multi",
                    label_visibility="collapsed",
                    key="tv_chart_overlays",
                )
                active_overlay_set = set(picked_overlays) if picked_overlays is not None else set(overlay_choices)

                m_cols = st.columns(4, gap="small")
                m_cols[0].metric(
                    f"매수 적정성 ({tf_choice})",
                    f"{assessment['buy_score']} / 100",
                    assessment["verdict"],
                    delta_color="off",
                    delta_arrow="off",
                )
                m_cols[1].metric(
                    f"{active['code']} 현재가",
                    fmt(result.close),
                    f"RSI {assessment['rsi14']:.1f} · MACD {assessment['macd_state']}",
                    delta_color="off",
                    delta_arrow="off",
                )
                m_cols[2].metric(
                    "동적 손절가",
                    fmt(result.dynamic_stop),
                    f"{(result.dynamic_stop / result.close - 1) * 100:+.2f}%",
                )
                m_cols[3].metric(
                    "동적 목표가 (2R)",
                    fmt(result.dynamic_target),
                    f"{(result.dynamic_target / result.close - 1) * 100:+.2f}%",
                )
                st.plotly_chart(
                    _build_tv_pro_chart(
                        result,
                        active["tv"],
                        currency=active["currency"],
                        trade_points=trade_points,
                        overlays=active_overlay_set,
                    ),
                    width="stretch",
                    config={"displayModeBar": False, "responsive": True},
                )
                st.caption(
                    f"현재 종합 판단: {assessment['verdict']} · 핵심 근거: {assessment['drivers']} · 컨플루언스 {result.confluence_score}/100 ({result.grade})"
                )

                # Numbered Buy (1,2,3) & Sell (1,2,3) Point Breakdown Panel
                buy_pts = [p for p in trade_points if p.side == "BUY"]
                sell_pts = [p for p in trade_points if p.side == "SELL"]
                if buy_pts or sell_pts:
                    st.markdown(
                        '<div class="section-kicker" style="margin-top:8px;">RSI · MACD · SUPERTREND NUMBERED ENTRY &amp; EXIT POINTS</div>',
                        unsafe_allow_html=True,
                    )
                    pt_left, pt_right = st.columns(2, gap="small")

                    def _fmt_pt_ts(ts: Any) -> str:
                        if isinstance(ts, (pd.Timestamp, datetime)):
                            return ts.strftime("%m.%d %H:%M") if tf_choice in {"15분", "1시간", "4시간"} else ts.strftime("%Y.%m.%d")
                        return str(ts)[:10]

                    def _render_point_column(col: Any, title_text: str, pts: list[TradeSignalPoint], is_buy: bool) -> None:
                        badge_bg = "rgba(16,185,129,0.18)" if is_buy else "rgba(244,63,94,0.18)"
                        badge_fg = "#10B981" if is_buy else "#F43F5E"
                        with col:
                            if not pts:
                                st.caption(f"{title_text}: 최근 구간 뚜렷한 포인트 없음")
                                return
                            rows_html = []
                            for p in pts:
                                rows_html.append(
                                    f'<div class="tp-row">'
                                    f'  <div class="tp-row-head">'
                                    f'    <span class="tp-badge" style="background:{badge_bg};color:{badge_fg};">{html.escape(p.label)}</span>'
                                    f'    <span class="tp-grade">{html.escape(p.grade)} · {p.score}점</span>'
                                    f'    <span class="tp-price">{html.escape(fmt(p.price))}</span>'
                                    f'    <span class="tp-date">{html.escape(_fmt_pt_ts(p.timestamp))}</span>'
                                    f'  </div>'
                                    f'  <div class="tp-why">RSI {p.rsi14:.1f} · MACD {html.escape(p.macd_state)} · {html.escape(" · ".join(p.reasons))}</div>'
                                    f'</div>'
                                )
                            st.markdown(
                                f'<div class="tp-box"><div class="tp-box-title">{html.escape(title_text)}</div>'
                                + "".join(rows_html)
                                + "</div>",
                                unsafe_allow_html=True,
                            )

                    _render_point_column(pt_left, "🟢 매수 포인트 (1 · 2 · 3)", buy_pts, is_buy=True)
                    _render_point_column(pt_right, "🔴 매도 포인트 (1 · 2 · 3)", sell_pts, is_buy=False)

                # Instant Signal-to-Broker Execution Bar (1-click BUY/SELL following chart signal)
                exec_now = get_execution_status()
                rec_side = "BUY" if int(assessment["buy_score"]) >= int(assessment.get("sell_score", 0)) else "SELL"
                sig_badge = (
                    "🟢 브로커 실주문 연동"
                    if (exec_now["live_trading"] and (exec_now["upbit_configured"] if act_exch == "UPBIT" else exec_now["stock_broker_configured"]))
                    else "🧪 DRY RUN 안전검증 (키 입력 시 실주문)"
                )
                with st.container(border=True):
                    st.markdown(
                        f'<div class="bot-header-meta" style="margin-bottom:6px;">'
                        f'  <span class="sub-label" style="margin:0;">⚡ 차트 매수·매도 시그널 즉시 주문 실행</span>'
                        f'  <span class="soft-pill">현재 추천: <strong>{rec_side}</strong> ({html.escape(str(assessment["verdict"]))})</span>'
                        f'  <span class="soft-pill">{sig_badge}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    oc1, oc2, oc3 = st.columns([0.85, 1.05, 1.3], vertical_alignment="bottom", gap="small")
                    with oc1:
                        ord_side = st.selectbox(
                            "주문 방향",
                            ["BUY", "SELL"],
                            index=0 if rec_side == "BUY" else 1,
                            key=f"chart_ord_side_{active['code']}",
                        )
                    with oc2:
                        if act_exch == "UPBIT":
                            ord_size = st.number_input(
                                "매수금액(원) / 매도수량",
                                min_value=0.0001 if ord_side == "SELL" else 5000.0,
                                value=50000.0 if ord_side == "BUY" else 0.001,
                                step=10000.0 if ord_side == "BUY" else 0.001,
                                key=f"chart_ord_amt_{active['code']}_{ord_side}",
                            )
                        else:
                            ord_size = st.number_input(
                                "주문 수량 (주)",
                                min_value=1,
                                max_value=1000,
                                value=1,
                                step=1,
                                key=f"chart_ord_qty_{active['code']}_{ord_side}",
                            )
                    with oc3:
                        if st.button(
                            f"⚡ {active['code']} {ord_side} 시그널 주문 실행",
                            type="primary",
                            width="stretch",
                            key=f"exec_chart_sig_{active['code']}",
                            disabled=not _is_admin_unlocked(st),
                        ):
                            order_sym = active["data"] if act_exch == "UPBIT" else active["code"]
                            chart_ai = evaluate_trade_candidate_sync(
                                market=act_exch,
                                action=ord_side,
                                symbol=order_sym,
                                name=active["name"],
                                price=float(result.close),
                                stop_price=float(result.dynamic_stop) if ord_side == "BUY" else None,
                                target_price=float(result.dynamic_target) if ord_side == "BUY" else None,
                                tv_score=int(assessment["buy_score"] if ord_side == "BUY" else assessment["sell_score"]),
                                extra_context=f"차트 수동주문 심사 · {assessment['verdict']} · 매수 {assessment['buy_score']}점 / 매도 {assessment['sell_score']}점",
                                force=True,
                                deep_analysis=True,
                                caller_source="CHART_MANUAL_ORDER",
                            )
                            if chart_ai.approved and not chart_ai.skipped:
                                rec = execute_signal_order(
                                    market=act_exch,
                                    symbol=order_sym,
                                    name=active["name"],
                                    side=ord_side,
                                    price=float(result.close),
                                    quantity=float(ord_size) if not (act_exch == "UPBIT" and ord_side == "BUY") else 0.0,
                                    krw_amount=float(ord_size) if (act_exch == "UPBIT" and ord_side == "BUY") else None,
                                    source="CHART_SIGNAL",
                                    signal_reason=f"Astra 승인 {chart_ai.score}점 · {chart_ai.reason}",
                                )
                                rec["message"] = f"Astra 승인 {chart_ai.score}점 · {rec.get('message', '')}"
                            else:
                                rec = {
                                    "symbol": order_sym,
                                    "accepted": False,
                                    "dry_run": not env_bool("LIVE_TRADING"),
                                    "message": f"Astra 최종판정 보류 · {chart_ai.reason}",
                                }
                            st.session_state["chart_last_order_rec"] = rec
                    last_ord = st.session_state.get("chart_last_order_rec")
                    if last_ord and last_ord.get("symbol") in {active["code"], active["code"].zfill(6), active["data"]}:
                        if last_ord.get("accepted"):
                            st.success(f"✅ {last_ord['message']} (주문ID: {last_ord.get('order_id') or '-'})")
                        else:
                            st.warning(f"⛔ {last_ord['message']}")
                cards_html = []
                for sig in result.signals:
                    badge_cls = (
                        "tv-badge-bull"
                        if sig.status == "BULLISH"
                        else "tv-badge-bear"
                        if sig.status == "BEARISH"
                        else "tv-badge-neutral"
                    )
                    cards_html.append(
                        f'<div class="tv-signal-card">'
                        f'  <div class="tv-signal-head">'
                        f'    <span class="tv-signal-cat">{html.escape(sig.category)}</span>'
                        f'    <span class="tv-badge {badge_cls}">{sig.score}/{sig.max_score}</span>'
                        f"  </div>"
                        f'  <div class="tv-signal-name">{html.escape(sig.name)}</div>'
                        f'  <div class="tv-signal-headline">{html.escape(sig.headline)}</div>'
                        f'  <div class="tv-signal-detail">{html.escape(sig.detail)}</div>'
                        f"</div>"
                    )
                st.markdown(
                    '<div class="tv-signal-grid">' + "".join(cards_html) + "</div>",
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                LOGGER.warning("퀀트 시그널 로드 실패(%s): %s", active["data"], exc)
                st.warning(f"{active['tv']} 시그널 데이터를 불러오지 못했습니다: {exc}")

        if active["tv"].startswith("KRX:"):
            @st.cache_data(ttl=60, show_spinner=False)
            def _cached_stock_flow(stock_code: str) -> Any:
                return fetch_stock_realtime_flow(stock_code)

            try:
                stock_flow = _cached_stock_flow(active["code"])
                if stock_flow.rows:
                    status_label = "장중 실시간" if stock_flow.market_status == "OPEN" else "장 마감"
                    price_text = (
                        f"₩{stock_flow.price:,.0f} ({stock_flow.change_pct:+.2f}%)"
                        if stock_flow.price is not None and stock_flow.change_pct is not None
                        else ""
                    )
                    st.markdown(
                        f'<div class="section-kicker" style="margin-top:12px;">'
                        f'KRX INVESTOR FLOW · {html.escape(stock_flow.name)} ({html.escape(stock_flow.code)}) '
                        f'· {status_label} {html.escape(price_text)}</div>',
                        unsafe_allow_html=True,
                    )
                    sf_frame = pd.DataFrame(
                        [
                            {
                                "기준일": f"{r.bizdate[:4]}.{r.bizdate[4:6]}.{r.bizdate[6:]}" if len(r.bizdate) == 8 else r.bizdate,
                                "종가(원)": r.close,
                                "외국인(주)": r.foreign_qty,
                                "기관(주)": r.institution_qty,
                                "개인(주)": r.individual_qty,
                                "외인보유율": r.foreign_hold_ratio,
                            }
                            for r in stock_flow.rows
                        ]
                    )
                    st.dataframe(
                        sf_frame.style.map(
                            _signed_number_style,
                            subset=["외국인(주)", "기관(주)", "개인(주)"],
                        ),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "종가(원)": st.column_config.NumberColumn(format="%,.0f"),
                            "외국인(주)": st.column_config.NumberColumn(format="%+,d"),
                            "기관(주)": st.column_config.NumberColumn(format="%+,d"),
                            "개인(주)": st.column_config.NumberColumn(format="%+,d"),
                        },
                    )
            except Exception as exc:
                LOGGER.warning("개별 종목 수급 조회 실패(%s): %s", active["code"], exc)

    with dock_col:
        total_bot_held = sum(len(v) for v in bot_watchlist.values())
        st.markdown(
            f'<div class="dock-heading"><span>관심 종목 (3대 봇 보유 {total_bot_held})</span><span class="dock-hint">클릭 시 차트 연동</span></div>',
            unsafe_allow_html=True,
        )
        market_labels = {
            "🇺🇸 미국주식": f"미국 ({len(bot_watchlist['🇺🇸 미국주식'])})",
            "🪙 코인": f"코인 ({len(bot_watchlist['🪙 코인'])})",
            "🇰🇷 한국주식": f"한국 ({len(bot_watchlist['🇰🇷 한국주식'])})",
        }
        wl_market = st.segmented_control(
            "워치리스트 시장",
            options=list(TRADINGVIEW_WATCHLIST.keys()),
            format_func=lambda k: market_labels[k],
            default=st.session_state.get("active_tv_market", "🇺🇸 미국주식"),
            label_visibility="collapsed",
            key="wl_market_seg",
        ) or "🇺🇸 미국주식"
        st.session_state["active_tv_market"] = wl_market

        held_items = bot_watchlist.get(wl_market) or []
        using_fallback = len(held_items) == 0
        wl_items = list(TRADINGVIEW_WATCHLIST[wl_market]) if using_fallback else held_items
        if using_fallback:
            st.caption("현재 보유 종목 없음 · 대표 종목 표시")

        wl_exch = "KRX" if wl_market.startswith("🇰🇷") else ("UPBIT" if wl_market.startswith("🪙") else "US")
        wl_keys = tuple(item["code"] if wl_exch == "KRX" else item["data"] for item in wl_items)
        wl_quotes = _cached_wl_quotes(wl_exch, wl_keys)

        selected_holding_meta: dict[str, Any] | None = None
        for idx_wl, item in enumerate(wl_items):
            is_selected = active["tv"] == item["tv"]
            if is_selected and item.get("is_holding"):
                selected_holding_meta = item
            q_key = item["code"] if wl_exch == "KRX" else item["data"]
            q = wl_quotes.get(q_key)
            quote_suffix = ""
            if q is not None and q.price > 0:
                if item["currency"] == "USD":
                    p_short = f"${q.price:,.2f}"
                elif q.price >= 1_000_000:
                    p_short = f"₩{q.price / 1_000_000:,.2f}M"
                elif q.price < 1000:
                    p_short = f"₩{q.price:,.2f}"
                else:
                    p_short = f"₩{q.price:,.0f}"
                buy_p = float(item.get("buy_price") or 0.0)
                if item.get("is_holding") and buy_p > 0:
                    pnl_pct = (q.price / buy_p - 1.0) * 100.0
                    chg_part = f" ({pnl_pct:+.1f}%)"
                else:
                    chg_part = f" ({q.change_pct:+.1f}%)" if q.change_pct is not None else ""
                quote_suffix = f" · {p_short}{chg_part}"
            st.button(
                f"{item['code']} · {item['name']}{quote_suffix}",
                key=f"wl_btn_{wl_exch}_{idx_wl}_{item['tv']}",
                type="primary" if is_selected else "secondary",
                width="stretch",
                on_click=_select_watchlist_item,
                args=(item,),
            )

        if selected_holding_meta is not None and float(selected_holding_meta.get("buy_price") or 0.0) > 0:
            fmt_h = (
                (lambda v: f"${v:,.2f}")
                if selected_holding_meta["currency"] == "USD"
                else (lambda v: f"₩{v:,.2f}" if v < 1000 else f"₩{v:,.0f}")
            )
            st.caption(
                f"🤖 봇 포지션 · 매수 {fmt_h(selected_holding_meta['buy_price'])} · "
                f"손절 {fmt_h(selected_holding_meta['stop_price'])} · 목표 {fmt_h(selected_holding_meta['target_price'])}"
            )

        st.caption("TradingView 외부 기술 지표 위젯은 실제 민호봇 매매 신호와 혼동될 수 있어 제거했습니다.")


def _build_ml_importance_chart(importances: list[dict[str, Any]]) -> go.Figure:
    top = list(reversed(importances[:10]))
    labels = [f"[{item['group']}] {item['label_kr']}" for item in top]
    vals = [float(item["importance"]) for item in top]
    colors = [
        "#D4AF63" if float(item.get("corr", 0.0)) >= 0 else "#10B981"
        for item in top
    ]
    custom = [[item["direction"], float(item.get("corr", 0.0))] for item in top]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"color": "rgba(255,255,255,0.12)", "width": 1}},
            customdata=custom,
            hovertemplate="<b>%{y}</b><br>OOS AUC 기여도: %{x:.3f}%p<br>성향: %{customdata[0]} (r=%{customdata[1]:+.3f})<extra></extra>",
        )
    )
    fig.update_layout(
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0", "family": "Pretendard, Inter, sans-serif", "size": 11},
        margin={"l": 10, "r": 16, "t": 12, "b": 18},
        xaxis={"title": "OOS Permutation AUC 기여도 (%p)", "gridcolor": "rgba(148,163,184,0.1)"},
        yaxis={"gridcolor": "rgba(148,163,184,0.06)"},
    )
    return fig


def _render_ai_center_tab(st: Any) -> None:
    gemini_model = resolve_gemini_model()
    guard_cfg = RiskGuardConfig.from_environment()
    stock_broker_code = resolve_stock_broker()
    is_kiwoom_broker = stock_broker_code == "KIWOOM"
    stock_broker_title = "키움증권 REST API" if is_kiwoom_broker else "한국투자증권 Open API"
    stock_broker_short = "키움 REST" if is_kiwoom_broker else "한투 KIS"
    upbit_adapter = UpbitBrokerAdapter(guard=OrderGuard(guard_cfg))
    kiwoom_adapter = KiwoomBrokerAdapter(guard=OrderGuard(guard_cfg))
    kis_adapter = KISBrokerAdapter(guard=OrderGuard(guard_cfg))
    active_stock_adapter: Any = kiwoom_adapter if is_kiwoom_broker else kis_adapter

    saved_reports = {m: load_saved_ml_report(m) for m in ("US", "KRX", "UPBIT")}
    trained_markets_cnt = sum(1 for r in saved_reports.values() if r is not None)
    has_openai_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
    lgbm_badge = "LIGHTGBM + MACRO 42F" if HAS_LIGHTGBM else "SKLEARN + MACRO 42F"

    st.markdown(
        f"""
        <div class="bot-banner" style="border-left: 3px solid #D4AF63;">
          <div class="bot-banner-top">
            <span class="section-kicker" style="margin:0;">GPT ASTRA FINAL AUTHORITY · GEMINI ADVISOR · AFML PURGED-CV · QLIB {lgbm_badge}</span>
            <span class="pill-chip">VERIFIED QUANT STANDARDS · RISK GUARD ACTIVE</span>
          </div>
          <h3>검증된 퀀트 AI 학습 스튜디오 &amp; 브로커 API(업비트·{html.escape(stock_broker_short)}) 통합 센터</h3>
          <p>Astra가 봇의 매수와 재량 매도를 최종 결정합니다. Gemini 3역할 분석, AFML·Qlib ML, 로컬 퀀트는 근거와 신호를 제공합니다. 손절·주문 한도는 실행 안전 가드로 유지합니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    diag = st.columns(4, gap="small")
    if has_openai_key:
        ai_stat, ai_sub = "GPT 키 설정됨 · 응답 미검증", f"{os.getenv('GPT_SHADOW_MODEL', 'gpt-6.3-astra')} · Gemini 자문 · ML {trained_markets_cnt}/3"
    else:
        ai_stat, ai_sub = "GPT 키 미설정 · 주문 보류", f"자문 분석만 표시 · 학습 ML {trained_markets_cnt}/3"

    diag[0].metric("AI 매매 심사 엔진", ai_stat, ai_sub, delta_color="off", delta_arrow="off")
    diag[1].metric(
        "업비트 Open API",
        "자격 설정됨" if upbit_adapter.is_configured else "키 미설정",
        "실주문 스위치 ON" if (upbit_adapter.is_configured and guard_cfg.live_trading) else "실주문 OFF · API 응답 미검증",
        delta_color="off",
        delta_arrow="off",
    )
    diag[2].metric(
        stock_broker_title,
        "자격 설정됨" if active_stock_adapter.is_configured else "키 미설정",
        ("모의계좌 자격" if active_stock_adapter.is_paper else "실계좌 자격") + (" · 실주문 OFF" if not guard_cfg.live_trading else " · 주문 스위치 ON"),
        delta_color="off",
        delta_arrow="off",
    )
    diag[3].metric(
        "리스크 가드",
        "킬스위치 ON" if guard_cfg.kill_switch else ("실주문 ON" if guard_cfg.live_trading else "안전 잠금"),
        f"주식 {guard_cfg.daily_max_orders}회 · 스캘핑 무제한",
        delta_color="off",
        delta_arrow="off",
    )

    gpt_quota = get_gpt_quota_status()
    gpt_quota_pct = min(1.0, gpt_quota["daily_used"] / max(1, gpt_quota["daily_limit"]))
    gpt_remaining_label = f"잔여 {gpt_quota['daily_remaining']}회 · 초기화 {gpt_quota['next_reset_kst']}"
    gpt_call_text = (
        f"{gpt_quota['daily_used']} / {gpt_quota['daily_limit']}회"
        if has_openai_key else "키 미설정"
    )
    st.markdown(
        f"""
        <style>
          .astra-console {{
            position: relative; overflow: hidden; margin: 22px 0 24px; padding: 22px 24px 20px;
            border: 1px solid rgba(212,175,99,.48); border-radius: 22px;
            background: radial-gradient(ellipse at 12% 0%, rgba(212,175,99,.13), transparent 42%),
                        linear-gradient(145deg, #151923 0%, #090c12 55%, #12151d 100%);
            box-shadow: 0 24px 48px rgba(0,0,0,.40), inset 0 1px rgba(255,255,255,.07),
                        inset 0 -1px rgba(212,175,99,.13);
            transform: perspective(1400px) rotateX(.55deg); transform-style: preserve-3d;
          }}
          .astra-console::after {{ content:""; position:absolute; inset:auto 8% -28px; height:44px;
            background:rgba(0,0,0,.46); filter:blur(24px); z-index:0; }}
          .astra-console-head {{ position:relative; z-index:1; display:flex; justify-content:space-between;
            align-items:center; gap:12px; margin-bottom:17px; }}
          .astra-console-head strong {{ color:#f4d890; letter-spacing:.16em; font-size:11px; }}
          .astra-console-head span {{ color:#97a2b4; font-size:12px; }}
          .astra-flow {{ position:relative; z-index:1; display:grid; grid-template-columns:1fr 1.12fr .9fr;
            align-items:stretch; gap:13px; }}
          .astra-node {{ min-height:124px; padding:16px; border:1px solid rgba(160,174,197,.18);
            border-radius:16px; background:linear-gradient(155deg,rgba(35,42,56,.96),rgba(14,18,26,.98));
            box-shadow:0 12px 22px rgba(0,0,0,.28),inset 0 1px rgba(255,255,255,.06);
            transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease;
            transform:translateZ(8px); }}
          .astra-node:hover {{ transform:translateY(-4px) translateZ(14px); border-color:rgba(212,175,99,.58);
            box-shadow:0 18px 28px rgba(0,0,0,.36),inset 0 1px rgba(255,255,255,.09); }}
          .astra-node small {{ display:block; color:#8e9ab0; font-size:10px; letter-spacing:.13em; margin-bottom:9px; }}
          .astra-node b {{ display:block; color:#f5f6f9; font-size:17px; margin-bottom:7px; }}
          .astra-node p {{ color:#aab3c1; margin:0; font-size:12px; line-height:1.55; }}
          .astra-node.advisors {{ border-top:2px solid #66738b; }}
          .astra-node.core {{ border-color:rgba(212,175,99,.66);
            background:radial-gradient(ellipse at 50% 0%,rgba(212,175,99,.18),transparent 55%),
                       linear-gradient(155deg,#25251f,#12151b 68%);
            box-shadow:0 18px 30px rgba(0,0,0,.34),0 0 28px rgba(212,175,99,.08),inset 0 1px rgba(255,255,255,.1);
            text-align:center; }}
          .astra-node.core b {{ color:#f3d58d; font-size:23px; letter-spacing:.04em; }}
          .astra-node.route {{ border-top:2px solid #38c9a5; }}
          .astra-pills {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }}
          .astra-pills i {{ padding:4px 8px; border:1px solid rgba(173,185,204,.18); border-radius:999px;
            color:#c2cad5; font-size:10px; font-style:normal; }}
          .astra-quota {{ position:relative; z-index:1; display:flex; align-items:center; gap:17px;
            margin-top:15px; padding:12px 15px; border:1px solid rgba(160,174,197,.13); border-radius:13px;
            background:rgba(7,10,15,.54); }}
          .astra-quota-main {{ min-width:154px; }} .astra-quota-main small {{ display:block; color:#8995a8;
            font-size:9px; letter-spacing:.13em; }} .astra-quota-main b {{ display:block; color:#f3d58d; font-size:18px; margin-top:3px; }}
          .astra-quota-track {{ flex:1; height:7px; overflow:hidden; border-radius:99px; background:#252b36;
            box-shadow:inset 0 1px 3px rgba(0,0,0,.7); }}
          .astra-quota-track span {{ display:block; height:100%; border-radius:inherit;
            background:linear-gradient(90deg,#ac8844,#efd17c); box-shadow:0 0 14px rgba(239,209,124,.35); }}
          .astra-quota-note {{ color:#929daf; font-size:11px; white-space:nowrap; }}
          @media(max-width:760px) {{ .astra-console {{ padding:17px 14px; transform:none; }}
            .astra-flow {{ grid-template-columns:1fr; }} .astra-node {{ min-height:unset; }}
            .astra-quota {{ align-items:flex-start; flex-direction:column; gap:9px; }}
            .astra-quota-track {{ width:100%; flex:none; }} .astra-quota-note {{ white-space:normal; }} }}
        </style>
        <section class="astra-console" aria-label="GPT Astra decision flow">
          <div class="astra-console-head"><strong>ASTRA CONTROL DECK · FINAL ORDER AUTHORITY</strong>
            <span>한 개의 최종 판정 경로 · 주문 안전 가드 적용</span></div>
          <div class="astra-flow">
            <div class="astra-node advisors"><small>LOCAL COMPUTE + GEMINI ADVICE</small><b>수치 계산과 보조 의견</b>
              <p>로컬이 지표·변동성·손익비·학습 ML을 계산하고, Gemini가 별도 관점을 보탭니다.</p>
              <div class="astra-pills"><i>RSI · 추세 · 거래량</i><i>손익비 · ATR</i><i>학습 ML</i><i>Gemini 자문</i></div></div>
            <div class="astra-node core"><small>GPT ASTRA · AUDIT + FINAL AUTHORITY</small><b>근거 점검 · 승인 / 보류</b>
              <p>입력 누락과 분석 간 모순을 살핀 뒤 매수와 재량 청산을 최종 판정합니다.</p></div>
            <div class="astra-node route"><small>EXECUTION GATE · 주문 전달</small><b>{'DRY RUN' if not guard_cfg.live_trading else 'LIVE SWITCH ON'}</b>
              <p>{'실주문 OFF · 승인 신호도 모의 경로만 통과' if not guard_cfg.live_trading else '실주문 스위치 ON · 계좌 및 리스크 가드 확인 후 전달'}</p></div>
          </div>
          <div class="astra-quota"><div class="astra-quota-main"><small>GPT API CALLS TODAY</small><b>{html.escape(gpt_call_text)}</b></div>
            <div class="astra-quota-track"><span style="width:{gpt_quota_pct * 100:.1f}%"></span></div>
            <div class="astra-quota-note">{html.escape(gpt_remaining_label)} · 분당 {gpt_quota['rpm_used']}/{gpt_quota['rpm_limit']}회</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # Gemini Daily/RPM Quota Monitor
    q_stat = get_gemini_quota_status()
    q_pct = min(1.0, q_stat["daily_used"] / max(1, q_stat["daily_limit"]))
    q_cool_txt = f" · ⏳ {q_stat['rate_limit_reason']}" if q_stat["cooldown_sec"] > 0 else ""
    with st.container(border=True):
        qc1, qc2 = st.columns([2.2, 1.0], vertical_alignment="center")
        with qc1:
            st.markdown(
                f"오늘 사용 **{q_stat['daily_used']} / {q_stat['daily_limit']}회** "
                f"(잔여 **{q_stat['daily_remaining']}회** · 3개 봇 전용 예약 **{q_stat['bot_reserve']}회** · "
                f"웹 테스트 잔여 **{q_stat['ui_remaining']}회**){q_cool_txt}"
            )
            st.caption(
                f"기본 모델 `{q_stat['primary_model']}` · 분당 제한 `{q_stat['rpm_used']}/{q_stat['rpm_limit']} RPM` "
                f"(호출 간격 {q_stat['min_interval_sec']}초) · {int(q_stat['cache_ttl_minutes'])}분 캐시 절약 **{q_stat['cache_hits_today']}회** · "
                f"일일 초기화 `{q_stat['next_reset_kst']}` · 한도 도달 시 자체 LightGBM 퀀트 ML로 자동 전환"
            )
        with qc2:
            st.progress(q_pct, text=f"일일 쿼터 {q_pct * 100:.0f}% 사용")

    # ── Verified GitHub / Institutional Quant ML Training Studio ──
    st.markdown('<div class="section-kicker">VERIFIED QUANT STANDARDS &amp; PURGED WALK-FORWARD ML STUDIO</div>', unsafe_allow_html=True)
    ref_cards_html = []
    for src in VERIFIED_QUANT_SOURCES:
        ref_cards_html.append(
            f'<div class="quant-ref-card">'
            f'  <div class="quant-ref-head">'
            f'    <strong>{html.escape(src["name"])}</strong>'
            f'    <a href="{html.escape(src["url"], quote=True)}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>'
            f'  </div>'
            f'  <div class="quant-ref-repo">{html.escape(src["repo"])}</div>'
            f'  <div class="quant-ref-desc">{html.escape(src["applied"])}</div>'
            f'</div>'
        )
    st.markdown('<div class="quant-ref-grid">' + "".join(ref_cards_html) + "</div>", unsafe_allow_html=True)

    ml_head_l, ml_head_r = st.columns([1.4, 1.4], vertical_alignment="center")
    with ml_head_l:
        ml_market = st.segmented_control(
            "학습 대상 시장",
            options=["US", "KRX", "UPBIT"],
            format_func=lambda k: (
                "🇺🇸 미국 ML (16)"
                if k == "US"
                else ("🇰🇷 한국 ML (16)" if k == "KRX" else "🪙 업비트 ML (12)")
            ),
            default="US",
            label_visibility="collapsed",
            key="ml_studio_market_seg",
        ) or "US"
    active_report = saved_reports.get(ml_market)
    with ml_head_r:
        if active_report is not None:
            eng_ver = active_report.get("engine_version") or "quant-ml"
            f_cnt = active_report.get("feature_count") or 36
            st.caption(
                f"✅ `{eng_ver}` ({f_cnt}팩터) · 최종 학습 **{active_report.get('trained_at')}** · "
                f"기간 `{active_report.get('date_range')}` · 종목 {active_report.get('symbols_count')}개"
            )
        else:
            st.caption("아직 이 시장의 학습 모델이 없습니다. 아래 버튼으로 Purged Walk-Forward 학습을 실행하세요.")

    with st.expander("⚙️ Triple-Barrier & Purged Walk-Forward 학습 설정", expanded=(active_report is None)):
        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            tb_hold = st.slider("수직 장벽 (최대 보유일)", 3, 12, 7, key="ml_tb_hold")
        with tc2:
            tb_pt = st.slider("익절 장벽 (ATR 배수)", 1.2, 3.5, 2.0, 0.1, key="ml_tb_pt")
        with tc3:
            tb_sl = st.slider("손절 장벽 (ATR 배수)", 0.8, 2.5, 1.6, 0.1, key="ml_tb_sl")
        with tc4:
            tb_folds = st.slider("Purged Walk-Forward Fold", 3, 6, 4, key="ml_tb_folds")

    btn_train_one, btn_train_all = st.columns([1.3, 1.0])
    with btn_train_one:
        if st.button(f"🚀 {ml_market} 시장 검증 기준 AI 학습 / 재학습", type="primary", width="stretch", key="train_ml_one_btn"):
            try:
                cfg = QuantMLConfig(
                    pt_atr_mult=float(tb_pt),
                    sl_atr_mult=float(tb_sl),
                    max_holding_bars=int(tb_hold),
                    n_folds=int(tb_folds),
                )
                with st.spinner(f"{ml_market} 대표주 5년 다중 사이클 OHLCV 수집 → Qlib Alpha30+CSRank → Triple-Barrier → Purged Walk-Forward CV 학습 중..."):
                    rep = train_market_model_live(ml_market, config=cfg)
                st.success(
                    f"✅ {ml_market} ML 학습 완료! 샘플 {rep['total_samples']:,}건 "
                    f"(누수차단 {rep['total_purged_samples']:,}건) · OOS AUC {rep['metrics']['oos_roc_auc']:.4f}"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"{ml_market} AI 학습 중 오류가 발생했습니다: {exc}")
    with btn_train_all:
        if st.button("⚡ 3개 시장(미국·한국·코인) 일괄 재학습", width="stretch", key="train_ml_all_btn"):
            cfg = QuantMLConfig(
                pt_atr_mult=float(tb_pt),
                sl_atr_mult=float(tb_sl),
                max_holding_bars=int(tb_hold),
                n_folds=int(tb_folds),
            )
            ok_mkts: list[str] = []
            with st.spinner("미국 · 한국 · 업비트 3개 시장 Purged-CV ML 모델 일괄 학습 중 (약 15~25초)..."):
                for m_code in ("US", "KRX", "UPBIT"):
                    try:
                        train_market_model_live(m_code, config=cfg)
                        ok_mkts.append(m_code)
                    except Exception as exc:
                        st.warning(f"{m_code} 학습 실패: {exc}")
            if ok_mkts:
                st.success(f"✅ {', '.join(ok_mkts)} 시장 AI 모델 일괄 학습을 완료했습니다.")
                st.rerun()

    if active_report is not None:
        rm = active_report.get("metrics") or {}
        rk1, rk2, rk3, rk4 = st.columns(4, gap="small")
        rk1.metric(
            "OOS ROC-AUC",
            f"{rm.get('oos_roc_auc', 0.0):.4f}",
            f"Brier {rm.get('oos_brier_score', 0.0):.4f}",
            delta_color="off",
            delta_arrow="off",
        )
        lift_val = float(rm.get("oos_win_rate_lift", 0.0))
        rk2.metric(
            "OOS AI 필터 승률",
            f"{rm.get('oos_ai_win_rate', 0.0):.1f}%",
            f"기본 {rm.get('oos_base_win_rate', 0.0):.1f}% ({lift_val:+.1f}%p)",
            delta_color="normal" if lift_val != 0 else "off",
            delta_arrow="auto" if lift_val != 0 else "off",
        )
        rk3.metric(
            "OOS Profit Factor",
            f"{rm.get('oos_ai_pf', 0.0):.2f}",
            f"기본 PF {rm.get('oos_base_pf', 0.0):.2f} · 기대 {rm.get('oos_ai_expectancy_pct', 0.0):+.2f}%",
            delta_color="off",
            delta_arrow="off",
        )
        rk4.metric(
            "학습 샘플 · 누수차단",
            f"{int(active_report.get('total_samples', 0)):,}건",
            f"Purged {int(active_report.get('total_purged_samples', 0)):,}건 차단 · OOS {int(active_report.get('oos_samples', 0)):,}건",
            delta_color="off",
            delta_arrow="off",
        )

        viz_l, viz_r = st.columns([1.05, 1.15], gap="medium")
        with viz_l:
            st.markdown('<div class="sub-label">AI가 학습한 Qlib Alpha 상위 10 핵심 팩터 (금색=모멘텀 / 녹색=눌림)</div>', unsafe_allow_html=True)
            imps = active_report.get("feature_importances") or []
            if imps:
                st.plotly_chart(
                    _build_ml_importance_chart(imps),
                    width="stretch",
                    config={"displayModeBar": False, "responsive": True},
                )
        with viz_r:
            st.markdown('<div class="sub-label">Purged Walk-Forward Fold별 Out-of-Sample 성적표</div>', unsafe_allow_html=True)
            folds = active_report.get("folds") or []
            if folds:
                fold_df = pd.DataFrame(
                    [
                        {
                            "Fold": f"#{f['fold']}",
                            "검증 기간 (미학습 OOS)": f["val_period"],
                            "Purged 차단": f["purged_n"],
                            "OOS AUC": f["roc_auc"],
                            "기본 승률(%)": f["base_win_rate"],
                            "AI 승률(%)": f["ai_win_rate"],
                            "AI PF": f["ai_pf"],
                        }
                        for f in folds
                    ]
                )
                st.dataframe(fold_df, width="stretch", hide_index=True)
            b_dist = active_report.get("barrier_distribution") or {}
            oos_auc_disp = float(rm.get("oos_roc_auc", 0.0))
            gov_badge = (
                "🟢 OOS 검증 통과 (AI 심사 35% 반영)"
                if oos_auc_disp >= 0.52
                else ("🟡 OOS 경계 구간 (AI 심사 20% 보조반영)" if oos_auc_disp >= 0.50 else "🛡️ OOS 가드 작동 (AUC<0.50: 참고 표시만 하고 검증 퀀트 기준 우선)")
            )
            st.caption(
                f"{gov_badge} | Triple-Barrier: TP {b_dist.get('TP', 0):,} · SL {b_dist.get('SL', 0):,} · TIME {b_dist.get('TIME', 0):,} | "
                f"승인 기준확률 **{float(active_report.get('calibrated_threshold', 0.52)) * 100:.1f}%**"
            )

    st.markdown('<div class="section-kicker">LIVE STRUCTURED AI AUDIT &amp; BROKER ADAPTERS</div>', unsafe_allow_html=True)
    sim_col, broker_col = st.columns([1.05, 1.1], gap="medium")
    with sim_col:
        st.subheader("🧠 AI 구조화 매매 심사 테스트 (ML + 검증 기준)")
        st.caption(
            "학습된 AFML·Qlib ML 승률 + Minervini SEPA + Connors RSI(2) + Half-Kelly 비중 + 실시간 6축 퀀트를 즉시 통합 심사합니다."
        )
        market_presets = {
            "🇺🇸 미국주식 (US)": ("NVDA", 141.8, 126.0, 174.0, 1000.0),
            "🇰🇷 한국주식 (KRX)": ("삼성전자", 183900.0, 173000.0, 205000.0, 1000000.0),
            "🪙 코인 (UPBIT)": ("KRW-BTC", 66260000.0, 62500000.0, 74000000.0, 1000000.0),
        }

        def _on_ai_market_change() -> None:
            mk = st.session_state.get("ai_sim_market", "🇺🇸 미국주식 (US)")
            sym, p, sp, tp, bdg = market_presets.get(mk, ("NVDA", 141.8, 126.0, 174.0, 1000.0))
            st.session_state["ai_sim_symbol"] = sym
            st.session_state["ai_sim_price"] = p
            st.session_state["ai_sim_stop"] = sp
            st.session_state["ai_sim_target"] = tp
            st.session_state["ai_sim_budget"] = bdg

        if "ai_sim_symbol" not in st.session_state:
            st.session_state["ai_sim_symbol"] = "NVDA"
            st.session_state["ai_sim_price"] = 141.8
            st.session_state["ai_sim_stop"] = 126.0
            st.session_state["ai_sim_target"] = 174.0
            st.session_state["ai_sim_budget"] = 1000.0

        market_choice = st.selectbox(
            "대상 시장",
            list(market_presets.keys()),
            key="ai_sim_market",
            on_change=_on_ai_market_change,
        )
        c1, c2, c3 = st.columns([0.75, 1.15, 0.95])
        with c1:
            sim_action = st.selectbox("방향", ["BUY", "SELL"], key="ai_sim_action")
        with c2:
            sim_symbol = st.text_input(
                "종목명 / 코드 / 티커",
                key="ai_sim_symbol",
                placeholder="NVDA, 삼성전자, KRW-BTC...",
            )
        with c3:
            budget_lbl = "예산 (USD)" if market_choice.startswith("🇺🇸") else "예산 (원)"
            sim_budget = st.number_input(budget_lbl, min_value=0.0, step=100.0 if market_choice.startswith("🇺🇸") else 100000.0, key="ai_sim_budget")

        if st.button("📡 실시간 현재가 · 추천 손절/목표 자동 채우기", width="stretch", key="ai_autofill_btn"):
            raw_sym = str(st.session_state.get("ai_sim_symbol") or "").strip()
            resolved = _resolve_symbol_query(raw_sym)
            if resolved is None:
                st.warning(f"'{raw_sym}' 종목을 찾지 못했습니다. 정확한 종목명 또는 티커를 입력해 주세요.")
            else:
                try:
                    with st.spinner(f"{resolved['name']}({resolved['code']}) 실시간 시세 및 동적 손절/목표 계산 중..."):
                        df_auto = fetch_live_ohlcv(resolved["data"], "일봉")
                        tv_auto = analyze_tv_strategies(df_auto)
                    st.session_state["ai_sim_price"] = round(float(tv_auto.close), 2)
                    st.session_state["ai_sim_stop"] = round(float(tv_auto.dynamic_stop), 2)
                    st.session_state["ai_sim_target"] = round(float(tv_auto.dynamic_target), 2)
                    st.rerun()
                except Exception as exc:
                    st.warning(f"실시간 시세 자동 채우기에 실패했습니다: {exc}")

        p1, p2, p3 = st.columns(3)
        with p1:
            sim_price = st.number_input("현재가", min_value=0.0, step=1.0, key="ai_sim_price")
        with p2:
            sim_stop = st.number_input("손절가", min_value=0.0, step=1.0, key="ai_sim_stop")
        with p3:
            sim_target = st.number_input("목표가", min_value=0.0, step=1.0, key="ai_sim_target")

        st.info("GPT Astra가 최종 매수·매도 판단을 내립니다. Gemini 3역할 분석과 로컬 퀀트·ML은 자문 근거로만 사용합니다.")

        if st.button("🧠 AI 구조화 심사 실행", type="primary", width="stretch", key="run_ai_sim"):
            raw_sym = sim_symbol.strip()
            resolved = _resolve_symbol_query(raw_sym)
            mkt_code = "US" if market_choice.startswith("🇺🇸") else ("KRX" if market_choice.startswith("🇰🇷") else "UPBIT")
            if resolved is not None:
                if resolved["tv"].startswith("KRX:"):
                    mkt_code = "KRX"
                elif resolved["data"].startswith("KRW-"):
                    mkt_code = "UPBIT"
                else:
                    mkt_code = "US"
            display_name = resolved["name"] if resolved else raw_sym
            code_val = resolved["code"] if resolved else raw_sym
            with st.spinner(f"{display_name} Gemini·퀀트 자문을 모아 GPT Astra가 최종 주문 판단 중..."):
                live_df = None
                if resolved is not None:
                    try:
                        live_df = fetch_live_ohlcv(resolved["data"], "일봉")
                    except Exception:
                        live_df = None
                decision = evaluate_trade_candidate_sync(
                    market=mkt_code,
                    action=sim_action,
                    symbol=code_val,
                    name=display_name,
                    price=float(sim_price),
                    stop_price=float(sim_stop) if sim_stop > 0 else None,
                    target_price=float(sim_target) if sim_target > 0 else None,
                    force=True,
                    ohlcv=live_df,
                    allow_local_fallback=True,
                    budget=float(sim_budget) if sim_budget > 0 else None,
                    deep_analysis=True,
                    caller_source="UI",
                )
            st.session_state["ai_last_decision"] = decision

        last_dec = st.session_state.get("ai_last_decision")
        if last_dec is not None:
            if last_dec.approved:
                st.success(f"✅ 승인됨 · AI 종합 {last_dec.score}점 — {last_dec.reason}")
            else:
                st.error(f"⛔ 거절/보류 · AI 종합 {last_dec.score}점 — {last_dec.reason}")
            det = last_dec.details or {}
            if det:
                am1, am2, am3, am4 = st.columns(4, gap="small")
                am1.metric("Astra 최종 점수", f"{det.get('score', last_dec.score)} / 100", det.get("decision", ""), delta_color="off", delta_arrow="off")
                st.caption(str(det.get("final_authority") or "최종 권한: GPT Astra"))
                ml_wp = det.get("ml_win_prob_pct")
                ml_di = det.get("freqai_di")
                am2.metric(
                    "학습 ML 승률",
                    f"{ml_wp:.1f}%" if ml_wp is not None else "미학습",
                    f"기준 {det.get('ml_threshold_pct', '-')}% · DI {ml_di}" if ml_wp is not None else "상단에서 학습 실행",
                    delta_color="off",
                    delta_arrow="off",
                )
                rr_v = det.get("rr_ratio")
                am3.metric("손익비 (R:R)", f"{rr_v:.2f} : 1" if rr_v else "—", det.get("risk_grade", ""), delta_color="off", delta_arrow="off")
                ks = det.get("kelly_sizing") or {}
                rec_w = ks.get("recommended_weight_pct")
                rec_qty = ks.get("recommended_qty")
                rec_amt = ks.get("recommended_amount")
                is_usd_sim = det.get("market") == "US"
                if rec_qty is not None and rec_amt is not None:
                    qty_txt = f"{rec_qty}주 · ${rec_amt:,.0f}" if is_usd_sim else (f"{rec_qty:.4f}개 · ₩{rec_amt:,.0f}" if det.get("market") == "UPBIT" else f"{rec_qty}주 · ₩{rec_amt:,.0f}")
                else:
                    qty_txt = f"Half-Kelly {ks.get('half_kelly_pct', '-')}% · Vol x{ks.get('vol_scalar', '-')}"
                am4.metric(
                    "Half-Kelly 추천 비중",
                    f"{rec_w:.1f}%" if rec_w is not None else "—",
                    qty_txt,
                    delta_color="off",
                    delta_arrow="off",
                )
                chk = det.get("checklist") or []
                if chk:
                    st.dataframe(
                        pd.DataFrame(chk).rename(columns={"item": "심사 항목", "status": "판정", "points": "배점/지표", "detail": "실시간 분석 근거"}),
                        width="stretch",
                        hide_index=True,
                    )
                agents_d = det.get("agent_consensus") or []
                if agents_d:
                    st.caption(f"🤖 TradingAgents 3역할 합의 ({det.get('gemini_model', gemini_model)})")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "에이전트 역할": a["role"],
                                    "의견": "✅ 찬성" if a["verdict"] == "APPROVE" else ("⛔ 반대" if a["verdict"] == "REJECT" else "⚠️ 주의"),
                                    "핵심 근거": a["note"],
                                }
                                for a in agents_d
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                sepa_d = det.get("minervini_sepa") or {}
                drivers_d = det.get("ml_top_drivers") or []
                if sepa_d or drivers_d:
                    with st.expander("📐 Minervini SEPA 8항목 & 학습 ML 핵심 팩터 근거", expanded=False):
                        if sepa_d.get("checks"):
                            st.caption(f"Minervini SEPA Trend Template: **{sepa_d.get('passed')}/{sepa_d.get('total')} ({sepa_d.get('grade')})**")
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {"규칙": c["rule"], "통과": "✅" if c["passed"] else "⛔", "세부 수치": c["detail"]}
                                        for c in sepa_d["checks"]
                                    ]
                                ),
                                width="stretch",
                                hide_index=True,
                            )
                        if drivers_d:
                            st.caption("학습 ML(Qlib Alpha30) 현재 종목 주요 영향 팩터")
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "그룹": d["group"],
                                            "팩터": d["label_kr"],
                                            "표준화 Z값": f"{d['z_score']:+.2f}σ",
                                            "영향": d["effect"],
                                        }
                                        for d in drivers_d
                                    ]
                                ),
                                width="stretch",
                                hide_index=True,
                            )
                with st.expander("📋 구조화 JSON 응답 보기", expanded=False):
                    st.json({k: v for k, v in det.items() if k not in {"checklist", "minervini_sepa", "ml_top_drivers"}})
            if not has_openai_key:
                st.caption("🧠 GPT Astra가 최종 판정하고, AFML·Qlib ML·퀀트와 Gemini 3역할 의견을 보조 근거로 사용합니다. GPT 사용 불가 시 신규 주문은 승인하지 않습니다.")

    with broker_col:
        exec_status = get_execution_status()
        st.subheader(f"🔌 업비트 · {stock_broker_short} 실주문 자동연동 & 킬스위치")
        ks_col1, ks_col2 = st.columns([1.4, 1.0], vertical_alignment="center")
        with ks_col1:
            scalp_cap_txt = (
                f"스캘핑 **무제한** (오늘 {exec_status['scalp_orders_used']}회)"
                if exec_status.get("scalp_unlimited_daily")
                else f"스캘핑 {exec_status['scalp_orders_used']}회"
            )
            st.caption(
                f"3개 봇(한국·미국·코인)의 모든 매수·매도(손절·익절·시그널 매도)가 브로커 어댑터에 직결되었습니다. "
                f"오늘 주식 주문: **{exec_status['daily_orders_used']} / {exec_status['daily_max_orders']}회** · 코인 {scalp_cap_txt}"
            )
        with ks_col2:
            if exec_status["ui_kill_switch"]:
                if st.button(
                    "🟢 킬스위치 해제 (주문 허용)",
                    width="stretch",
                    key="toggle_kill_off",
                    disabled=not _is_admin_unlocked(st),
                ):
                    set_ui_kill_switch(False)
                    st.rerun()
            else:
                if st.button("🚨 긴급 정지 (킬스위치 ON)", width="stretch", key="toggle_kill_on"):
                    set_ui_kill_switch(True)
                    st.rerun()

        readiness_rows = [
            {"항목": "봇 주문 최종결정", "상태": "GPT Astra 키 설정 · 응답 미검증" if has_openai_key else "키 미설정 · 신규주문 보류", "내용": "Gemini·로컬 ML은 자문만 제공 · 실제 API 응답은 유료 호출 전까지 미검증"},
            {"항목": "키움 API", "상태": "✅ 자격 설정됨 · 통신 미검증" if exec_status["kiwoom_configured"] else "⬜ 키 미입력", "내용": "모의계좌 자격" if exec_status.get("kiwoom_is_paper") else "실계좌 자격 설정 · LIVE_TRADING 상태와 별도"},
            {"항목": "Upbit API", "상태": "✅ 자격 설정됨 · 통신 미검증" if exec_status["upbit_configured"] else "⬜ 키 미입력", "내용": "주문 권한은 DRY RUN/LIVE 설정과 주문 가드가 통제"},
            {"항목": "실계좌 자동주문 스위치 (LIVE_TRADING)", "상태": "🟢 LIVE ON" if exec_status["live_trading"] else "🔒 DRY RUN", "내용": f"1회 한도 ₩{exec_status['max_order_krw']:,.0f} / ${exec_status['max_order_usd']:,.0f}"},
        ]
        st.dataframe(pd.DataFrame(readiness_rows), width="stretch", hide_index=True)

        with st.expander("🛡️ 실시간 보안 점검 현황 & 감사 로그 (Security Audit)", expanded=False):
            st.dataframe(pd.DataFrame(_evaluate_security_posture()), width="stretch", hide_index=True)
            sec_events = get_recent_security_events(limit=15)
            if sec_events:
                st.caption("📋 최근 보안 감사 로그 (로그인·PIN·킬스위치·차단 이력)")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "시각(KST)": e.get("timestamp", "").replace("T", " "),
                                "등급": e.get("severity", "INFO"),
                                "이벤트": e.get("event", ""),
                                "상세": e.get("detail", ""),
                            }
                            for e in sec_events
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

        broker_kr_lbl = "🇰🇷 키움 국내" if is_kiwoom_broker else "🇰🇷 한투 국내"
        broker_us_lbl = "🇺🇸 키움 미국" if is_kiwoom_broker else "🇺🇸 한투 미국"
        broker_pick = st.segmented_control(
            "브로커 선택",
            options=["upbit", "stock_kr", "stock_us"],
            format_func=lambda k: "🪙 업비트" if k == "upbit" else (broker_kr_lbl if k == "stock_kr" else broker_us_lbl),
            default="stock_kr",
            label_visibility="collapsed",
            key="broker_test_seg",
        ) or "stock_kr"

        b1, b2, b3 = st.columns(3)
        with b1:
            b_sym = st.text_input(
                "종목",
                value="KRW-BTC" if broker_pick == "upbit" else ("005930" if broker_pick == "stock_kr" else "NVDA"),
                key=f"b_sym_{broker_pick}",
            )
        with b2:
            b_side = st.selectbox("방향", ["BUY", "SELL"], key=f"b_side_{broker_pick}")
        with b3:
            b_amt = st.number_input(
                "금액(원)" if broker_pick == "upbit" else "수량(주)",
                min_value=1.0,
                value=50_000.0 if broker_pick == "upbit" else 1.0,
                step=10_000.0 if broker_pick == "upbit" else 1.0,
                key=f"b_amt_{broker_pick}",
            )

        btn_order, btn_bal = st.columns(2)
        with btn_order:
            if st.button("🧪 주문 어댑터 검증 (DRY RUN)", width="stretch", key="test_broker_order_btn"):
                safe_guard = OrderGuard(RiskGuardConfig(
                    live_trading=False,
                    kill_switch=guard_cfg.kill_switch,
                    max_order_krw=guard_cfg.max_order_krw,
                    max_order_usd=guard_cfg.max_order_usd,
                    daily_max_orders=guard_cfg.daily_max_orders,
                ))
                safe_stock = (
                    KiwoomBrokerAdapter(guard=safe_guard)
                    if is_kiwoom_broker
                    else KISBrokerAdapter(guard=safe_guard)
                )
                if broker_pick == "upbit":
                    resp = UpbitBrokerAdapter(guard=safe_guard).submit_market_order(
                        market=b_sym.strip().upper(),
                        side=b_side,
                        krw_amount=b_amt if b_side == "BUY" else None,
                        volume=0.001 if b_side == "SELL" else None,
                        estimated_price=100_000_000.0,
                    )
                elif broker_pick == "stock_kr":
                    resp = safe_stock.submit_kr_order(
                        ticker=b_sym.strip(),
                        side=b_side,
                        quantity=int(b_amt),
                        price=80_000.0,
                    )
                else:
                    resp = safe_stock.submit_us_order(
                        ticker=b_sym.strip().upper(),
                        side=b_side,
                        quantity=int(b_amt),
                        price=140.0,
                    )
                if resp.accepted:
                    st.success(f"{resp.message} (ID: {resp.order_id})")
                    st.json(resp.raw or {})
                else:
                    st.error(resp.message)
        with btn_bal:
            if st.button(
                "📡 브로커 실연결(잔고) 점검",
                width="stretch",
                key="test_broker_bal_btn",
                disabled=not _is_admin_unlocked(st),
            ):
                try:
                    if broker_pick == "upbit":
                        if not upbit_adapter.is_configured:
                            st.info("`.env`에 `UPBIT_ACCESS_KEY`, `UPBIT_SECRET_KEY`를 설정하고 AWS 고정 IP(`52.79.142.80`)를 업비트에 등록하세요.")
                        else:
                            accounts = upbit_adapter.get_accounts()
                            st.success(f"업비트 API 연결 성공! 보유 화폐 {len(accounts)}종")
                    elif is_kiwoom_broker:
                        if not kiwoom_adapter.is_configured:
                            st.info("`.env`에 `KIWOOM_APP_KEY`, `KIWOOM_APP_SECRET`를 설정하고 키움 REST API(openapi.kiwoom.com)에 AWS IP(`52.79.142.80`)를 등록하세요. 기본값은 모의투자(MOCK)입니다.")
                        elif broker_pick == "stock_kr":
                            bal = kiwoom_adapter.get_kr_balance()
                            st.success(f"키움 {'모의투자(MOCK)' if kiwoom_adapter.is_paper else '실전'} 국내 API 연결 성공! ({bal.get('return_msg', 'OK')})")
                        else:
                            bal = kiwoom_adapter.get_us_balance()
                            st.success(f"키움 {'모의투자(MOCK)' if kiwoom_adapter.is_paper else '실전'} 미국 API 연결 성공! ({bal.get('return_msg', 'OK')})")
                    else:
                        if not kis_adapter.is_configured:
                            st.info("`.env`에 `KIS_APP_KEY`, `KIS_APP_SECRET`, `KIS_ACCOUNT_NO`(8자리+2자리)를 설정하세요. 기본값은 모의투자(VTS)입니다.")
                        else:
                            bal = kis_adapter.get_kr_balance()
                            st.success(f"한투 {'모의투자(VTS)' if kis_adapter.is_paper else '실전'} API 연결 성공! ({bal.get('msg1', 'OK')})")
                except Exception as exc:
                    st.error(f"브로커 연결 확인 실패: {_sanitize_error_message(exc)}")

        if exec_status["recent_orders"]:
            with st.expander(f"🧾 통합 브로커 주문 원장 ({len(exec_status['recent_orders'])}건)", expanded=False):
                ledger_df = pd.DataFrame(
                    [
                        {
                            "일시": o.get("timestamp", "")[:19].replace("T", " "),
                            "출처": o.get("source", ""),
                            "브로커": o.get("broker", ""),
                            "방향": o.get("side", ""),
                            "종목": o.get("symbol", ""),
                            "수량": o.get("quantity", 0),
                            "금액": o.get("notional", 0),
                            "모드": (
                                "DRY"
                                if o.get("dry_run")
                                else (("MOCK" if o.get("broker") == "KIWOOM" else "VTS") if o.get("paper_account") else "LIVE")
                            ),
                            "결과": "✅" if o.get("accepted") else "⛔",
                            "메시지": o.get("message", ""),
                        }
                        for o in exec_status["recent_orders"][:25]
                    ]
                )
                st.dataframe(ledger_df, width="stretch", hide_index=True)

    st.markdown('<div class="section-kicker">PINE SCRIPT V6 &amp; WEBHOOK</div>', unsafe_allow_html=True)
    st.subheader("트레이딩뷰 Pine Script v6 최신 멀티전략 코드")
    if MODERN_PINE_PATH.exists():
        pine_source = MODERN_PINE_PATH.read_text(encoding="utf-8")
        dl_col, hook_col = st.columns([1, 1.5])
        with dl_col:
            st.download_button(
                "📥 Pine Script v6 다운로드 (.pine)",
                data=pine_source.encode("utf-8"),
                file_name="minho_modern_multi_strategy_v6.pine",
                mime="text/plain",
                width="stretch",
            )
        with hook_col:
            webhook_sample = json.dumps(
                {
                    "secret": "YOUR_WEBHOOK_SECRET",
                    "action": "BUY",
                    "symbol": "{{ticker}}",
                    "price": "{{close}}",
                    "event_id": "{{ticker}}_{{timenow}}",
                },
                indent=2,
                ensure_ascii=False,
            ).replace('"{{close}}"', "{{close}}")
            st.code(webhook_sample, language="json")
        with st.expander("Pine Script v6 전체 소스 보기", expanded=False):
            st.code(pine_source, language="pinescript")


def _render_streamlit_app() -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    load_dotenv(Path(__file__).with_name(".env"), override=True)
    st.set_page_config(
        page_title="MinhoView · TradingView Pro & 3-Bot Studio",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard-dynamic-subset.min.css');
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=IBM+Plex+Sans+KR:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            color-scheme: dark;
            --black: #000000;
            --obsidian: #050507;
            --panel: #0A0A0E;
            --bg-app: #000000;
            --bg-card: rgba(5, 5, 7, 0.84);
            --bg-elevated: rgba(12, 12, 16, 0.92);
            --bg-hover: rgba(20, 18, 15, 0.96);
            --gold: #E8C67A;
            --gold-hi: #FCEAC0;
            --gold-lo: #C99F4B;
            --hair: rgba(232, 198, 122, 0.34);
            --line: rgba(255, 255, 255, 0.09);
            --border: rgba(255, 255, 255, 0.10);
            --border-strong: rgba(232, 198, 122, 0.56);
            --accent: #E8C67A;
            --accent-bright: #FCEAC0;
            --accent-hover: #C99F4B;
            --up: #10B981;
            --down: #F43F5E;
            --warn: #E8C67A;
            --text: #FFFFFF;
            --text-sub: rgba(255, 255, 255, 0.64);
            --text-muted: rgba(255, 255, 255, 0.44);
            --serif: "Cormorant Garamond", "Bodoni 72", Georgia, serif;
            --sans: "Plus Jakarta Sans", "IBM Plex Sans KR", "Pretendard", -apple-system, BlinkMacSystemFont, sans-serif;
            --mono: "JetBrains Mono", ui-monospace, Menlo, monospace;
            font-variant-numeric: tabular-nums;
        }
        html, body, .stApp {
            background:
                radial-gradient(52% 28% at 24% -6%, rgba(232, 198, 122, 0.13), rgba(232, 198, 122, 0.03) 52%, transparent 74%),
                radial-gradient(46% 24% at 82% -4%, rgba(252, 234, 192, 0.08), rgba(201, 159, 75, 0.02) 55%, transparent 72%),
                radial-gradient(60% 30% at 50% 108%, rgba(232, 198, 122, 0.06), transparent 68%),
                var(--black) !important;
            color: var(--text) !important;
            font-family: var(--sans) !important;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
            height: 2.1rem !important;
        }
        [data-testid="stToolbarActions"],
        [data-testid="stMainMenu"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1560px !important;
            padding: 0.15rem 1.5rem 2.8rem !important;
        }

        /* ELDO Obsidian Ticker Ribbon */
        .live-ticker-bar {
            display: flex;
            align-items: center;
            overflow: hidden;
            white-space: nowrap;
            height: 36px;
            padding: 0 14px;
            margin: 0 0 12px;
            border-radius: 999px;
            background: rgba(5, 5, 7, 0.78);
            backdrop-filter: blur(14px);
            border: 1px solid var(--line);
        }
        .live-ticker-track {
            display: inline-flex;
            align-items: center;
            gap: 24px;
            animation: mvTickerScroll 42s linear infinite;
        }
        .live-ticker-bar:hover .live-ticker-track {
            animation-play-state: paused;
        }
        @keyframes mvTickerScroll {
            0% { transform: translateX(0); }
            100% { transform: translateX(-50%); }
        }
        .tk-item {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-family: var(--mono);
            font-size: .72rem;
            letter-spacing: .03em;
        }
        .tk-label { color: rgba(255, 255, 255, 0.56); font-weight: 500; }
        .tk-price { color: #FFFFFF; font-weight: 600; }
        .tk-up { color: #10B981; font-weight: 600; }
        .tk-down { color: #F43F5E; font-weight: 600; }
        .tk-flat { color: var(--text-muted); font-weight: 500; }

        [data-testid="stSidebar"] > div:first-child {
            background: #030305 !important;
            border-right: 1px solid var(--line) !important;
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--text-muted) !important;
            font-size: .76rem !important;
        }
        [data-testid="stMainBlockContainer"] h1 {
            font-size: 1.42rem !important;
            font-weight: 700 !important;
            letter-spacing: -.02em;
            color: #FFFFFF !important;
        }
        [data-testid="stMainBlockContainer"] h2 {
            font-size: 1.14rem !important;
            font-weight: 650 !important;
            color: #FFFFFF !important;
        }
        [data-testid="stMainBlockContainer"] h3 {
            font-size: 1.0rem !important;
            font-weight: 650 !important;
            color: #FFFFFF !important;
        }

        /* ELDO Top Navigation Bar + Editorial Hero Stage */
        .eldo-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 10px 4px 14px;
            border-bottom: 1px solid var(--line);
            margin-bottom: 16px;
        }
        .eldo-bar-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-icon {
            display: inline-grid;
            place-items: center;
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(155deg, rgba(232, 198, 122, 0.16) 0%, rgba(5, 5, 7, 0.96) 72%);
            border: 1px solid rgba(232, 198, 122, 0.44);
            color: var(--gold-hi);
            font-family: var(--serif);
            font-weight: 600;
            font-size: 1.18rem;
            letter-spacing: .02em;
            box-shadow: 0 0 22px rgba(232, 198, 122, 0.14);
        }
        .eldo-brand-text {
            font-family: var(--mono);
            font-size: .72rem;
            letter-spacing: .24em;
            text-transform: uppercase;
            color: rgba(255, 255, 255, 0.78);
            font-weight: 500;
        }
        .eldo-brand-sub {
            font-size: .7rem;
            color: var(--text-muted);
            margin-top: 1px;
        }
        .nav-right {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .eldo-hero {
            text-align: center;
            padding: 2px 8px 12px;
            position: relative;
        }
        .eldo-hero-title {
            margin: 0 !important;
            font-family: var(--serif) !important;
            font-weight: 400 !important;
            font-size: clamp(2.15rem, 4.0vw, 3.35rem) !important;
            line-height: 1.02 !important;
            letter-spacing: .07em !important;
            color: #FFFFFF !important;
        }
        .eldo-hero-title em {
            font-family: var(--serif) !important;
            font-style: italic !important;
            font-weight: 400 !important;
            letter-spacing: .02em !important;
            background: linear-gradient(110deg, #C99F4B 0%, #FCEAC0 42%, #FFFFFF 55%, #E8C67A 76%, #C99F4B 100%) !important;
            -webkit-background-clip: text !important;
            background-clip: text !important;
            color: transparent !important;
        }
        .eldo-hero-index {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 9px;
            font-family: var(--mono);
            font-size: .64rem;
            letter-spacing: .26em;
            text-transform: uppercase;
            color: var(--text-muted);
        }
        .eldo-dot {
            display: inline-block;
            width: 3px;
            height: 3px;
            border-radius: 999px;
            background: var(--gold);
            box-shadow: 0 0 8px rgba(252, 234, 192, 0.85);
        }
        .fng-pill {
            display: inline-flex;
            align-items: center;
            gap: 9px;
            padding: 6px 14px;
            border-radius: 999px;
            background: rgba(0, 0, 0, 0.68);
            backdrop-filter: blur(14px);
            border: 1px solid var(--hair);
            font-size: .73rem;
            transition: border-color .2s ease, box-shadow .2s ease;
        }
        .fng-pill:hover {
            border-color: rgba(252, 234, 192, 0.8);
            box-shadow: 0 0 26px rgba(232, 198, 122, 0.22);
        }
        .fng-track {
            width: 52px;
            height: 4px;
            border-radius: 99px;
            background: rgba(255, 255, 255, 0.12);
            overflow: hidden;
        }
        .fng-track span {
            display: block;
            height: 100%;
            background: linear-gradient(90deg, #F43F5E, #E8C67A, #10B981);
        }

        /* ELDO .tri-card 3-Bot Obsidian Glass Stage Cards */
        .bot-cards-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            margin: 0 0 18px;
        }
        .bot-card {
            position: relative;
            padding: 16px 20px 14px;
            border-radius: 18px;
            background: rgba(5, 5, 7, 0.82);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.10);
            box-shadow: 0 24px 72px rgba(0, 0, 0, 0.88), inset 0 1px 0 rgba(252, 234, 192, 0.10);
            transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
        }
        .bot-card:hover {
            transform: translateY(-3px);
            border-color: rgba(232, 198, 122, 0.58);
            box-shadow: 0 28px 84px rgba(0, 0, 0, 0.94), 0 0 40px rgba(232, 198, 122, 0.15);
        }
        .bot-card-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }
        .bot-card-name {
            display: flex;
            align-items: center;
            gap: 7px;
            color: var(--text-sub);
            font-size: .78rem;
            font-weight: 600;
        }
        .accent-dot {
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 999px;
            flex-shrink: 0;
            box-shadow: 0 0 8px currentColor;
        }
        .bot-card-slots {
            font-family: var(--mono);
            color: var(--text-muted);
            font-size: .68rem;
            letter-spacing: .04em;
        }
        .bot-card-body {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 10px;
        }
        .bot-card-amount {
            color: #FFFFFF;
            font-size: 1.38rem;
            font-weight: 750;
            letter-spacing: -.025em;
        }
        .tri-meta {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            margin-top: 11px;
            padding-top: 9px;
            border-top: 1px solid rgba(255, 255, 255, 0.07);
        }
        .tri-serif {
            font-family: var(--serif);
            font-style: italic;
            font-size: 1.24rem;
            font-weight: 400;
            color: rgba(255, 255, 255, 0.9);
            line-height: 1;
        }
        .tri-tag {
            font-family: var(--mono);
            font-size: .62rem;
            letter-spacing: .16em;
            text-transform: uppercase;
            color: var(--gold);
        }
        .ret-pill {
            padding: 3px 9px;
            border-radius: 999px;
            font-family: var(--mono);
            font-size: .72rem;
            font-weight: 600;
        }
        .ret-up { background: rgba(16, 185, 129, 0.13); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.25); }
        .ret-down { background: rgba(244, 63, 94, 0.13); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.25); }
        .ret-flat { background: rgba(255, 255, 255, 0.06); color: rgba(255, 255, 255, 0.65); border: 1px solid var(--line); }

        /* Primary 7-Tab Main Navigation Bar — Flat Matte Moderate Champagne Gold (Zero Gradient) */
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] {
            gap: 6px !important;
            padding: 6px 8px !important;
            background: #A88F5E !important;
            background-image: none !important;
            background-color: #A88F5E !important;
            border: 1px solid #BFA673 !important;
            border-radius: 14px !important;
            margin-bottom: 18px !important;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.72) !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
            flex: 1 1 0% !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            height: 44px !important;
            padding: 0 12px !important;
            border-radius: 10px !important;
            background: transparent !important;
            background-image: none !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: #241E14 !important;
            transition: background-color .15s ease, color .15s ease !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"] *,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] * {
            color: #241E14 !important;
            font-size: .88rem !important;
            font-weight: 700 !important;
            letter-spacing: -.01em !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:hover,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:hover {
            background: #B9A06E !important;
            background-image: none !important;
            background-color: #B9A06E !important;
            border-color: rgba(0, 0, 0, 0.10) !important;
            color: #000000 !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:hover *,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:hover * {
            color: #000000 !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:active,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:focus {
            background: #CCB584 !important;
            background-image: none !important;
            background-color: #CCB584 !important;
            border: 1px solid rgba(0, 0, 0, 0.20) !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22) !important;
            color: #000000 !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"] *,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] *,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:active *,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:focus * {
            color: #000000 !important;
            font-weight: 800 !important;
        }
        /* Nested Sub-Tabs inside tab panels stay dark obsidian */
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] {
            background: rgba(5, 5, 7, 0.88) !important;
            background-color: rgba(5, 5, 7, 0.88) !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            border-radius: 999px !important;
            padding: 4px 6px !important;
            box-shadow: none !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
            flex: 0 1 auto !important;
            height: 36px !important;
            padding: 0 16px !important;
            border-radius: 999px !important;
            background: transparent !important;
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: rgba(255, 255, 255, 0.72) !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"] *,
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] * {
            color: rgba(255, 255, 255, 0.72) !important;
            font-size: .8rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:hover,
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:hover {
            background: rgba(232, 198, 122, 0.10) !important;
            background-color: rgba(232, 198, 122, 0.10) !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] {
            background: #A88B52 !important;
            background-image: none !important;
            background-color: #A88B52 !important;
            border: 1px solid #C2A468 !important;
            box-shadow: none !important;
            color: #090805 !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"] *,
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] * {
            color: #000000 !important;
            font-weight: 750 !important;
        }
        [data-baseweb="tab-highlight"],
        [data-baseweb="tab-border"],
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none !important;
            opacity: 0 !important;
            visibility: hidden !important;
            height: 0 !important;
            background: transparent !important;
        }

        /* Superchart Studio Header & Watchlist Dock */
        .studio-symbol {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 16px;
            border-radius: 14px;
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--line);
            min-height: 44px;
        }
        .studio-code {
            color: #FFFFFF;
            font-family: var(--mono);
            font-size: .95rem;
            font-weight: 700;
            letter-spacing: .03em;
        }
        .studio-name {
            color: var(--text-sub);
            font-size: .82rem;
            font-weight: 500;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .studio-exchange {
            margin-left: auto;
            padding: 3px 10px;
            border-radius: 999px;
            background: rgba(232, 198, 122, 0.10);
            border: 1px solid var(--hair);
            color: var(--gold-hi);
            font-family: var(--mono);
            font-size: .64rem;
            letter-spacing: .12em;
            font-weight: 600;
        }
        .dock-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 2px 8px;
            color: #FFFFFF;
            font-size: .84rem;
            font-weight: 650;
        }
        .dock-hint {
            font-family: var(--mono);
            color: var(--gold);
            font-size: .66rem;
            letter-spacing: .08em;
        }

        /* Bot Clean Header */
        .bot-header-clean { padding: 4px 0 10px; }
        .bot-header-meta {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .bot-header-title {
            color: #FFFFFF;
            font-size: 1.16rem;
            font-weight: 750;
            letter-spacing: -.02em;
        }
        .bot-header-sub {
            margin: 5px 0 0;
            color: var(--text-sub);
            font-size: .8rem;
        }
        .soft-pill {
            padding: 3px 10px;
            border-radius: 999px;
            background: rgba(0, 0, 0, 0.65);
            border: 1px solid var(--line);
            color: var(--text-sub);
            font-family: var(--mono);
            font-size: .68rem;
            font-weight: 500;
        }
        .sub-label {
            margin: 6px 0 8px;
            color: rgba(255, 255, 255, 0.9);
            font-size: .86rem;
            font-weight: 650;
        }

        /* ELDO Obsidian Glass Surfaces & 1px Champagne Showcase Frames */
        [data-testid="stMetric"],
        [data-testid="stDataFrame"],
        [data-testid="stAlert"],
        [data-testid="stExpander"],
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(5, 5, 7, 0.84) !important;
            backdrop-filter: blur(12px) !important;
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 16px !important;
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.72) !important;
        }
        .stPlotlyChart {
            background: #050507 !important;
            border: 1px solid rgba(232, 198, 122, 0.28) !important;
            border-radius: 16px !important;
            overflow: hidden !important;
            box-shadow: 0 0 64px rgba(232, 198, 122, 0.09), 0 36px 96px rgba(0, 0, 0, 0.92) !important;
        }
        [data-testid="stMetric"] {
            padding: 14px 16px !important;
            transition: border-color .2s ease !important;
        }
        [data-testid="stMetric"]:hover {
            border-color: rgba(232, 198, 122, 0.36) !important;
        }
        [data-testid="stMetricLabel"] p {
            color: var(--text-muted) !important;
            font-family: var(--mono) !important;
            font-size: .7rem !important;
            letter-spacing: .05em !important;
            font-weight: 500 !important;
        }
        [data-testid="stMetricValue"] {
            color: #FFFFFF !important;
            font-size: 1.24rem !important;
            font-weight: 750 !important;
            letter-spacing: -.02em !important;
        }
        [data-testid="stMetricDelta"]:has([data-testid="stMetricDeltaIcon-Up"]) {
            color: #34D399 !important;
            background: rgba(16, 185, 129, 0.12) !important;
            border-radius: 999px;
        }
        [data-testid="stMetricDelta"]:has([data-testid="stMetricDeltaIcon-Down"]) {
            color: #FB7185 !important;
            background: rgba(244, 63, 94, 0.12) !important;
            border-radius: 999px;
        }
        [data-testid="stIFrame"] {
            border: 1px solid rgba(232, 198, 122, 0.24) !important;
            border-radius: 14px !important;
            background: #050507 !important;
            box-shadow: 0 24px 70px rgba(0, 0, 0, 0.85) !important;
        }

        /* ELDO Hairline Pill Secondary Buttons & Liquid Gold Primary CTA */
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button {
            min-height: 40px;
            padding: 6px 16px !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 12px !important;
            background: rgba(5, 5, 7, 0.78) !important;
            backdrop-filter: blur(12px) !important;
            color: rgba(255, 255, 255, 0.86) !important;
            font-size: .8rem !important;
            font-weight: 600 !important;
            justify-content: flex-start;
            transition: all .2s ease !important;
        }
        [data-testid="stButton"] > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            background: rgba(16, 14, 11, 0.92) !important;
            border-color: rgba(232, 198, 122, 0.62) !important;
            color: var(--gold-hi) !important;
            box-shadow: 0 0 24px rgba(232, 198, 122, 0.16) !important;
        }
        [data-testid="stButton"] > button[kind="primary"] {
            background: #B59B69 !important;
            background-image: none !important;
            border-color: #C7AE7C !important;
            color: #000000 !important;
            font-weight: 750 !important;
            letter-spacing: .01em !important;
            justify-content: center;
            box-shadow: none !important;
        }
        [data-testid="stButton"] > button[kind="primary"]:hover,
        [data-testid="stButton"] > button[kind="primary"]:active,
        [data-testid="stButton"] > button[kind="primary"]:focus {
            background: #C4AB79 !important;
            background-image: none !important;
            color: #000000 !important;
            box-shadow: none !important;
        }
        [data-testid="stButton"] > button[kind="primary"] * {
            color: #000000 !important;
        }
        input, textarea,
        [data-baseweb="input"],
        [data-baseweb="select"] > div,
        [data-testid="stDateInputField"],
        [data-testid="stNumberInput"] button,
        [data-testid="stDateInput"] button {
            background: rgba(5, 5, 7, 0.88) !important;
            color: #FFFFFF !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
            border-radius: 12px !important;
            font-size: .8rem !important;
        }
        [data-testid="stButtonGroup"] button {
            border-radius: 999px !important;
            font-size: .76rem !important;
            font-weight: 600 !important;
            transition: background-color .16s ease, border-color .16s ease, color .16s ease !important;
        }
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
            background: #B59B69 !important;
            border-color: #CCB584 !important;
            color: #000000 !important;
            font-weight: 750 !important;
        }
        [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * {
            color: #000000 !important;
        }
        button:focus-visible,
        [role="tab"]:focus-visible,
        input:focus-visible {
            outline: 2px solid #E8C67A !important;
            outline-offset: 2px !important;
        }
        .empty-state-card {
            padding: 18px 20px;
            margin: 6px 0 12px;
            border-radius: 16px;
            background: rgba(5, 5, 7, 0.84);
            border: 1px dashed rgba(232, 198, 122, 0.28);
            text-align: center;
        }
        .empty-state-title {
            color: rgba(255, 255, 255, 0.90);
            font-size: .88rem;
            font-weight: 650;
            margin-bottom: 5px;
        }
        .empty-state-desc {
            color: var(--text-sub);
            font-size: .76rem;
            line-height: 1.5;
        }
        .sidebar-health-card {
            margin: 0.7rem 0 1rem;
            padding: 12px 14px;
            border: 1px solid rgba(232, 198, 122, 0.24);
            border-radius: 14px;
            background: rgba(5, 5, 7, 0.9);
            font-size: .74rem;
            line-height: 1.6;
        }
        .sidebar-health-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 2px 0;
        }
        .sidebar-health-row span { color: var(--text-muted); }
        .sidebar-health-row strong { color: #FFFFFF; font-family: var(--mono); font-size: .72rem; }
        .login-gate-card {
            max-width: 440px;
            margin: 6vh auto 0;
            padding: 28px 28px 22px;
            border-radius: 20px;
            background: rgba(5, 5, 7, 0.92);
            border: 1px solid rgba(232, 198, 122, 0.38);
            box-shadow: 0 28px 90px rgba(0, 0, 0, 0.92), 0 0 44px rgba(232, 198, 122, 0.10);
            text-align: center;
        }
        .login-gate-card h2 {
            margin: 10px 0 6px !important;
            font-family: var(--serif) !important;
            font-size: 1.8rem !important;
            color: #FFFFFF !important;
        }
        .login-gate-card p {
            color: var(--text-sub);
            font-size: .8rem;
            margin: 0 0 14px;
        }

        /* ELDO Editorial Banners, Kickers & Signal Cards */
        .bot-banner {
            margin: 2px 0 16px;
            padding: 18px 22px;
            border: 1px solid rgba(232, 198, 122, 0.24);
            border-radius: 18px;
            background:
                radial-gradient(60% 140% at 0% 0%, rgba(232, 198, 122, 0.08), transparent 65%),
                rgba(5, 5, 7, 0.86);
            backdrop-filter: blur(14px);
            box-shadow: 0 22px 60px rgba(0, 0, 0, 0.82);
        }
        .bot-banner-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 6px;
        }
        .bot-banner h3 { margin: 0 0 5px !important; font-size: 1.08rem !important; color: #FFFFFF !important; font-weight: 700 !important; }
        .bot-banner p { margin: 0; color: var(--text-sub); font-size: .8rem; line-height: 1.5; }
        .pill-chip {
            padding: 3px 11px;
            border-radius: 999px;
            border: 1px solid var(--hair);
            background: rgba(0, 0, 0, 0.65);
            color: var(--gold-hi);
            font-family: var(--mono);
            font-size: .64rem;
            letter-spacing: .08em;
            font-weight: 500;
        }
        .section-kicker {
            margin: 1.0rem 0 .35rem;
            color: var(--gold) !important;
            font-family: var(--mono);
            font-size: .64rem;
            font-weight: 600;
            letter-spacing: .22em;
            text-transform: uppercase;
        }
        .tv-up, .flow-positive { color: #34D399 !important; font-weight: 700; }
        .tv-down, .flow-negative { color: #FB7185 !important; font-weight: 700; }
        .tv-flat, .flow-neutral { color: var(--text) !important; }
        .trend-status { margin-top: 5px; font-size: .74rem; font-weight: 600; }
        .flow-value {
            padding: 15px 18px;
            border: 1px solid var(--line);
            border-radius: 16px;
            background: var(--bg-card);
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.72);
        }
        .flow-value span { color: var(--text-muted); font-size: .74rem; }
        .flow-value strong { display: block; margin-top: 6px; font-size: 1.15rem; }
        .tv-signal-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 10px;
            margin: 12px 0;
        }
        .tv-signal-card {
            padding: 14px 15px;
            border: 1px solid var(--line);
            border-radius: 14px;
            background: var(--bg-card);
            transition: border-color .18s ease;
        }
        .tv-signal-card:hover { border-color: var(--hair); }
        .tv-signal-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 4px;
            margin-bottom: 6px;
        }
        .tv-signal-cat { font-family: var(--mono); color: var(--text-muted); font-size: .62rem; letter-spacing: .1em; text-transform: uppercase; }
        .tv-badge { padding: 2px 8px; border-radius: 999px; font-family: var(--mono); font-size: .64rem; font-weight: 700; }
        .tv-badge-bull { background: rgba(16, 185, 129, 0.14); color: #34D399; }
        .tv-badge-neutral { background: rgba(232, 198, 122, 0.14); color: var(--gold-hi); }
        .tv-badge-bear { background: rgba(244, 63, 94, 0.14); color: #FB7185; }
        .tv-signal-name { color: #FFFFFF; font-size: .82rem; font-weight: 700; margin-bottom: 4px; }
        .tv-signal-headline { color: rgba(255, 255, 255, 0.76); font-size: .74rem; margin-bottom: 4px; }
        .tv-signal-detail { color: var(--text-muted); font-size: .7rem; line-height: 1.45; }
        .tp-box {
            padding: 14px 16px;
            border: 1px solid var(--line);
            border-radius: 16px;
            background: var(--bg-card);
            margin-bottom: 10px;
        }
        .tp-box-title {
            color: #FFFFFF;
            font-size: .82rem;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .tp-row {
            padding: 8px 0;
            border-top: 1px solid rgba(255, 255, 255, 0.07);
        }
        .tp-row:first-of-type { border-top: none; padding-top: 2px; }
        .tp-row-head {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 3px;
        }
        .tp-badge { padding: 2px 9px; border-radius: 999px; font-size: .68rem; font-weight: 800; }
        .tp-grade { color: rgba(255, 255, 255, 0.88); font-size: .75rem; font-weight: 650; }
        .tp-price { font-family: var(--mono); color: #FFFFFF; font-size: .78rem; font-weight: 700; margin-left: auto; }
        .tp-date { font-family: var(--mono); color: var(--text-muted); font-size: .68rem; }
        .tp-why { color: var(--text-sub); font-size: .72rem; line-height: 1.42; }
        .studio-live-price { font-family: var(--mono); color: #FFFFFF; font-size: .96rem; font-weight: 700; margin-left: 6px; }
        .sess-pill {
            display: inline-flex; align-items: center; gap: 6px;
            padding: 5px 12px; border-radius: 999px;
            background: rgba(0, 0, 0, 0.66); border: 1px solid var(--line);
            color: var(--text-sub); font-family: var(--mono); font-size: .66rem; letter-spacing: .06em;
        }
        .sess-dot-on { width: 5px; height: 5px; border-radius: 999px; background: #10B981; box-shadow: 0 0 8px #10B981; }
        .sess-dot-off { width: 5px; height: 5px; border-radius: 999px; background: rgba(255, 255, 255, 0.25); }
        .bot-card-subrow {
            display: flex; align-items: center; justify-content: space-between;
            margin-top: 9px; font-size: .72rem; color: var(--text-muted);
        }
        .bot-card-bar {
            height: 3px; border-radius: 999px; margin-top: 6px;
            background: rgba(255, 255, 255, 0.08); overflow: hidden;
        }
        .bot-card-bar > span { display: block; height: 100%; border-radius: 999px; }
        .suit-wrap {
            padding: 13px 16px; margin-bottom: 10px;
            border-radius: 16px; background: var(--bg-card);
            border: 1px solid var(--line);
        }
        .suit-head {
            display: flex; align-items: center; flex-wrap: wrap; gap: 10px;
            margin-bottom: 9px;
        }
        .suit-title { font-family: var(--mono); color: var(--gold); font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; }
        .suit-verdict { color: #FFFFFF; font-size: .84rem; font-weight: 700; }
        .suit-drivers { margin-left: auto; color: var(--text-muted); font-size: .72rem; }
        .suit-track {
            position: relative; height: 7px; border-radius: 999px;
            background: linear-gradient(90deg, #F43F5E 0%, #C99F4B 48%, #E8C67A 72%, #10B981 100%);
        }
        .suit-pin {
            position: absolute; top: -4px; width: 15px; height: 15px;
            margin-left: -7px; border-radius: 999px;
            background: #FFFFFF; border: 3px solid #000000;
            box-shadow: 0 0 12px rgba(252, 234, 192, 0.8);
        }
        .suit-scale {
            display: flex; justify-content: space-between;
            margin-top: 6px; font-family: var(--mono); font-size: .64rem; color: var(--text-muted);
        }
        .pos-track-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 12px; margin: 6px 0 16px;
        }
        .pos-track-card {
            padding: 14px 16px; border-radius: 16px;
            background: var(--bg-card); border: 1px solid var(--line);
            box-shadow: 0 16px 44px rgba(0, 0, 0, 0.78);
            transition: border-color .2s ease, transform .18s ease;
        }
        .pos-track-card:hover { border-color: var(--border-strong); transform: translateY(-2px); }
        .pos-track-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }
        .pos-track-code { font-family: var(--mono); color: var(--text-muted); font-size: .7rem; }
        .pos-track-price-line { display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 10px; }
        .pos-live-price { color: #FFFFFF; font-size: 1.04rem; font-weight: 750; }
        .pos-tv-link { color: var(--gold-hi) !important; font-family: var(--mono); font-size: .68rem; font-weight: 600; text-decoration: none; }
        .pos-range-bar {
            position: relative; height: 5px; border-radius: 999px;
            background: rgba(255, 255, 255, 0.1); margin: 4px 0 7px;
        }
        .pos-range-fill { height: 100%; border-radius: 999px; opacity: 0.78; }
        .pos-buy-tick {
            position: absolute; top: -3px; width: 2px; height: 11px;
            background: rgba(255, 255, 255, 0.7);
        }
        .pos-cur-pin {
            position: absolute; top: -4px; width: 13px; height: 13px;
            margin-left: -6px; border-radius: 999px;
            border: 2px solid #000000; box-shadow: 0 0 10px rgba(252, 234, 192, 0.6);
        }
        .pos-range-labels {
            display: flex; justify-content: space-between; gap: 6px;
            font-family: var(--mono); font-size: .64rem; color: var(--text-muted);
        }
        .podium-grid {
            display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px; margin: 10px 0 14px;
        }
        .podium-card {
            padding: 15px 17px; border-radius: 16px;
            background: var(--bg-card); border: 1px solid var(--line);
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.8);
            transition: border-color .2s ease;
        }
        .podium-card:hover { border-color: var(--hair); }
        .podium-gold {
            background:
                radial-gradient(80% 120% at 0% 0%, rgba(232, 198, 122, 0.14), transparent 65%),
                rgba(5, 5, 7, 0.92);
            border-color: rgba(232, 198, 122, 0.52);
            box-shadow: 0 0 36px rgba(232, 198, 122, 0.12), 0 22px 60px rgba(0, 0, 0, 0.9);
        }
        .podium-top { display: flex; align-items: center; gap: 6px; margin-bottom: 7px; }
        .podium-medal { font-size: .78rem; font-weight: 750; color: var(--gold-hi); }
        .podium-setup { font-family: var(--mono); font-size: .64rem; color: var(--text-sub); padding: 2px 8px; border-radius: 999px; background: rgba(255, 255, 255, 0.06); }
        .podium-score { margin-left: auto; font-family: var(--mono); font-size: .82rem; font-weight: 750; color: #FFFFFF; }
        .podium-name { color: #FFFFFF; font-size: .96rem; font-weight: 750; margin-bottom: 6px; }
        .podium-name span { font-family: var(--mono); color: var(--text-muted); font-size: .72rem; font-weight: 500; margin-left: 5px; }
        .podium-price-row { display: flex; align-items: baseline; gap: 8px; margin-bottom: 6px; }
        .podium-price-row strong { color: #FFFFFF; font-size: .95rem; }
        .podium-move { margin-left: auto; font-family: var(--mono); font-size: .68rem; color: var(--gold); font-weight: 600; }
        .podium-levels { font-family: var(--mono); font-size: .68rem; color: var(--text-sub); }
        .breadth-tug {
            display: flex; height: 9px; border-radius: 999px; overflow: hidden;
            background: rgba(255, 255, 255, 0.08); margin: 6px 0 8px;
        }
        .breadth-tug-up { background: linear-gradient(90deg, #059669, #10B981); }
        .breadth-tug-flat { background: rgba(255, 255, 255, 0.25); }
        .breadth-tug-down { background: linear-gradient(90deg, #E11D48, #F43F5E); }
        .quant-ref-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 6px 0 16px;
        }
        .quant-ref-card {
            padding: 13px 15px;
            border-radius: 16px;
            background: var(--bg-card);
            border: 1px solid var(--line);
            transition: border-color .2s ease, transform .18s ease;
        }
        .quant-ref-card:hover { border-color: var(--border-strong); transform: translateY(-2px); }
        .quant-ref-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            margin-bottom: 4px;
        }
        .quant-ref-head strong { color: #FFFFFF; font-size: .8rem; font-weight: 700; }
        .quant-ref-head a { font-family: var(--mono); color: var(--gold-hi) !important; font-size: .66rem; font-weight: 600; text-decoration: none; }
        .quant-ref-repo { font-family: var(--mono); color: var(--gold); font-size: .64rem; margin-bottom: 5px; }
        .quant-ref-desc { color: var(--text-sub); font-size: .72rem; line-height: 1.45; }
        .eldo-foot {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 30px;
            padding: 18px 4px 10px;
            border-top: 1px solid var(--line);
            color: var(--text-muted);
            font-size: .72rem;
        }
        .eldo-foot-right {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
            font-family: var(--mono);
            font-size: .64rem;
            letter-spacing: .12em;
            text-transform: uppercase;
            color: rgba(232, 198, 122, 0.72);
        }
        @media (max-width: 1100px) {
            .quant-ref-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 960px) {
            .podium-grid { grid-template-columns: 1fr; }
        }
        @media (max-width: 640px) {
            .quant-ref-grid { grid-template-columns: 1fr; }
        }
        .scan-card {
            margin-bottom: 10px;
            padding: 16px;
            border: 1px solid var(--line);
            border-radius: 16px;
            background: var(--bg-card);
        }
        .scan-card-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 10px 0;
        }
        .scan-card a {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 7px 16px;
            margin-top: 8px;
            border-radius: 999px;
            background: linear-gradient(135deg, #FCEAC0 0%, #E8C67A 100%);
            color: #000000 !important;
            font-size: .78rem;
            font-weight: 750;
            text-decoration: none;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 1.1rem;
            padding-bottom: .9rem;
            border-bottom: 1px solid var(--line);
        }
        .brand-name { color: #FFFFFF; font-size: .95rem; font-weight: 750; }
        .brand-caption { font-family: var(--mono); color: var(--gold); font-size: .64rem; letter-spacing: .12em; text-transform: uppercase; }
        .sidebar-note {
            margin-top: 1rem;
            padding: 12px 14px;
            border: 1px solid var(--line);
            border-radius: 14px;
            background: var(--bg-card);
            color: var(--text-sub);
            font-size: .76rem;
            line-height: 1.55;
        }
        [data-testid="stProgress"] > div { background: rgba(255, 255, 255, 0.08) !important; }
        [data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #C99F4B, #FCEAC0) !important; }

        @media (max-width: 1180px) {
            .tv-signal-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 860px) {
            .bot-cards-grid { grid-template-columns: 1fr; }
        }

        /* =====================================================================
           3D TACTILE DEPTH & ELEVATION SYSTEM (Obsidian Slab + Matte Champagne)
           ===================================================================== */
        .eldo-bar {
            padding: 12px 18px !important;
            border-radius: 16px !important;
            background: linear-gradient(170deg, rgba(22, 25, 34, 0.90) 0%, rgba(8, 9, 14, 0.94) 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            box-shadow:
                0 16px 36px -10px rgba(0, 0, 0, 0.88),
                0 3px 0 rgba(18, 20, 28, 0.92),
                inset 0 1px 0 rgba(255, 255, 255, 0.14),
                inset 0 -1px 0 rgba(0, 0, 0, 0.72) !important;
        }
        .brand-icon {
            box-shadow:
                0 6px 16px rgba(0, 0, 0, 0.78),
                0 3px 0 rgba(90, 72, 38, 0.65),
                0 0 22px rgba(232, 198, 122, 0.22),
                inset 0 1px 1px rgba(252, 234, 192, 0.45),
                inset 0 -2px 3px rgba(0, 0, 0, 0.70) !important;
            transform: perspective(400px) translateZ(0);
            transition: transform .22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow .22s ease !important;
        }
        .brand-icon:hover {
            transform: perspective(400px) translateY(-2px) rotateX(6deg) !important;
        }

        /* 3D Sculpted Main Champagne Gold Dock (Flat Matte Surface + Machined Keycap Bevels) */
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] {
            padding: 7px 9px 10px !important;
            box-shadow:
                0 5px 0 #675431,
                0 6px 0 #1C160C,
                0 20px 36px -6px rgba(0, 0, 0, 0.88),
                inset 0 1.5px 0 rgba(255, 248, 224, 0.42),
                inset 0 -2px 0 rgba(82, 65, 34, 0.52) !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
            border-top: 1px solid rgba(255, 248, 226, 0.24) !important;
            border-left: 1px solid rgba(255, 248, 226, 0.14) !important;
            border-right: 1px solid rgba(90, 72, 36, 0.26) !important;
            border-bottom: 1px solid rgba(76, 60, 30, 0.36) !important;
            box-shadow:
                0 3px 0 rgba(92, 74, 38, 0.48),
                inset 0 1px 0 rgba(255, 248, 226, 0.26) !important;
            transition: transform .15s cubic-bezier(0.22, 1, 0.36, 1), background-color .15s ease, box-shadow .15s ease !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:hover,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:hover {
            transform: translateY(-2px) !important;
            box-shadow:
                0 5px 0 rgba(88, 70, 34, 0.62),
                0 8px 14px rgba(0, 0, 0, 0.28),
                inset 0 1.5px 0 rgba(255, 250, 232, 0.46) !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] {
            transform: translateY(-2px) !important;
            border-top: 1.5px solid #F3E5BF !important;
            border-bottom: 1px solid #6D5832 !important;
            box-shadow:
                0 4px 0 #6A5630,
                0 5px 0 rgba(42, 33, 18, 0.55),
                0 10px 18px rgba(0, 0, 0, 0.38),
                inset 0 2px 0 rgba(255, 252, 240, 0.72),
                inset 0 -1.5px 0 rgba(105, 86, 48, 0.38) !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:active,
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:active {
            transform: translateY(2px) !important;
            box-shadow: 0 1px 0 #6A5630, inset 0 2px 5px rgba(0, 0, 0, 0.28) !important;
        }

        /* 3D Recessed Sub-Tab Channel & Raised Machined Pills */
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] {
            padding: 6px 8px 8px !important;
            background: rgba(6, 7, 11, 0.96) !important;
            box-shadow:
                inset 0 3px 9px rgba(0, 0, 0, 0.90),
                inset 0 -1px 0 rgba(255, 255, 255, 0.10),
                0 8px 20px rgba(0, 0, 0, 0.62) !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
            border-top: 1px solid rgba(255, 255, 255, 0.10) !important;
            border-bottom: 1px solid rgba(0, 0, 0, 0.70) !important;
            background: linear-gradient(180deg, rgba(26, 30, 42, 0.72) 0%, rgba(12, 14, 20, 0.86) 100%) !important;
            box-shadow:
                0 3px 0 rgba(4, 5, 8, 0.92),
                inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:hover,
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:hover {
            transform: translateY(-1.5px) !important;
            border-top-color: rgba(232, 198, 122, 0.45) !important;
            box-shadow:
                0 4px 0 rgba(4, 5, 8, 0.95),
                0 6px 14px rgba(0, 0, 0, 0.55),
                inset 0 1px 0 rgba(252, 234, 192, 0.22) !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] {
            transform: translateY(-2px) !important;
            border-top: 1.5px solid #ECD8A8 !important;
            border-bottom: 1px solid #624E29 !important;
            box-shadow:
                0 4px 0 #624E29,
                0 5px 0 rgba(12, 10, 6, 0.85),
                0 10px 18px rgba(0, 0, 0, 0.72),
                inset 0 2px 0 rgba(255, 248, 224, 0.62) !important;
        }

        /* 3D Floating Obsidian Cards & KPI Metrics with Perspective Tilt on Hover */
        .bot-card,
        [data-testid="stMetric"],
        .pos-track-card,
        .podium-card,
        .tv-signal-card,
        .quant-ref-card,
        .flow-value,
        .tp-box,
        .suit-wrap,
        .scan-card,
        .studio-symbol,
        .sidebar-health-card,
        .sidebar-note {
            background: linear-gradient(165deg, rgba(22, 25, 34, 0.88) 0%, rgba(7, 8, 12, 0.95) 100%) !important;
            border-top: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-left: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.07) !important;
            border-bottom: 1px solid rgba(0, 0, 0, 0.78) !important;
            box-shadow:
                0 16px 32px -10px rgba(0, 0, 0, 0.90),
                0 4px 0 rgba(16, 18, 26, 0.92),
                inset 0 1px 0 rgba(255, 255, 255, 0.13),
                inset 0 -2px 0 rgba(0, 0, 0, 0.62) !important;
            transition: transform .22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow .22s ease, border-color .22s ease !important;
            will-change: transform;
        }
        .bot-card:hover,
        [data-testid="stMetric"]:hover,
        .pos-track-card:hover,
        .podium-card:hover,
        .tv-signal-card:hover,
        .quant-ref-card:hover,
        .flow-value:hover {
            transform: perspective(900px) translateY(-4px) rotateX(1.6deg) !important;
            border-top-color: rgba(232, 198, 122, 0.52) !important;
            border-left-color: rgba(232, 198, 122, 0.28) !important;
            border-right-color: rgba(232, 198, 122, 0.28) !important;
            box-shadow:
                0 24px 44px -10px rgba(0, 0, 0, 0.96),
                0 6px 0 rgba(28, 24, 16, 0.95),
                0 0 28px rgba(232, 198, 122, 0.14),
                inset 0 1px 0 rgba(252, 234, 192, 0.26) !important;
        }
        .podium-gold {
            background:
                radial-gradient(85% 120% at 0% 0%, rgba(232, 198, 122, 0.20), transparent 62%),
                linear-gradient(165deg, rgba(28, 24, 16, 0.94) 0%, rgba(8, 7, 5, 0.97) 100%) !important;
            border-color: rgba(232, 198, 122, 0.56) !important;
            box-shadow:
                0 20px 44px -10px rgba(0, 0, 0, 0.94),
                0 5px 0 rgba(95, 76, 38, 0.72),
                0 0 36px rgba(232, 198, 122, 0.16),
                inset 0 1px 0 rgba(252, 234, 192, 0.36) !important;
        }

        /* 3D Studio Frames for Charts, DataFrames, IFrames, Expanders & Banners */
        .stPlotlyChart,
        [data-testid="stIFrame"],
        [data-testid="stDataFrame"],
        [data-testid="stExpander"],
        .bot-banner,
        .login-gate-card {
            box-shadow:
                0 24px 54px -12px rgba(0, 0, 0, 0.94),
                0 5px 0 rgba(14, 16, 22, 0.94),
                0 0 42px rgba(232, 198, 122, 0.08),
                inset 0 1px 0 rgba(252, 234, 192, 0.16) !important;
        }
        .empty-state-card {
            background: linear-gradient(180deg, rgba(10, 12, 18, 0.92) 0%, rgba(5, 6, 9, 0.96) 100%) !important;
            box-shadow:
                inset 0 3px 10px rgba(0, 0, 0, 0.78),
                inset 0 -1px 0 rgba(255, 255, 255, 0.07) !important;
        }

        /* 3D Tactile Hardware Push Buttons (Machined Keycap + Visible 3D Base Skirt) */
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button,
        [data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(180deg, #2A3246 0%, #171C2A 54%, #0E121C 100%) !important;
            border-top: 1.5px solid rgba(255, 255, 255, 0.28) !important;
            border-left: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.10) !important;
            border-bottom: 1px solid #040508 !important;
            box-shadow:
                0 5px 0 #1B2232,
                0 6px 0 #040507,
                0 14px 24px -4px rgba(0, 0, 0, 0.90),
                inset 0 1.5px 0 rgba(255, 255, 255, 0.22),
                inset 0 -2px 0 rgba(0, 0, 0, 0.62) !important;
            transform: translateY(0);
            transition: transform .14s cubic-bezier(0.22, 1, 0.36, 1), box-shadow .14s ease, border-color .16s ease !important;
        }
        [data-testid="stButton"] > button:hover,
        [data-testid="stDownloadButton"] > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(180deg, #323B52 0%, #1C2232 54%, #111521 100%) !important;
            border-top-color: rgba(252, 234, 192, 0.65) !important;
            border-left-color: rgba(232, 198, 122, 0.38) !important;
            border-right-color: rgba(232, 198, 122, 0.38) !important;
            transform: translateY(-2px) !important;
            box-shadow:
                0 7px 0 #242D42,
                0 8px 0 #040507,
                0 18px 30px -4px rgba(0, 0, 0, 0.94),
                0 0 26px rgba(232, 198, 122, 0.22),
                inset 0 2px 0 rgba(252, 234, 192, 0.36),
                inset 0 -2px 0 rgba(0, 0, 0, 0.65) !important;
        }
        [data-testid="stButton"] > button:active,
        [data-testid="stDownloadButton"] > button:active,
        [data-testid="stFormSubmitButton"] > button:active {
            transform: translateY(3px) !important;
            box-shadow:
                0 1px 0 #1B2232,
                0 2px 0 #040507,
                0 4px 10px rgba(0, 0, 0, 0.80),
                inset 0 2px 6px rgba(0, 0, 0, 0.58) !important;
        }
        [data-testid="stButton"] > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background: #BE9F66 !important;
            background-image: none !important;
            border-top: 1.5px solid #F3E4BC !important;
            border-left: 1px solid #DFC896 !important;
            border-right: 1px solid #8E7546 !important;
            border-bottom: 1px solid #5B4927 !important;
            box-shadow:
                0 5px 0 #6C5730,
                0 6px 0 #20190C,
                0 14px 26px -4px rgba(0, 0, 0, 0.90),
                inset 0 2px 0 rgba(255, 250, 232, 0.68),
                inset 0 -2px 0 rgba(108, 86, 44, 0.45) !important;
            transform: translateY(0) !important;
        }
        [data-testid="stButton"] > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            background: #CCB17A !important;
            border-top-color: #FFF5D8 !important;
            transform: translateY(-2px) !important;
            box-shadow:
                0 7px 0 #6C5730,
                0 8px 0 #20190C,
                0 18px 32px -4px rgba(0, 0, 0, 0.94),
                0 0 24px rgba(232, 198, 122, 0.24),
                inset 0 2px 0 rgba(255, 252, 240, 0.78),
                inset 0 -2px 0 rgba(108, 86, 44, 0.48) !important;
        }
        [data-testid="stButton"] > button[kind="primary"]:active,
        [data-testid="stFormSubmitButton"] > button[kind="primary"]:active {
            transform: translateY(3px) !important;
            box-shadow:
                0 1px 0 #6C5730,
                0 2px 0 #20190C,
                0 4px 10px rgba(0, 0, 0, 0.76),
                inset 0 2px 6px rgba(72, 56, 24, 0.48) !important;
        }

        /* 3D Embossed Pills, Segmented Controls, Radio Switches, Link Buttons & Recessed Inputs */
        .soft-pill,
        .sess-pill,
        .fng-pill,
        .pill-chip,
        .ret-pill {
            box-shadow:
                0 3px 0 rgba(5, 6, 10, 0.82),
                0 6px 12px rgba(0, 0, 0, 0.65),
                inset 0 1px 0 rgba(255, 255, 255, 0.18),
                inset 0 -1px 0 rgba(0, 0, 0, 0.62) !important;
        }
        [data-testid="stButtonGroup"] button {
            background: linear-gradient(180deg, #252C3E 0%, #141925 100%) !important;
            border-top: 1.5px solid rgba(255, 255, 255, 0.22) !important;
            border-bottom: 1px solid #040508 !important;
            box-shadow:
                0 4px 0 #181E2C,
                0 5px 0 #040507,
                0 10px 18px -4px rgba(0, 0, 0, 0.78),
                inset 0 1.5px 0 rgba(255, 255, 255, 0.18) !important;
            transition: transform .14s cubic-bezier(0.22, 1, 0.36, 1), box-shadow .14s ease, background-color .15s ease !important;
        }
        [data-testid="stButtonGroup"] button:hover {
            transform: translateY(-2px) !important;
            box-shadow:
                0 6px 0 #20283A,
                0 12px 20px -4px rgba(0, 0, 0, 0.85),
                inset 0 1.5px 0 rgba(252, 234, 192, 0.30) !important;
        }
        [data-testid="stButtonGroup"] button:active {
            transform: translateY(2px) !important;
            box-shadow: 0 1px 0 #181E2C, inset 0 2px 4px rgba(0, 0, 0, 0.50) !important;
        }
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
            background: #BE9F66 !important;
            background-image: none !important;
            border-top: 1.5px solid #F3E4BC !important;
            border-bottom: 1px solid #604D29 !important;
            transform: translateY(-1.5px) !important;
            box-shadow:
                0 4px 0 #6C5730,
                0 5px 0 #1D170B,
                0 10px 18px rgba(0, 0, 0, 0.72),
                inset 0 2px 0 rgba(255, 250, 232, 0.64) !important;
        }
        .scan-card a {
            border-top: 1.5px solid #FFF4D2 !important;
            border-bottom: 1px solid #6A5630 !important;
            box-shadow:
                0 4px 0 #705C36,
                0 10px 18px -4px rgba(0, 0, 0, 0.80),
                inset 0 1.5px 0 rgba(255, 252, 240, 0.65) !important;
            transition: transform .14s ease, box-shadow .14s ease !important;
        }
        .scan-card a:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 0 #705C36, 0 14px 24px -4px rgba(0, 0, 0, 0.88) !important;
        }
        .scan-card a:active {
            transform: translateY(2px) !important;
            box-shadow: 0 1px 0 #705C36 !important;
        }
        input, textarea,
        [data-baseweb="input"],
        [data-baseweb="select"] > div {
            box-shadow:
                inset 0 2px 6px rgba(0, 0, 0, 0.78),
                0 1px 0 rgba(255, 255, 255, 0.06) !important;
        }
        .suit-track,
        .pos-range-bar,
        .breadth-tug,
        .fng-track,
        .bot-card-bar {
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.80), 0 1px 0 rgba(255, 255, 255, 0.06) !important;
        }
        .suit-pin,
        .pos-cur-pin {
            box-shadow:
                0 3px 8px rgba(0, 0, 0, 0.85),
                0 0 12px rgba(252, 234, 192, 0.75),
                inset 0 2px 3px rgba(255, 255, 255, 0.90) !important;
        }
        .sess-dot-on {
            box-shadow: 0 0 10px #10B981, inset 0 1px 1px rgba(255, 255, 255, 0.85) !important;
        }

        /* =====================================================================
           CRISP BLACK OUTER BEZEL FRAME (Black Outer Rim Around Colored Edges)
           ===================================================================== */
        /* 1. Major Cards, KPI Tiles & Studio Frames: Pure Black Outer Border + Inner Accent Rim */
        .eldo-bar,
        .bot-card,
        [data-testid="stMetric"],
        .pos-track-card,
        .podium-card,
        .tv-signal-card,
        .quant-ref-card,
        .flow-value,
        .tp-box,
        .suit-wrap,
        .scan-card,
        .studio-symbol,
        .sidebar-health-card,
        .sidebar-note,
        .bot-banner,
        .login-gate-card,
        .stPlotlyChart,
        [data-testid="stDataFrame"],
        [data-testid="stIFrame"],
        [data-testid="stExpander"] {
            border: 2px solid #000000 !important;
            outline: 1px solid #000000 !important;
            box-shadow:
                0 0 0 1px #000000,
                0 18px 36px -10px rgba(0, 0, 0, 0.94),
                0 5px 0 #000000,
                inset 0 0 0 1px rgba(232, 198, 122, 0.28),
                inset 0 1.5px 0 rgba(255, 255, 255, 0.16),
                inset 0 -2px 0 rgba(0, 0, 0, 0.72) !important;
        }
        .podium-gold,
        .stPlotlyChart,
        [data-testid="stIFrame"] {
            box-shadow:
                0 0 0 1.5px #000000,
                0 22px 48px -10px rgba(0, 0, 0, 0.96),
                0 5px 0 #000000,
                inset 0 0 0 1.5px rgba(232, 198, 122, 0.50),
                inset 0 2px 0 rgba(252, 234, 192, 0.30) !important;
        }
        .bot-card:hover,
        [data-testid="stMetric"]:hover,
        .pos-track-card:hover,
        .podium-card:hover,
        .tv-signal-card:hover,
        .quant-ref-card:hover,
        .flow-value:hover {
            border: 2px solid #000000 !important;
            outline: 1px solid #000000 !important;
            box-shadow:
                0 0 0 1.5px #000000,
                0 26px 46px -10px rgba(0, 0, 0, 0.98),
                0 6px 0 #000000,
                0 0 26px rgba(232, 198, 122, 0.16),
                inset 0 0 0 1.5px rgba(232, 198, 122, 0.62),
                inset 0 2px 0 rgba(252, 234, 192, 0.34) !important;
        }

        /* 2. Champagne Gold Dock, Tab Keycaps, Sub-Tab Active Pill & Primary CTA: Black Outer Outline */
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] {
            border: 2px solid #000000 !important;
            box-shadow:
                0 0 0 1px #000000,
                0 5px 0 #000000,
                0 20px 36px -6px rgba(0, 0, 0, 0.92),
                inset 0 1.5px 0 rgba(255, 248, 224, 0.42),
                inset 0 -3px 0 #675431 !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
            border: 1.5px solid #000000 !important;
            box-shadow:
                0 3px 0 #000000,
                inset 0 1px 0 rgba(255, 248, 226, 0.28),
                inset 0 -2px 0 rgba(88, 70, 36, 0.45) !important;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] {
            border: 2px solid #000000 !important;
            box-shadow:
                0 4px 0 #000000,
                0 10px 18px rgba(0, 0, 0, 0.48),
                inset 0 2px 0 rgba(255, 252, 240, 0.72),
                inset 0 -2px 0 #7B653A !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] {
            border: 2px solid #000000 !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
            border: 1.5px solid #000000 !important;
        }
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"][aria-selected="true"],
        div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"][aria-selected="true"] {
            border: 2px solid #000000 !important;
            box-shadow:
                0 4px 0 #000000,
                0 10px 18px rgba(0, 0, 0, 0.74),
                inset 0 2px 0 rgba(255, 248, 224, 0.62),
                inset 0 -2px 0 #624E29 !important;
        }
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button,
        [data-testid="stFormSubmitButton"] > button,
        [data-testid="stButtonGroup"] button {
            border: 2px solid #000000 !important;
            box-shadow:
                0 5px 0 #000000,
                0 14px 24px -4px rgba(0, 0, 0, 0.92),
                inset 0 0 0 1px rgba(255, 255, 255, 0.14),
                inset 0 1.5px 0 rgba(255, 255, 255, 0.24),
                inset 0 -2px 0 rgba(0, 0, 0, 0.72) !important;
        }
        [data-testid="stButton"] > button:hover,
        [data-testid="stDownloadButton"] > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover,
        [data-testid="stButtonGroup"] button:hover {
            border: 2px solid #000000 !important;
            box-shadow:
                0 7px 0 #000000,
                0 18px 30px -4px rgba(0, 0, 0, 0.95),
                inset 0 0 0 1px rgba(232, 198, 122, 0.58),
                inset 0 2px 0 rgba(252, 234, 192, 0.38) !important;
        }
        [data-testid="stButton"] > button:active,
        [data-testid="stDownloadButton"] > button:active,
        [data-testid="stFormSubmitButton"] > button:active,
        [data-testid="stButtonGroup"] button:active {
            border: 2px solid #000000 !important;
            box-shadow:
                0 1px 0 #000000,
                0 4px 10px rgba(0, 0, 0, 0.80),
                inset 0 2px 6px rgba(0, 0, 0, 0.58) !important;
        }
        [data-testid="stButton"] > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button[kind="primary"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
        .scan-card a {
            border: 2px solid #000000 !important;
            box-shadow:
                0 5px 0 #000000,
                0 14px 26px -4px rgba(0, 0, 0, 0.92),
                inset 0 2px 0 rgba(255, 250, 232, 0.68),
                inset 0 -3px 0 #6C5730 !important;
        }
        [data-testid="stButton"] > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
        .scan-card a:hover {
            border: 2px solid #000000 !important;
            box-shadow:
                0 7px 0 #000000,
                0 18px 30px -4px rgba(0, 0, 0, 0.95),
                inset 0 2px 0 rgba(255, 252, 240, 0.78),
                inset 0 -3px 0 #6C5730 !important;
        }

        /* 3. Colored Status Pills & Badges: Crisp Black Outer Outline Around Color Rim */
        .soft-pill,
        .sess-pill,
        .fng-pill,
        .pill-chip,
        .ret-pill,
        .tv-badge,
        .tp-badge {
            outline: 1.5px solid #000000 !important;
            box-shadow:
                0 0 0 1.5px #000000,
                0 3px 0 #000000,
                0 6px 12px rgba(0, 0, 0, 0.72),
                inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
        }
        button:focus-visible,
        [role="tab"]:focus-visible,
        input:focus-visible {
            outline: 2px solid #E8C67A !important;
            outline-offset: 2px !important;
        }
        /* =====================================================================
           RESPONSIVE MOBILE & TABLET FRAME SYSTEM (Phone 360px+ · Tablet 1024px)
           ===================================================================== */
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            overflow-x: clip !important;
            max-width: 100vw !important;
        }
        .tri-meta {
            gap: 6px 12px !important;
            flex-wrap: wrap !important;
        }
        [data-testid="stButtonGroup"],
        [data-testid="stButtonGroup"] > div,
        [data-testid="stButtonGroup"] [role="group"] {
            flex-wrap: wrap !important;
            max-width: 100% !important;
        }

        /* Tablet & Narrow Laptop (<= 1180px): 2-Row Balanced Main Tab Keycap Grid */
        @media (max-width: 1180px) {
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] {
                display: flex !important;
                flex-wrap: wrap !important;
                overflow-x: visible !important;
                gap: 6px !important;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
                flex: 1 1 calc(25% - 6px) !important;
                min-width: 120px !important;
                white-space: nowrap !important;
            }
            /* Hide BaseWeb/Streamlit horizontal scroll-arrow overlays when tabs wrap cleanly */
            div[data-testid="stTabs"] button[aria-label*="scroll" i],
            div[data-testid="stTabs"] button[aria-label*="Scroll" i],
            div[data-testid="stTabs"] [data-baseweb="tab-list"] ~ button {
                display: none !important;
            }
        }

        /* Smartphone Frame (<= 768px): Pixel-Exact Symmetric Native Layout */
        @media (max-width: 768px) {
            [data-testid="stAppViewContainer"] > section.main,
            [data-testid="stMain"] {
                width: 100% !important;
                max-width: 100vw !important;
                padding-inline: 0 !important;
                margin-inline: 0 !important;
            }
            [data-testid="stMainBlockContainer"] {
                width: 100% !important;
                max-width: 100% !important;
                margin-inline: auto !important;
                padding: 2.35rem 12px calc(2.2rem + env(safe-area-inset-bottom, 0px)) !important;
                box-sizing: border-box !important;
            }
            [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"],
            [data-testid="stMainBlockContainer"] [data-testid="stElementContainer"],
            [data-testid="stMainBlockContainer"] [data-testid="stColumn"] {
                box-sizing: border-box !important;
                max-width: 100% !important;
                margin-inline: 0 !important;
            }
            [data-testid="stExpandSidebarButton"],
            [data-testid="collapsedControl"] {
                background: rgba(12, 14, 22, 0.88) !important;
                backdrop-filter: blur(10px) !important;
                border: 1px solid rgba(232, 198, 122, 0.34) !important;
                border-radius: 10px !important;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.72) !important;
            }
            .live-ticker-bar {
                width: 100% !important;
                box-sizing: border-box !important;
                height: 32px !important;
                padding: 0 10px !important;
                margin: 0 auto 8px !important;
            }
            .tk-item { font-size: .66rem !important; gap: 5px !important; }
            .eldo-bar {
                width: 100% !important;
                box-sizing: border-box !important;
                padding: 10px 12px !important;
                gap: 8px !important;
                margin: 0 auto 10px !important;
                border-radius: 14px !important;
                justify-content: center !important;
            }
            .eldo-bar-left {
                width: 100% !important;
                justify-content: center !important;
            }
            .brand-icon { width: 32px !important; height: 32px !important; font-size: 1.02rem !important; }
            .eldo-brand-text { font-size: .66rem !important; letter-spacing: .18em !important; }
            .eldo-brand-sub { font-size: .64rem !important; }
            .nav-right {
                gap: 5px !important;
                width: 100% !important;
                justify-content: center !important;
            }
            .sess-pill, .fng-pill { padding: 4px 9px !important; font-size: .62rem !important; }
            .eldo-hero { padding: 0 4px 8px !important; text-align: center !important; }
            .eldo-hero-title {
                font-size: clamp(1.55rem, 7.2vw, 2.1rem) !important;
                letter-spacing: .05em !important;
            }
            .eldo-hero-index {
                margin-top: 6px !important;
                gap: 6px !important;
                font-size: .56rem !important;
                letter-spacing: .15em !important;
                justify-content: center !important;
            }

            /* 3-Bot Stage Cards Compact Symmetric Mobile Frame */
            .bot-cards-grid {
                grid-template-columns: 1fr !important;
                gap: 10px !important;
                width: 100% !important;
                margin: 0 auto 12px !important;
            }
            .bot-card {
                width: 100% !important;
                box-sizing: border-box !important;
                padding: 12px 14px 11px !important;
                border-radius: 14px !important;
            }
            .bot-card-amount { font-size: 1.18rem !important; }
            .tri-meta { margin-top: 8px !important; padding-top: 7px !important; gap: 4px 10px !important; }
            .tri-serif { font-size: 1.02rem !important; }
            .tri-tag { font-size: .58rem !important; letter-spacing: .08em !important; }

            /* Main 7-Tab Champagne Gold Dock: Exact Symmetric 3 + 3 + 1 CSS Grid (0 Clipping, 0 Arrows) */
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] {
                display: grid !important;
                grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
                overflow-x: visible !important;
                width: 100% !important;
                box-sizing: border-box !important;
                gap: 6px !important;
                padding: 7px 7px 9px !important;
                margin: 0 auto 12px !important;
                border-radius: 14px !important;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
                width: 100% !important;
                min-width: 0 !important;
                flex: none !important;
                height: 38px !important;
                padding: 0 5px !important;
                margin: 0 !important;
                border-radius: 9px !important;
                box-sizing: border-box !important;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"]:nth-child(7),
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"]:nth-child(7),
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] > button:nth-of-type(7) {
                grid-column: 1 / -1 !important;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [role="tab"] *,
            div[data-testid="stMainBlockContainer"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] * {
                font-size: .72rem !important;
                white-space: nowrap !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
            }

            /* Sub-Tab Rail: Exact 3-Column Equal Grid (33.33% / 33.33% / 33.33%) */
            div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] {
                display: grid !important;
                grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
                width: 100% !important;
                box-sizing: border-box !important;
                gap: 5px !important;
                padding: 5px 6px 8px !important;
                margin: 0 auto 10px !important;
                border-radius: 13px !important;
            }
            div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"],
            div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] {
                width: 100% !important;
                min-width: 0 !important;
                grid-column: auto !important;
                height: 34px !important;
                padding: 0 4px !important;
                border-radius: 10px !important;
            }
            div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [role="tab"] *,
            div[data-testid="stMainBlockContainer"] [role="tabpanel"] div[data-testid="stTabs"] [role="tablist"] [data-baseweb="tab"] * {
                font-size: .68rem !important;
                overflow: hidden !important;
                text-overflow: ellipsis !important;
                white-space: nowrap !important;
            }

            /* Exact Left-Right Symmetric CSS Grid for Columns, 2x2 KPIs, and Action Button Pairs */
            .tv-signal-grid, .scan-card-grid, .podium-grid, .pos-track-grid {
                grid-template-columns: 1fr !important;
                gap: 9px !important;
                width: 100% !important;
            }
            [data-testid="stHorizontalBlock"] {
                display: grid !important;
                grid-template-columns: 1fr !important;
                gap: 8px !important;
                width: 100% !important;
                margin-inline: 0 !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 0 !important;
                flex: none !important;
                padding-inline: 0 !important;
            }
            /* 4-KPI Row -> Exact Symmetric 2x2 Grid (0.0px Edge Error) */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4)):has([data-testid="stMetric"]) {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 8px !important;
            }
            /* Bot Header Row: Full-Width Title + Exact 50% / 50% Action Buttons */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3):last-child):has(.bot-header-clean) {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 8px !important;
            }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3):last-child):has(.bot-header-clean) > [data-testid="stColumn"]:first-child {
                grid-column: 1 / -1 !important;
            }
            /* Pure 2-Column Button Pairs Stay Side-by-Side (Exclude Chart/Table/Watchlist 2-Col Splits) */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(2):last-child):has([data-testid="stButton"]):not(:has(.stPlotlyChart)):not(:has([data-testid="stIFrame"])):not(:has([data-testid="stDataFrame"])):not(:has([data-testid="stExpander"])):not(:has([data-testid="stButtonGroup"])):not(:has(.dock-heading)) {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 8px !important;
            }

            /* Compact Symmetric Mobile Metrics, Headers, Overlay Pills & Touch Inputs */
            [data-testid="stMetric"] {
                width: 100% !important;
                box-sizing: border-box !important;
                padding: 11px 12px !important;
                border-radius: 13px !important;
            }
            [data-testid="stMetricLabel"] p { font-size: .64rem !important; }
            [data-testid="stMetricValue"] { font-size: 1.06rem !important; }
            .bot-header-clean { width: 100% !important; box-sizing: border-box !important; }
            .bot-header-title { font-size: 1.04rem !important; }
            .bot-header-sub { font-size: .74rem !important; line-height: 1.45 !important; }
            .soft-pill { padding: 2px 8px !important; font-size: .63rem !important; }
            .suit-drivers { margin-left: 0 !important; width: 100% !important; }

            /* Overlay & Segmented Button Groups Wrap Symmetrically Inside Viewport */
            [data-testid="stButtonGroup"],
            [data-testid="stButtonGroup"] > div,
            [data-testid="stButtonGroup"] [role="group"] {
                display: flex !important;
                flex-wrap: wrap !important;
                justify-content: flex-start !important;
                gap: 6px !important;
                width: 100% !important;
                max-width: 100% !important;
            }
            [data-testid="stButtonGroup"] button {
                flex: 1 1 auto !important;
                justify-content: center !important;
                text-align: center !important;
                padding: 5px 10px !important;
                font-size: .71rem !important;
                min-height: 34px !important;
                white-space: nowrap !important;
            }
            [data-testid="stButton"] > button,
            [data-testid="stDownloadButton"] > button,
            [data-testid="stFormSubmitButton"] > button {
                width: 100% !important;
                justify-content: center !important;
                text-align: center !important;
                min-height: 42px !important;
                margin-bottom: 4px !important;
                padding: 6px 10px !important;
                font-size: .78rem !important;
                box-sizing: border-box !important;
            }
            /* Prevent iOS Safari Auto-Zoom on Input Tap */
            input, textarea {
                font-size: 16px !important;
            }

            /* Responsive Chart / IFrame / DataFrame Full-Width Centered Symmetry */
            .stPlotlyChart {
                width: 100% !important;
                margin-inline: auto !important;
                box-sizing: border-box !important;
                border-radius: 13px !important;
                touch-action: pan-y !important;
            }
            .stPlotlyChart > div,
            .stPlotlyChart .js-plotly-plot,
            .stPlotlyChart .plot-container {
                width: 100% !important;
                max-height: 54vh !important;
            }
            [data-testid="stIFrame"] {
                width: 100% !important;
                max-width: 100% !important;
                margin-inline: auto !important;
                max-height: 56vh !important;
                border-radius: 12px !important;
                box-sizing: border-box !important;
            }
            [data-testid="stDataFrame"] {
                width: 100% !important;
                max-width: 100% !important;
                margin-inline: auto !important;
                border-radius: 13px !important;
                overflow-x: auto !important;
                -webkit-overflow-scrolling: touch !important;
                box-sizing: border-box !important;
            }
            .eldo-foot {
                margin-top: 20px !important;
                padding: 14px 2px 6px !important;
                font-size: .66rem !important;
                justify-content: center !important;
                text-align: center !important;
            }
            .eldo-foot-right {
                justify-content: center !important;
            }
        }

        /* Touch Devices: Keep Tactile Press-Down, Avoid Sticky Hover Tilt */
        @media (hover: none) {
            .bot-card:hover,
            [data-testid="stMetric"]:hover,
            .pos-track-card:hover,
            .podium-card:hover,
            .tv-signal-card:hover,
            .quant-ref-card:hover,
            .flow-value:hover {
                transform: none !important;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .bot-card:hover,
            [data-testid="stMetric"]:hover,
            .pos-track-card:hover,
            .podium-card:hover,
            .tv-signal-card:hover,
            .quant-ref-card:hover,
            .flow-value:hover,
            [data-testid="stButton"] > button:hover,
            [data-testid="stButton"] > button:active {
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Optional Dashboard Access Password Gate (persistent server-side brute-force lockout)
    required_pw = os.getenv("APP_ACCESS_PASSWORD", "").strip()
    if required_pw and not st.session_state.get("mv_authenticated", False):
        is_locked, rem_sec = check_auth_lockout("dashboard_login")
        st.markdown(
            """
            <div class="login-gate-card">
              <span class="brand-icon" style="margin:0 auto;">M</span>
              <h2>MINHOVIEW Security Gate</h2>
              <p>대시보드 접근 비밀번호를 입력하세요. (5회 실패 시 서버 단위 5~30분 자동 잠금)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, gate_mid, _ = st.columns([1.2, 1.3, 1.2])
        with gate_mid:
            if is_locked:
                st.error(f"🔒 연속 로그인 실패로 서버 단위 보안 잠금 중입니다. ({rem_sec}초 후 재시도 가능)")
            else:
                with st.form("mv_login_form", clear_on_submit=True):
                    pw_input = st.text_input("접속 비밀번호", type="password", placeholder="APP_ACCESS_PASSWORD 입력")
                    submitted = st.form_submit_button("🔓 로그인", type="primary", width="stretch")
                if submitted:
                    if _constant_time_equals(pw_input.strip(), required_pw):
                        reset_auth_failures("dashboard_login")
                        append_security_event("DASHBOARD_LOGIN_SUCCESS", "대시보드 비밀번호 인증 성공")
                        st.session_state["mv_authenticated"] = True
                        st.rerun()
                    else:
                        fail_res = record_auth_failure("dashboard_login")
                        if fail_res["locked"]:
                            st.error(
                                f"🔒 {fail_res['max_attempts']}회 연속 실패하여 {fail_res['remaining_sec'] // 60}분간 로그인이 차단되었습니다."
                            )
                        else:
                            st.error(
                                f"비밀번호가 일치하지 않습니다. ({fail_res['fails']}/{fail_res['max_attempts']})"
                            )
        return

    @st.cache_data(ttl=900, show_spinner=False)
    def _cached_cnn_index() -> tuple[tuple[float, str, str] | None, str | None]:
        try:
            return _fetch_cnn_fear_and_greed(), None
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("CNN Fear & Greed 조회 실패: %s", exc)
            return None, f"{type(exc).__name__}: {exc}"

    @st.cache_data(ttl=900, show_spinner=False)
    def _cached_market_briefing(end_date: str) -> MarketBriefing:
        return fetch_market_briefing(end_date)

    @st.cache_data(ttl=45, show_spinner=False)
    def _cached_realtime_kr_flows() -> RealtimeKRFlows:
        return fetch_realtime_kr_flows()

    @st.cache_data(ttl=60, show_spinner=False)
    def _cached_live_bot_prices(chart_exchange: str, tickers_key: tuple[str, ...]) -> dict[str, LiveQuote]:
        return fetch_live_bot_prices(chart_exchange, list(tickers_key))

    @st.cache_data(ttl=60, show_spinner=False)
    def _cached_all_bot_live_prices(
        kr_tickers: tuple[str, ...],
        us_tickers: tuple[str, ...],
        coin_tickers: tuple[str, ...],
    ) -> tuple[dict[str, LiveQuote], dict[str, LiveQuote], dict[str, LiveQuote]]:
        """Fetch live quotes for KR, US, and Coin holdings concurrently."""
        from concurrent.futures import ThreadPoolExecutor

        jobs: dict[str, tuple[str, list[str]]] = {}
        if kr_tickers:
            jobs["KRX"] = ("KRX", list(kr_tickers))
        if us_tickers:
            jobs["US"] = ("US", list(us_tickers))
        if coin_tickers:
            jobs["UPBIT"] = ("UPBIT", list(coin_tickers))
        if not jobs:
            return {}, {}, {}
        results: dict[str, dict[str, LiveQuote]] = {"KRX": {}, "US": {}, "UPBIT": {}}
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futs = {
                key: pool.submit(fetch_live_bot_prices, exch, tks)
                for key, (exch, tks) in jobs.items()
            }
            for key, fut in futs.items():
                try:
                    results[key] = fut.result()
                except Exception as exc:
                    LOGGER.warning("%s 실시간 보유 시세 병렬 조회 실패: %s", key, exc)
        return results["KRX"], results["US"], results["UPBIT"]

    @st.cache_data(ttl=120, show_spinner=False)
    def _cached_ticker_ribbon() -> list[Any]:
        return fetch_live_ticker_ribbon()

    @st.cache_data(ttl=120, show_spinner=False)
    def _cached_header_market_bundle() -> tuple[list[Any], tuple[float, str, str] | None]:
        """Fetch top ticker ribbon and CNN Fear & Greed concurrently to cut cold-start latency."""
        from concurrent.futures import ThreadPoolExecutor

        def _safe_ribbon() -> list[Any]:
            try:
                return fetch_live_ticker_ribbon()
            except Exception as exc:
                LOGGER.warning("상단 티커 리본 조회 실패: %s", exc)
                return []

        def _safe_cnn() -> tuple[float, str, str] | None:
            try:
                return _fetch_cnn_fear_and_greed()
            except Exception as exc:
                LOGGER.warning("CNN Fear & Greed 조회 실패: %s", exc)
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ribbon = pool.submit(_safe_ribbon)
            f_cnn = pool.submit(_safe_cnn)
            return f_ribbon.result(), f_cnn.result()

    @st.cache_data(ttl=300, show_spinner=False)
    def _cached_sector_heatmap(market_code: str) -> pd.DataFrame:
        return fetch_sector_heatmap_data(market_code)

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_rate_spread() -> tuple[RateSpread | None, str | None]:
        try:
            return fetch_rate_spread(), None
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("FRED 한-미 금리 데이터 조회 실패: %s", exc)
            return None, str(exc)

    if "recent_business_day" not in st.session_state:
        st.session_state["recent_business_day"] = _recent_weekday_fallback()
    if "scan_date_input" not in st.session_state:
        st.session_state["scan_date_input"] = st.session_state["recent_business_day"]

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <span class="brand-icon">M</span>
                <div>
                    <div class="brand-name">MinhoView</div>
                    <div class="brand-caption">TradingView &amp; 3-Bot Studio</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        exec_sb = get_execution_status()
        quota_sb = get_gemini_quota_status()
        rt_sb = load_realtime_status()
        sb_lock_txt = "🔒 비밀번호 ON" if os.getenv("APP_ACCESS_PASSWORD", "").strip() else "⚠️ 공개 접속"
        sb_live_txt = "🚨 킬스위치" if exec_sb["kill_switch"] else ("🟢 LIVE ON" if exec_sb["live_trading"] else "🔒 DRY RUN")
        sb_ws_txt = f"🟢 {rt_sb.get('watched_count', 0)}종목" if rt_sb.get("is_live") else "⏸️ 대기"
        st.markdown(
            f'<div class="sidebar-health-card">'
            f'  <div class="sidebar-health-row"><span>실주문 모드</span><strong>{html.escape(sb_live_txt)}</strong></div>'
            f'  <div class="sidebar-health-row"><span>코인 1초 데몬</span><strong>{html.escape(sb_ws_txt)}</strong></div>'
            f'  <div class="sidebar-health-row"><span>Gemini 일일 한도</span><strong>{quota_sb["daily_remaining"]}/{quota_sb["daily_limit"]} 잔여</strong></div>'
            f'  <div class="sidebar-health-row"><span>보안 상태</span><strong>{html.escape(sb_lock_txt)}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        admin_pin_env = os.getenv("APP_ADMIN_PIN", "").strip()
        if admin_pin_env:
            if _is_admin_unlocked(st):
                if st.button("🔒 관리자 PIN 다시 잠금", width="stretch", key="sb_admin_lock_btn"):
                    st.session_state["mv_admin_unlocked"] = False
                    st.rerun()
            else:
                pin_locked, pin_rem = check_auth_lockout("admin_pin")
                if pin_locked:
                    st.error(f"🔒 PIN 연속 실패 잠금 중 ({pin_rem}초 남음)")
                else:
                    with st.form("sb_admin_pin_form", clear_on_submit=True):
                        pin_in = st.text_input("관리자 PIN 해제", type="password", placeholder="APP_ADMIN_PIN")
                        if st.form_submit_button("🔓 PIN 해제", width="stretch"):
                            if _constant_time_equals(pin_in.strip(), admin_pin_env):
                                reset_auth_failures("admin_pin")
                                append_security_event("ADMIN_PIN_UNLOCKED", "관리자 PIN 잠금 해제 성공")
                                st.session_state["mv_admin_unlocked"] = True
                                st.rerun()
                            else:
                                pin_fail = record_auth_failure("admin_pin")
                                if pin_fail["locked"]:
                                    st.error(f"🔒 PIN {pin_fail['max_attempts']}회 실패 — {pin_fail['remaining_sec'] // 60}분간 차단")
                                else:
                                    st.error(f"관리자 PIN 불일치 ({pin_fail['fails']}/{pin_fail['max_attempts']})")
        if required_pw:
            if st.button("🚪 로그아웃", width="stretch", key="sb_logout_btn"):
                st.session_state["mv_authenticated"] = False
                st.session_state["mv_admin_unlocked"] = False
                st.rerun()

        st.markdown("### KRX 스캐너 필터")
        if st.button("KRX 최근 영업일 확인", width="stretch"):
            try:
                latest = datetime.strptime(get_recent_business_day(), "%Y%m%d").date()
                st.session_state["recent_business_day"] = latest
                st.session_state["scan_date_input"] = latest
            except Exception as exc:
                LOGGER.warning("KRX 최근 영업일 조회 실패: %s", exc)
                st.error(f"최근 영업일을 가져오지 못했습니다: {exc}")
        with st.expander("세부 스캔 조건", expanded=True):
            scan_date = st.date_input("기준일", key="scan_date_input", max_value=date.today())
            min_market_cap_eok = st.number_input("최소 시가총액 (억원)", 0, 1_000_000, 3_000, 100)
            min_trade_value_eok = st.number_input("최소 거래대금 (억원)", 0, 100_000, 100, 10)
            supply_days = st.slider("수급 집계일 (거래일)", 1, 20, 3)
            rsi_pullback_max = st.slider("RSI 눌림 기준", 0, 100, 45)
        st.markdown(
            """
            <div class="sidebar-note">
                <strong>안내</strong><br>
                실시간 TradingView 차트와 한국·미국·코인 3개 모의투자 봇을 한 화면에서 직관적으로 관리합니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 1. Zero-iframe Native Live Market Ticker Ribbon + CNN Fear & Greed (Concurrent Cache)
    ribbon_items, cnn_reading = _cached_header_market_bundle()
    if ribbon_items:
        item_spans = []
        for tk in ribbon_items:
            if tk.change_pct is None:
                chg_html = ""
            else:
                cls = "tk-up" if tk.change_pct > 0 else ("tk-down" if tk.change_pct < 0 else "tk-flat")
                chg_html = f'<span class="{cls}">{tk.change_pct:+.2f}%</span>'
            item_spans.append(
                f'<span class="tk-item">'
                f'<span class="tk-label">{html.escape(tk.label)}</span>'
                f'<span class="tk-price">{html.escape(tk.price_text)}</span>'
                f'{chg_html}'
                f'</span>'
            )
        joined_ribbon = "".join(item_spans)
        st.markdown(
            f'<div class="live-ticker-bar"><div class="live-ticker-track">{joined_ribbon}{joined_ribbon}</div></div>',
            unsafe_allow_html=True,
        )

    # 2. ELDO Top Minimal Navigation Bar + Editorial Hero Stage
    if cnn_reading is None:
        cnn_score_text, cnn_rating_text, cnn_meter_width, cnn_cls = "—", "연결 확인", "0%", "tv-flat"
    else:
        cnn_score, cnn_rating, _ = cnn_reading
        cnn_rating_text, rating_bucket = CNN_FEAR_AND_GREED_LABELS[cnn_rating]
        cnn_score_text = f"{cnn_score:.0f}"
        cnn_meter_width = f"{cnn_score:.1f}%"
        cnn_cls = "tv-down" if rating_bucket == "fear" else ("tv-up" if rating_bucket == "greed" else "tv-flat")

    top_exec_st = get_execution_status()
    top_rt_st = load_realtime_status()
    if top_exec_st["kill_switch"]:
        safety_nav_pill = '<span class="sess-pill" style="color:#FB7185;border-color:rgba(244,63,94,0.45);"><span class="sess-dot-off" style="background:#F43F5E;"></span>킬스위치 ON</span>'
    elif top_exec_st["live_trading"]:
        safety_nav_pill = '<span class="sess-pill" style="color:#E8C67A;border-color:rgba(232,198,122,0.5);"><span class="sess-dot-on"></span>LIVE 실주문</span>'
    else:
        safety_nav_pill = '<span class="sess-pill"><span class="sess-dot-on" style="background:#94A3B8;box-shadow:none;"></span>DRY RUN 안전</span>'
    sec_lock_pill = (
        '<span class="sess-pill" style="color:#34D399;border-color:rgba(16,185,129,0.4);">🛡️ 잠금 ON</span>'
        if (os.getenv("APP_ACCESS_PASSWORD", "").strip() or os.getenv("APP_ADMIN_PIN", "").strip())
        else ""
    )

    session_badges_html = "".join(
        f'<span class="sess-pill"><span class="{"sess-dot-on" if is_open else "sess-dot-off"}"></span>{html.escape(lbl)}</span>'
        for lbl, is_open in get_market_session_badges()
    )
    st.markdown(
        f"""
        <div class="eldo-bar">
          <div class="eldo-bar-left">
            <span class="brand-icon">M</span>
            <div>
              <div class="eldo-brand-text">MINHOVIEW</div>
              <div class="eldo-brand-sub">Autonomous AI Trading &amp; Quant Studio</div>
            </div>
          </div>
          <div class="nav-right">
            {session_badges_html}{safety_nav_pill}{sec_lock_pill}
            <span class="fng-pill">
              <span style="color:rgba(255,255,255,0.52);">공포·탐욕</span>
              <strong style="color:#FFFFFF;">{cnn_score_text}</strong>
              <span class="fng-track"><span style="width:{cnn_meter_width};"></span></span>
              <span class="{cnn_cls}">{html.escape(cnn_rating_text)}</span>
            </span>
          </div>
        </div>
        <div class="eldo-hero">
          <div class="eldo-hero-title">MINHOVIEW <em>Terminal</em></div>
          <div class="eldo-hero-index">
            <span>KRX EQUITIES</span><span class="eldo-dot"></span>
            <span>US EQUITIES</span><span class="eldo-dot"></span>
            <span>UPBIT CRYPTO</span><span class="eldo-dot"></span>
            <span>AFML QUANT AI</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. ELDO .tri-card Obsidian Glass 3-Bot Live Portfolio Strip
    kr_raw_acct = _summarize_bot_account(load_account, default_initial=float(INITIAL_CAPITAL), currency="KRW")
    us_raw_acct = _summarize_bot_account(load_us_account, default_initial=float(US_INITIAL_CAPITAL), currency="USD")
    coin_raw_acct = _summarize_bot_account(load_upbit_account, default_initial=float(INITIAL_CAPITAL), currency="KRW")

    kr_live_q, us_live_q, coin_live_q = _cached_all_bot_live_prices(
        kr_raw_acct["holdings_tickers"],
        us_raw_acct["holdings_tickers"],
        coin_raw_acct["holdings_tickers"],
    )

    kr_summary = _summarize_bot_account(load_account, default_initial=float(INITIAL_CAPITAL), currency="KRW", live_quotes=kr_live_q)
    us_summary = _summarize_bot_account(load_us_account, default_initial=float(US_INITIAL_CAPITAL), currency="USD", live_quotes=us_live_q)
    coin_summary = _summarize_bot_account(load_upbit_account, default_initial=float(INITIAL_CAPITAL), currency="KRW", live_quotes=coin_live_q)

    def _sleek_bot_card(label: str, serif_name: str, mono_tag: str, dot_color: str, s: dict[str, Any]) -> str:
        eq = f"${s['equity']:,.2f}" if s["currency"] == "USD" else f"₩{s['equity']:,.0f}"
        pnl_v = float(s["pnl"])
        pnl_str = (
            (f"-${abs(pnl_v):,.2f}" if pnl_v < 0 else f"+${pnl_v:,.2f}")
            if s["currency"] == "USD"
            else f"{pnl_v:+,.0f}원"
        )
        ret = float(s["return_pct"])
        pill_cls = "ret-up" if ret > 0 else ("ret-down" if ret < 0 else "ret-flat")
        live_tag = ' · <span style="color:#34D399;">LIVE</span>' if s.get("is_live") else ""
        inv_pct = float(s.get("invested_ratio", 0.0))
        return (
            f'<div class="bot-card">'
            f'  <div class="bot-card-top">'
            f'    <span class="bot-card-name"><span class="accent-dot" style="background:{dot_color};color:{dot_color};"></span>{html.escape(label)}</span>'
            f'    <span class="bot-card-slots">{s["holdings_count"]}/5 · {html.escape(str(s["last_updated"]))}{live_tag}</span>'
            f"  </div>"
            f'  <div class="bot-card-body">'
            f'    <span class="bot-card-amount">{eq}</span>'
            f'    <span class="ret-pill {pill_cls}">{ret:+.2f}%</span>'
            f"  </div>"
            f'  <div class="bot-card-subrow">'
            f'    <span>평가손익 {html.escape(pnl_str)}</span>'
            f'    <span>투자비중 {inv_pct:.0f}%</span>'
            f'  </div>'
            f'  <div class="bot-card-bar"><span style="width:{inv_pct:.1f}%;background:linear-gradient(90deg,{dot_color},#FCEAC0);"></span></div>'
            f'  <div class="tri-meta">'
            f'    <span class="tri-serif">{html.escape(serif_name)}</span>'
            f'    <span class="tri-tag">{html.escape(mono_tag)}</span>'
            f'  </div>'
            f"</div>"
        )

    coin_ai_short = "Astra 최종심사"
    coin_card_tag = (
        f"@UPBIT · 1초 WS LIVE · {coin_ai_short}"
        if top_rt_st.get("is_live")
        else f"@UPBIT · 1초청산·1m · {coin_ai_short}"
    )
    st.markdown(
        '<div class="bot-cards-grid">'
        + _sleek_bot_card("🇰🇷 한국주식 봇", "Korea Short Swing", "@KRX · 2~5일 단기스윙", "#60A5FA", kr_summary)
        + _sleek_bot_card("🇺🇸 미국주식 봇", "US Mid-Long Swing", "@US · 2~8주 중장기스윙", "#E8C67A", us_summary)
        + _sleek_bot_card("🪙 코인 봇", "Hybrid Scalp", coin_card_tag, "#10B981", coin_summary)
        + "</div>",
        unsafe_allow_html=True,
    )

    # 4. Sleek Primary Workspace Tabs (Lazy On-Demand Loading — Only Active Tab Runs)
    (
        home_tab,
        superchart_tab,
        screener_tab,
        kr_bot_tab,
        us_bot_tab,
        coin_bot_tab,
        market_tab,
        ai_tab,
    ) = st.tabs(
        [
            "📊 통합 홈",
            "📈 차트 · 종목분석",
            "🔍 주식 검색기",
            "🇰🇷 한국주식 봇",
            "🇺🇸 미국주식 봇",
            "🪙 코인 봇",
            "🌍 시장 · 히트맵",
            "🧠 AI · Pine",
        ],
        key="mv_main_tab",
        on_change="rerun",
    )

    with home_tab:
        if home_tab.open:
            st.markdown("## 세 봇 성과 한눈에 보기")
            st.caption("계좌별 통화 기준 누적 성과입니다. 기간과 거래 수가 다르므로 수익률을 단순 합산하지 않습니다.")
            overview_rows = [
                {
                    "시장": "🇰🇷 한국주식",
                    "누적 수익률": kr_summary["return_pct"],
                    "평가손익": _format_money(kr_summary["pnl"], "KRW", signed=True),
                    "완료 거래": kr_summary["closed_count"],
                    "보유": kr_summary["holdings_count"],
                    "전략 주기": "2~5 거래일 스윙",
                },
                {
                    "시장": "🇺🇸 미국주식",
                    "누적 수익률": us_summary["return_pct"],
                    "평가손익": _format_money(us_summary["pnl"], "USD", signed=True),
                    "완료 거래": us_summary["closed_count"],
                    "보유": us_summary["holdings_count"],
                    "전략 주기": "2~8주 스윙",
                },
                {
                    "시장": "🪙 코인",
                    "누적 수익률": coin_summary["return_pct"],
                    "평가손익": _format_money(coin_summary["pnl"], "KRW", signed=True),
                    "완료 거래": coin_summary["closed_count"],
                    "보유": coin_summary["holdings_count"],
                    "전략 주기": "현재 하이브리드 초단타",
                },
            ]
            overview_df = pd.DataFrame(overview_rows)
            st.dataframe(
                overview_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "누적 수익률": st.column_config.NumberColumn(format="%+.2f%%"),
                    "완료 거래": st.column_config.NumberColumn(format="%d건"),
                    "보유": st.column_config.NumberColumn(format="%d종목"),
                },
            )

            st.markdown("### 🛡️ 주문 모드 · 계좌 연결")
            exec_now = get_execution_status()
            if exec_now["kill_switch"]:
                mode_label, mode_detail = "킬스위치 정지", "모든 주문 요청 차단"
            elif not exec_now["live_trading"]:
                mode_label, mode_detail = "DRY RUN · 실주문 차단", "LIVE_TRADING=false"
            else:
                mode_label, mode_detail = "실주문 허용 스위치 ON", "계좌·브로커 설정에 따라 주문"
            gpt_api_configured = bool(os.getenv("OPENAI_API_KEY", "").strip())
            gpt_model_now = os.getenv("GPT_SHADOW_MODEL", "gpt-6.3-astra")
            gpt_quota_now = get_gpt_quota_status()
            mode_cols = st.columns(4)
            mode_cols[0].metric("전역 주문 상태", mode_label, mode_detail)
            broker_name = exec_now.get("stock_broker", "미설정")
            broker_ok = bool(exec_now.get("stock_broker_configured"))
            broker_paper = bool(exec_now.get("stock_broker_is_paper"))
            mode_cols[1].metric("주식 브로커 자격", f"{broker_name} · {'설정됨' if broker_ok else '키 미설정'}", ("모의계좌" if broker_paper else "실계좌 자격") + (" · 실주문 OFF" if not exec_now["live_trading"] else " · 주문 스위치 ON"))
            mode_cols[2].metric("Upbit 자격", "설정됨" if exec_now.get("upbit_configured") else "키 미설정", "실주문 OFF" if not exec_now["live_trading"] else "주문 스위치 ON")
            mode_cols[3].metric(
                "GPT Astra · 오늘 API 사용",
                f"{gpt_quota_now['daily_used']}/{gpt_quota_now['daily_limit']}회" if gpt_api_configured else "키 미설정",
                f"잔여 {gpt_quota_now['daily_remaining']}회 · {gpt_model_now}",
            )

            st.markdown("### 🧠 GPT Astra 주문 결정 기록")
            bot_sources = [("🇰🇷 한국주식", load_account), ("🇺🇸 미국주식", load_us_account), ("🪙 코인", load_upbit_account)]
            recent_rows: list[dict[str, Any]] = []
            feedback_accounts: list[tuple[str, dict[str, Any]]] = []
            for bot_label, account_loader in bot_sources:
                try:
                    account_data = account_loader()
                    decisions = account_data.get("ai_decisions", [])
                    feedback_accounts.append((bot_label, account_data))
                except Exception as exc:
                    LOGGER.warning("AI 비교 데이터 로드 실패(%s): %s", bot_label, exc)
                    decisions = []
                for decision in decisions[-50:]:
                    advisory = decision.get("gemini_advisory") or {}
                    recent_rows.append({
                        "시각": decision.get("timestamp", ""), "봇": bot_label,
                        "주문": "매도" if decision.get("action") == "SELL" else "매수",
                        "종목": decision.get("name") or decision.get("ticker") or decision.get("symbol", ""),
                        "Astra 최종판정": "승인" if decision.get("approved") else "보류",
                        "Astra 점수": decision.get("score", "—"),
                        "Gemini 자문": ("승인" if advisory.get("approved") else "보류") if advisory.get("status") == "ok" else str(advisory.get("status", "기록 없음")),
                        "최종 모델": decision.get("model", ""),
                        "Astra 근거": decision.get("reason", ""),
                    })
            if recent_rows:
                st.dataframe(pd.DataFrame(recent_rows).sort_values("시각", ascending=False), hide_index=True, width="stretch")
            else:
                st.caption("GPT Astra 최종 판정 기록이 아직 없습니다.")
            realized_feedback = summarize_gpt_shadow_outcomes(feedback_accounts)
            if realized_feedback:
                st.markdown("#### Astra 승인 포지션 실현 성과")
                st.dataframe(pd.DataFrame(realized_feedback), hide_index=True, width="stretch")
                st.caption("Astra가 승인해 실제 모의 진입하고 청산까지 완료된 포지션을 집계합니다.")
            else:
                st.caption("Astra 승인 포지션의 청산 결과가 누적되면 승률·순수익률·손익비가 여기에 표시됩니다.")
            st.info("Astra가 모든 봇의 신규 매수와 재량 매도를 결정합니다. Gemini·로컬 퀀트는 근거를 제공합니다. GPT 키·호출 한도 문제 시 신규 주문은 보류되고, 손절선은 즉시 실행됩니다.")

    with superchart_tab:
        if superchart_tab.open:
            _render_superchart_terminal(
                st,
                components,
                kr_summary=kr_summary,
                us_summary=us_summary,
                coin_summary=coin_summary,
            )

    with screener_tab:
        if screener_tab.open:
            kr_scan_sub, us_scan_sub = st.tabs(
                ["🇰🇷 한국주식 검색기 (3일 스윙)", "🇺🇸 미국주식 검색기 (3일 스윙)"],
                key="mv_scan_subtab",
                on_change="rerun",
            )
            with kr_scan_sub:
                if kr_scan_sub.open:
                    _render_kr_3day_scanner_tab(
                        st,
                        scan_date,
                        min_market_cap_eok,
                        min_trade_value_eok,
                        supply_days,
                        rsi_pullback_max,
                    )
            with us_scan_sub:
                if us_scan_sub.open:
                    _render_us_scanner_tab(st)

    def _render_live_kr_flow_fragment(key_prefix: str, compact: bool = False) -> None:
        @st.fragment
        def _live_flow_box() -> None:
            flows: RealtimeKRFlows = _cached_realtime_kr_flows()
            is_open = any(
                snap is not None and snap.market_status == "OPEN"
                for snap in (flows.kospi, flows.kosdaq)
            )
            badge = "🟢 장중 실시간 피드" if is_open else "🟡 최신 마감 집계"
            bizdate = (
                flows.kospi.bizdate
                if flows.kospi and flows.kospi.bizdate
                else (flows.kosdaq.bizdate if flows.kosdaq else "")
            )
            date_fmt = f"{bizdate[:4]}.{bizdate[4:6]}.{bizdate[6:]}" if len(bizdate) == 8 else bizdate

            h_left, h_right = st.columns([4, 1], vertical_alignment="center")
            with h_left:
                st.markdown(
                    f'<div class="bot-header-meta" style="margin-bottom:8px;">'
                    f'  <span class="sub-label" style="margin:0;">실시간 한국증시 투자자 수급 (코스피 · 코스닥)</span>'
                    f'  <span class="soft-pill">{badge}</span>'
                    f'  <span class="soft-pill">기준 {html.escape(date_fmt or "오늘")} · {html.escape(flows.fetched_at)} 갱신</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with h_right:
                if st.button("⚡ 새로고침", key=f"refresh_kr_flow_{key_prefix}", width="stretch"):
                    _cached_realtime_kr_flows.clear()
                    st.rerun(scope="fragment")

            if flows.total_foreign_eok is None:
                st.warning("실시간 국내 수급 피드에 일시적으로 연결하지 못했습니다.")
                return

            def _flow_tile(label: str, val: float) -> str:
                cls = "flow-positive" if val > 0 else ("flow-negative" if val < 0 else "flow-neutral")
                return f'<div class="flow-value"><span>{label}</span><strong class="{cls}">{val:+,.0f}억</strong></div>'

            has_program = flows.total_program_eok is not None
            tot_cols = st.columns(4 if has_program else 3, gap="small")
            tot_cols[0].markdown(_flow_tile("외국인 합계 (코스피+코스닥)", flows.total_foreign_eok), unsafe_allow_html=True)
            tot_cols[1].markdown(_flow_tile("기관 합계 (코스피+코스닥)", flows.total_institution_eok or 0.0), unsafe_allow_html=True)
            tot_cols[2].markdown(_flow_tile("개인 합계 (코스피+코스닥)", flows.total_individual_eok or 0.0), unsafe_allow_html=True)
            if has_program:
                tot_cols[3].markdown(_flow_tile("프로그램 순매수", flows.total_program_eok or 0.0), unsafe_allow_html=True)

            if not compact:
                split_rows = []
                for label, snap in (("코스피 (KOSPI)", flows.kospi), ("코스닥 (KOSDAQ)", flows.kosdaq)):
                    if snap is None:
                        continue
                    split_rows.append(
                        {
                            "시장": label,
                            "지수": snap.close,
                            "등락률(%)": snap.change_pct,
                            "외국인(억)": snap.foreign_eok,
                            "기관(억)": snap.institution_eok,
                            "개인(억)": snap.individual_eok,
                        }
                    )
                if split_rows:
                    st.dataframe(
                        pd.DataFrame(split_rows).style.map(
                            _signed_number_style,
                            subset=["등락률(%)", "외국인(억)", "기관(억)", "개인(억)"],
                        ),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "지수": st.column_config.NumberColumn(format="%,.2f"),
                            "등락률(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "외국인(억)": st.column_config.NumberColumn(format="%+,.0f억"),
                            "기관(억)": st.column_config.NumberColumn(format="%+,.0f억"),
                            "개인(억)": st.column_config.NumberColumn(format="%+,.0f억"),
                        },
                    )

        _live_flow_box()

    def _clear_all_live_quotes() -> None:
        _cached_live_bot_prices.clear()
        _cached_all_bot_live_prices.clear()

    with kr_bot_tab:
        if kr_bot_tab.open:
            _render_live_kr_flow_fragment("kr_bot", compact=True)
            _render_paper_dashboard(
                st,
                account_id="krx",
                title="🇰🇷 한국주식 봇",
                subtitle="한국장 특성 맞춤 단기스윙 (2~5거래일 · 외인·기관 쌍끌이 수급 + 본절·5일 방어)",
                accent_color="#3182F6",
                start_date_label="2026.01.01",
                chart_exchange="KRX",
                currency="KRW",
                initial_capital=float(INITIAL_CAPITAL),
                account_loader=load_account,
                update_runner=run_daily_update,
                reset_runner=reset_account,
                bot_position_badge="⚡ 한국장 단기스윙 (2~5일)",
                live_quotes_provider=_cached_live_bot_prices,
                clear_live_quotes=_clear_all_live_quotes,
            )

    with us_bot_tab:
        if us_bot_tab.open:
            _render_paper_dashboard(
                st,
                account_id="us",
                title="🇺🇸 미국주식 봇",
                subtitle="미국 대표 30대 주도주 중장기 포지션 스윙 (2~8주 · Minervini SEPA · SPY RS · 50일선 트레일링)",
                accent_color="#D4AF63",
                start_date_label="2026.01.01",
                chart_exchange="US",
                currency="USD",
                initial_capital=float(US_INITIAL_CAPITAL),
                account_loader=load_us_account,
                update_runner=run_us_daily_update,
                reset_runner=reset_us_account,
                supports_tv_mode=True,
                supports_mid_long_mode=True,
                bot_position_badge="📈 중장기 포지션 스윙 (2~8주)",
                live_quotes_provider=_cached_live_bot_prices,
                clear_live_quotes=_clear_all_live_quotes,
            )

    with coin_bot_tab:
        if coin_bot_tab.open:
            _render_paper_dashboard(
                st,
                account_id="upbit",
                title="🪙 코인 봇",
                subtitle="업비트 거래대금 상위 20종목 · 하이브리드 실시간 초단타 (Astra 매수·재량매도 최종결정 · Gemini/퀀트 자문 · 1초 손절)",
                accent_color="#00C48C",
                start_date_label="2026.01.01",
                chart_exchange="UPBIT",
                currency="KRW",
                initial_capital=float(INITIAL_CAPITAL),
                account_loader=load_upbit_account,
                update_runner=run_upbit_daily_update,
                reset_runner=reset_upbit_account,
                supports_tv_mode=True,
                supports_scalp_mode=True,
                live_quotes_provider=_cached_live_bot_prices,
                clear_live_quotes=_clear_all_live_quotes,
            )

    def _render_market_tab_body() -> None:
        st.markdown('<div class="section-kicker">LIVE KOREAN INVESTOR FLOW</div>', unsafe_allow_html=True)
        _render_live_kr_flow_fragment("market_tab", compact=False)

        st.markdown('<div class="section-kicker">MARKET OVERVIEW</div>', unsafe_allow_html=True)
        try:
            with st.spinner("시장 지표를 불러오는 중입니다..."):
                briefing = _cached_market_briefing(scan_date.strftime("%Y%m%d"))
        except Exception as exc:
            LOGGER.warning("시장 브리핑 조회 실패: %s", exc)
            briefing = MarketBriefing(
                quotes={},
                flows_eok={"외국인": None, "기관": None, "개인": None},
                breadth=None,
                sectors=None,
                markets=(),
            )

        live_fallback = _cached_realtime_kr_flows()
        quote_cards = st.columns(4, gap="small")
        quote_definitions = (
            ("코스피", "kospi", True, ""),
            ("코스닥", "kosdaq", True, ""),
            ("원/달러 환율", "usdkrw", False, "원"),
            ("나스닥", "nasdaq", False, ""),
        )
        for column, (label, key, show_trend, unit) in zip(quote_cards, quote_definitions):
            quote = briefing.quotes.get(key)
            with column:
                if quote is None and key in {"kospi", "kosdaq"}:
                    snap = live_fallback.kospi if key == "kospi" else live_fallback.kosdaq
                    if snap is not None and snap.close is not None and snap.change_pct is not None:
                        st.metric(label, f"{snap.close:,.2f}", delta=f"{snap.change_pct:+.2f}%")
                        st.caption("실시간 피드 기준")
                        continue
                if quote is None:
                    st.metric(label, "조회 대기")
                    continue
                st.metric(label, f"{quote.close:,.2f}{unit}", delta=f"{quote.change_pct:+.2f}%")
                if show_trend and quote.above_sma20 is not None:
                    trend_class = "flow-positive" if quote.above_sma20 else "flow-negative"
                    trend_label = "20일선 상회" if quote.above_sma20 else "20일선 하회"
                    st.markdown(f'<div class="trend-status {trend_class}">{trend_label}</div>', unsafe_allow_html=True)

        hm_head_l, hm_head_r = st.columns([1.8, 1.8], vertical_alignment="center")
        with hm_head_l:
            st.markdown('<div class="section-kicker" style="margin:0;">INTERACTIVE SECTOR HEATMAP</div>', unsafe_allow_html=True)
        with hm_head_r:
            hm_mode = st.segmented_control(
                "히트맵 선택",
                options=["US_NATIVE", "KR_NATIVE", "TV_SPX"],
                format_func=lambda k: (
                    "🇺🇸 미국 주도주 40"
                    if k == "US_NATIVE"
                    else ("🇰🇷 한국 주도주 30" if k == "KR_NATIVE" else "🌐 TradingView S&P 500")
                ),
                default="US_NATIVE",
                label_visibility="collapsed",
                key="market_heatmap_mode_seg",
            ) or "US_NATIVE"

        if hm_mode == "TV_SPX":
            _embed_html(st, components, _build_tv_heatmap_html(height=460), height=468)
        else:
            mkt_code = "KR" if hm_mode == "KR_NATIVE" else "US"
            with st.spinner("실시간 섹터 히트맵 로딩 중..."):
                hm_df = _cached_sector_heatmap(mkt_code)
            if hm_df.empty:
                st.info("섹터 히트맵 데이터를 잠시 불러오지 못했습니다. 상단 'TradingView S&P 500'을 선택해 보세요.")
            else:
                st.plotly_chart(
                    _build_native_sector_treemap(hm_df, market=mkt_code),
                    width="stretch",
                    config={"displayModeBar": False, "responsive": True},
                )

        has_krx_flows = any(
            briefing.flows_eok.get(inv) is not None for inv in ("외국인", "기관", "개인")
        )
        advancing: int | None = None
        declining: int | None = None
        unchanged: int = 0
        breadth_caption = ""
        if briefing.breadth is not None:
            advancing = briefing.breadth.advancing
            declining = briefing.breadth.declining
            unchanged = briefing.breadth.unchanged
            breadth_caption = f"KRX 마감 기준 ({scan_date:%Y.%m.%d})"
        elif live_fallback.total_rising is not None and live_fallback.total_falling is not None:
            advancing = live_fallback.total_rising
            declining = live_fallback.total_falling
            unchanged = live_fallback.total_steady or 0
            sub_parts = []
            if live_fallback.kospi and live_fallback.kospi.rising_count is not None:
                sub_parts.append(
                    f"코스피 ↑{live_fallback.kospi.rising_count:,} / ↓{live_fallback.kospi.falling_count:,}"
                )
            if live_fallback.kosdaq and live_fallback.kosdaq.rising_count is not None:
                sub_parts.append(
                    f"코스닥 ↑{live_fallback.kosdaq.rising_count:,} / ↓{live_fallback.kosdaq.falling_count:,}"
                )
            breadth_caption = " · ".join(sub_parts) if sub_parts else "코스피·코스닥 실시간 집계"

        def _render_breadth_block() -> None:
            st.subheader("상승·하락 종목 비율")
            if advancing is None or declining is None:
                st.caption("국내 시장 등락 종목 수를 집계 중입니다.")
                return
            total_all = max(advancing + declining + unchanged, 1)
            up_pct = advancing / total_all * 100.0
            flat_pct = unchanged / total_all * 100.0
            down_pct = max(0.0, 100.0 - up_pct - flat_pct)
            total_active = advancing + declining
            ratio = (advancing / total_active) if total_active > 0 else None
            pct_text = f" · 상승 비중 **{ratio * 100:.1f}%**" if ratio is not None else ""
            st.write(
                f"상승 **{advancing:,}개** · 하락 **{declining:,}개** · 보합 {unchanged:,}개{pct_text}"
            )
            st.markdown(
                f'<div class="breadth-tug">'
                f'  <div class="breadth-tug-up" style="width:{up_pct:.1f}%;"></div>'
                f'  <div class="breadth-tug-flat" style="width:{flat_pct:.1f}%;"></div>'
                f'  <div class="breadth-tug-down" style="width:{down_pct:.1f}%;"></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if breadth_caption:
                st.caption(breadth_caption)

        if has_krx_flows:
            flow_column, breadth_column = st.columns(2, gap="medium")
            with flow_column:
                st.subheader(f"KRX 마감 확정 수급 ({scan_date:%Y.%m.%d})")
                flow_cards = st.columns(3, gap="small")
                for column, investor in zip(flow_cards, ("외국인", "기관", "개인")):
                    value = briefing.flows_eok.get(investor)
                    if value is None:
                        column.markdown(
                            f'<div class="flow-value"><span>{investor}</span><strong class="flow-neutral">—</strong></div>',
                            unsafe_allow_html=True,
                        )
                        continue
                    flow_class = "flow-positive" if value > 0 else ("flow-negative" if value < 0 else "flow-neutral")
                    column.markdown(
                        f'<div class="flow-value"><span>{investor}</span><strong class="{flow_class}">{value:+,.0f}억</strong></div>',
                        unsafe_allow_html=True,
                    )
                st.caption("※ KRX 장마감 최종 확정 집계 기준 (상단 실시간 잠정치와 소폭 차이 발생 가능)")
            with breadth_column:
                _render_breadth_block()
        else:
            _render_breadth_block()

        if briefing.sectors is not None:
            st.subheader("오늘의 주도 업종 Top 5")
            sector_frame = pd.DataFrame(
                [
                    {"업종": s.name, "시총 가중 등락률(%)": s.change_pct, "종목 수": s.stock_count}
                    for s in briefing.sectors
                ]
            )
            st.dataframe(
                sector_frame.style.map(_signed_number_style, subset=["시총 가중 등락률(%)"]),
                width="stretch",
                hide_index=True,
                column_config={"시총 가중 등락률(%)": st.column_config.NumberColumn(format="%.2f%%")},
            )

        calendar_column, rate_column = st.columns([1.25, 1], gap="medium")
        with calendar_column:
            st.markdown('<div class="section-kicker">ECONOMIC CALENDAR</div>', unsafe_allow_html=True)
            _embed_html(st, components, TRADINGVIEW_ECONOMIC_CALENDAR_HTML, height=480)
        with rate_column:
            st.markdown('<div class="section-kicker">KOREA–US RATE SPREAD</div>', unsafe_allow_html=True)
            rate_data, rate_error = _cached_rate_spread()
            if rate_error or rate_data is None:
                st.info("한·미 금리 데이터를 불러오지 못했습니다.")
            else:
                st.metric(f"한-미 금리 차 · {rate_data.observation_date}", f"{rate_data.spread:+.2f}%p")
                st.plotly_chart(
                    _build_rate_spread_figure(rate_data.history),
                    width="stretch",
                    config={"displayModeBar": False},
                )

    with market_tab:
        if market_tab.open:
            _render_market_tab_body()

    with ai_tab:
        if ai_tab.open:
            _render_ai_center_tab(st)

    st.markdown(
        """
        <div class="eldo-foot">
          <div>© 2026 MinhoView Terminal · Autonomous Quant &amp; 3-Bot Studio</div>
          <div class="eldo-foot-right">
            <span>AFML PURGED-CV</span>
            <span>QLIB ALPHA30</span>
            <span>KIWOOM · UPBIT BRIDGE</span>
            <span>AWS SEOUL</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    _render_streamlit_app()
