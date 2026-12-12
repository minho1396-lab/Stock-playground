import asyncio
import logging
import os
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from ai_decider import should_execute
from economic_calendar import fetch_high_impact_events
from kr_swing_scanner import (
    ScannerConfig,
    _format_alert,
    get_recent_business_day,
    run_scanner,
    send_telegram,
)
from market_briefing import MarketBriefing, fetch_market_briefing
from models import OrderResult, WebhookEvent
from rate_spread import RateSpread, fetch_rate_spread
from scan_presentation import add_scan_presentation_columns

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


def _create_fastapi_app() -> FastAPI:
    return FastAPI(title="TradingView webhook trading bot")


app = _create_fastapi_app()

processed_events: dict[str, datetime] = {}
order_count = 0
lock = asyncio.Lock()


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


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
    global order_count

    expected_secret = os.getenv("WEBHOOK_SECRET", "").strip()
    if len(expected_secret) < 32 or expected_secret == "change-this-secret":
        raise HTTPException(status_code=503, detail="Set a strong WEBHOOK_SECRET before use")
    if event.secret != expected_secret:
        raise HTTPException(status_code=401, detail="Invalid webhook secret")

    async with lock:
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

    if env_bool("AI_ENABLED"):
        approved, reason = await should_execute(event.action, event.symbol, event.price)
        if not approved:
            return OrderResult(accepted=False, dry_run=False, reason=reason)

    daily_limit = int(os.getenv("DAILY_MAX_ORDER_COUNT", "5"))
    if order_count >= daily_limit:
        return OrderResult(accepted=False, dry_run=False, reason="Daily order limit reached")

    if env_bool("LIVE_TRADING"):
        return OrderResult(
            accepted=False,
            dry_run=False,
            reason="Live orders are disabled until the Kiwoom API adapter is verified",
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


def _render_streamlit_app() -> None:
    import streamlit as st

    load_dotenv(Path(__file__).with_name(".env"), override=True)
    st.set_page_config(page_title="민호 놀이터", page_icon="📈", layout="wide")
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(ellipse at 82% 0%, rgba(32, 164, 125, .08), transparent 34%),
                #f4f7fb;
            color: #17243a;
        }
        [data-testid="stHeader"] {
            background: rgba(244, 247, 251, .82);
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, #101c30 0%, #14253d 100%);
            border-right: 1px solid rgba(255, 255, 255, .08);
        }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #bdc9dc;
            font-size: .82rem;
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
            color: #f0f5fc;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #96a9c2;
        }
        [data-testid="stSidebar"] input {
            background: #192b44 !important;
            color: #f3f7ff !important;
            border-color: #314762 !important;
            border-radius: 10px !important;
        }
        [data-testid="stSidebar"] [data-baseweb="input"] {
            background: #192b44;
            border-color: #314762;
            border-radius: 10px;
        }
        [data-testid="stSidebar"] [data-baseweb="input"] input {
            color: #f3f7ff;
        }
        [data-testid="stSidebar"] [data-testid="stDateInput"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"] {
            background: #192b44 !important;
            border: 1px solid #314762 !important;
        }
        [data-testid="stSidebar"] [data-testid="stDateInputField"] {
            background: #192b44 !important;
            border: 1px solid #314762 !important;
        }
        [data-testid="stSidebar"] [data-testid="stDateInputField"] [role="spinbutton"] {
            color: #f3f7ff !important;
        }
        [data-testid="stSidebar"] [data-testid="stDateInput"] button,
        [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
            background: #192b44 !important;
            color: #d3deec !important;
            border-color: #314762 !important;
        }
        [data-testid="stSidebar"] [data-testid="stSlider"] {
            padding-top: .2rem;
        }
        [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
            background: #20c997 !important;
            border-color: #20c997 !important;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            margin: .35rem 0 1.7rem;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 42px;
            height: 42px;
            border-radius: 13px;
            background: linear-gradient(145deg, #31d6a0, #16a77d);
            color: #09291f;
            font-size: 1.1rem;
            font-weight: 900;
            box-shadow: 0 8px 22px rgba(23, 194, 139, .25);
        }
        .brand-name {
            color: #f6f8fc;
            font-size: .98rem;
            font-weight: 750;
            letter-spacing: -.02em;
        }
        .brand-caption {
            color: #91a3bd;
            font-size: .72rem;
            margin-top: 2px;
        }
        .sidebar-note {
            margin-top: 1.3rem;
            padding: 13px 14px;
            border: 1px solid rgba(162, 184, 214, .18);
            border-radius: 12px;
            color: #aab9ce;
            font-size: .76rem;
            line-height: 1.6;
            background: rgba(255, 255, 255, .035);
        }
        .hero {
            position: relative;
            overflow: hidden;
            margin: .15rem 0 1.5rem;
            padding: 30px 34px;
            border: 1px solid rgba(255, 255, 255, .12);
            border-radius: 22px;
            background:
                radial-gradient(circle at 88% 18%, rgba(48, 212, 160, .24), transparent 27%),
                linear-gradient(118deg, #101c30 0%, #1b3552 72%, #17443f 140%);
            box-shadow: 0 18px 42px rgba(22, 43, 69, .14);
        }
        .hero-layout {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 34px;
        }
        .hero-copy {
            flex: 1;
            min-width: 0;
        }
        .hero-kicker {
            color: #66e0b5;
            font-size: .7rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
        }
        .hero h1 {
            margin: 8px 0 7px;
            color: #f7fbff;
            font-size: clamp(2rem, 3.2vw, 2.8rem);
            font-weight: 800;
            letter-spacing: -.055em;
        }
        .hero p {
            margin: 0;
            color: #b7c8dc;
            font-size: .98rem;
        }
        .hero-badge {
            display: inline-flex;
            margin-top: 19px;
            padding: 6px 10px;
            border: 1px solid rgba(102, 224, 181, .28);
            border-radius: 999px;
            background: rgba(56, 205, 157, .1);
            color: #9af0d2;
            font-size: .72rem;
            font-weight: 700;
        }
        .fng-card {
            flex: 0 0 285px;
            padding: 17px 19px;
            border: 1px solid rgba(202, 222, 241, .16);
            border-radius: 17px;
            background: rgba(5, 15, 29, .3);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, .04);
        }
        .fng-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            color: #b7c8dc;
            font-size: .72rem;
            font-weight: 750;
            letter-spacing: .04em;
        }
        .fng-market {
            color: #8398b1;
            font-size: .65rem;
            font-weight: 600;
            letter-spacing: 0;
        }
        .fng-value {
            margin: 11px 0 10px;
            color: #f7fbff;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -.05em;
            line-height: 1;
        }
        .fng-value span {
            margin-left: 5px;
            color: #91a5bd;
            font-size: .78rem;
            font-weight: 600;
            letter-spacing: 0;
        }
        .fng-meter {
            height: 6px;
            overflow: hidden;
            border-radius: 99px;
            background: rgba(221, 233, 245, .16);
        }
        .fng-meter span {
            display: block;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #f17b68, #f7c66b, #55d7a4);
        }
        .fng-footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-top: 12px;
        }
        .fng-rating {
            font-size: .75rem;
            font-weight: 750;
        }
        .fng-rating.fear {
            color: #ffb49f;
        }
        .fng-rating.neutral {
            color: #f5d486;
        }
        .fng-rating.greed {
            color: #7ee4b6;
        }
        .fng-rating.unavailable {
            color: #c1ccda;
        }
        .fng-date {
            color: #8297b0;
            font-size: .65rem;
        }
        [data-testid="stMetric"] {
            padding: 16px 18px;
            border: 1px solid #e3eaf2;
            border-radius: 15px;
            background: rgba(255, 255, 255, .88);
            box-shadow: 0 5px 16px rgba(25, 45, 70, .035);
        }
        [data-testid="stMetricLabel"] p {
            color: #68778c;
            font-size: .78rem;
            font-weight: 650;
        }
        [data-testid="stMetricValue"] {
            color: #15283e;
            font-size: 1.25rem;
            font-weight: 750;
        }
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button {
            min-height: 46px;
            border: 1px solid #dbe5ed;
            border-radius: 12px;
            background: #fff;
            color: #263a50;
            font-weight: 700;
            transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
        }
        [data-testid="stButton"] > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            transform: translateY(-1px);
            border-color: #22b889;
            box-shadow: 0 7px 18px rgba(23, 82, 71, .1);
            color: #087c5a;
        }
        [data-testid="stButton"] > button[kind="primary"] {
            border: 0;
            background: linear-gradient(110deg, #16a77d, #20c997);
            color: #062b21;
            box-shadow: 0 9px 22px rgba(27, 174, 132, .2);
        }
        [data-testid="stButton"] > button[kind="primary"]:hover {
            border: 0;
            background: linear-gradient(110deg, #11966f, #17b987);
            color: #062b21;
        }
        [data-testid="stAlert"] {
            border-radius: 13px;
            border: 1px solid #f1dfab;
        }
        [data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid #e1e9f1;
            border-radius: 15px;
            box-shadow: 0 7px 22px rgba(25, 45, 70, .045);
        }
        .section-kicker {
            margin: 1.55rem 0 .2rem;
            color: #15936e;
            font-size: .69rem;
            font-weight: 800;
            letter-spacing: .14em;
            text-transform: uppercase;
        }
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"] {
                padding: 1rem 1rem 2rem;
            }
            .hero {
                padding: 24px 22px;
                border-radius: 17px;
            }
            .hero-layout {
                align-items: stretch;
                flex-direction: column;
                gap: 22px;
            }
            .fng-card {
                flex-basis: auto;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    @st.cache_data(ttl=900, show_spinner=False)
    def _cached_cnn_index() -> tuple[tuple[float, str, str] | None, str | None]:
        try:
            return _fetch_cnn_fear_and_greed(), None
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("CNN Fear & Greed 조회 실패: %s", exc)
            return None, f"{type(exc).__name__}: {exc}"

    @st.cache_data(ttl=600, show_spinner=False)
    def _cached_market_briefing(end_date: str) -> MarketBriefing:
        return fetch_market_briefing(end_date)

    @st.cache_data(ttl=1800, show_spinner=False)
    def _cached_economic_calendar() -> tuple[list[dict[str, str]] | None, str | None]:
        try:
            return fetch_high_impact_events(), None
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("Investing.com 경제 일정 조회 실패: %s", exc)
            return None, str(exc)

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_rate_spread() -> tuple[RateSpread | None, str | None]:
        try:
            return fetch_rate_spread(), None
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("FRED 한-미 금리 데이터 조회 실패: %s", exc)
            return None, str(exc)

    with st.spinner("CNN 시장 심리 지표 확인 중..."):
        cnn_reading, cnn_error = _cached_cnn_index()
    if cnn_reading is None:
        cnn_score_text = "—"
        cnn_rating_text = "조회 불가"
        cnn_rating_class = "unavailable"
        cnn_updated_text = "데이터 연결 상태 확인 필요"
        cnn_meter_width = "0%"
    else:
        cnn_score, cnn_rating, cnn_updated = cnn_reading
        cnn_rating_text, cnn_rating_class = CNN_FEAR_AND_GREED_LABELS[cnn_rating]
        cnn_score_text = f"{cnn_score:.1f}"
        cnn_updated_text = f"기준 {cnn_updated}"
        cnn_meter_width = f"{cnn_score:.1f}%"

    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-layout">
            <div class="hero-copy">
              <div class="hero-kicker">MINHO · KR EQUITY SCANNER</div>
              <h1>민호 놀이터</h1>
              <p>국내 주식 스윙 후보를 조건별로 탐색하고 기록하세요.</p>
              <span class="hero-badge">시그널 분석 전용 · 자동 주문 없음</span>
            </div>
            <aside class="fng-card" aria-label="CNN Fear and Greed Index">
              <div class="fng-heading">
                <span>CNN FEAR &amp; GREED</span>
                <span class="fng-market">미국 증시</span>
              </div>
              <div class="fng-value">{cnn_score_text}<span>/ 100</span></div>
              <div class="fng-meter"><span style="width: {cnn_meter_width};"></span></div>
              <div class="fng-footer">
                <span class="fng-rating {cnn_rating_class}">{cnn_rating_text}</span>
                <span class="fng-date">{cnn_updated_text}</span>
              </div>
            </aside>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if cnn_error:
        st.caption(f"CNN 지표를 불러오지 못했습니다: {cnn_error}")

    calendar_column, rate_column = st.columns([1.25, 1])
    with calendar_column:
        st.markdown(
            '<div class="section-kicker">ECONOMIC CALENDAR</div>',
            unsafe_allow_html=True,
        )
        st.subheader("주요 경제지표 · ★★★")
        st.caption("Investing.com · KST · 오늘부터 이번 주까지 · 30분 캐시")
        with st.spinner("경제지표 일정을 확인 중입니다..."):
            calendar_events, calendar_error = _cached_economic_calendar()
        if calendar_error:
            st.info(
                "Investing.com 일정을 불러오지 못했습니다. "
                "차단되었거나 페이지 형식이 변경되었을 수 있습니다."
            )
        elif not calendar_events:
            st.info("오늘부터 이번 주까지 발표될 중요 경제지표가 없습니다.")
        else:
            st.dataframe(
                calendar_events,
                width="stretch",
                hide_index=True,
                column_config={
                    "발표 시각(KST)": st.column_config.TextColumn(width="medium"),
                    "지표명": st.column_config.TextColumn(width="large"),
                },
            )

    with rate_column:
        st.markdown(
            '<div class="section-kicker">KOREA–US RATE SPREAD</div>',
            unsafe_allow_html=True,
        )
        st.subheader("한·미 단기금리 스프레드")
        st.caption("FRED 월간 자료 · 최근 24개월 · 1시간 캐시")
        with st.spinner("금리 데이터를 불러오는 중입니다..."):
            rate_data, rate_error = _cached_rate_spread()
        if rate_error or rate_data is None:
            st.info("한·미 금리 데이터를 불러오지 못했습니다.")
        else:
            st.metric(
                f"최근 한-미 금리 차 · {rate_data.observation_date}",
                f"{rate_data.spread:+.2f}%p",
                help="한국 단기금리에서 미국 연방기금 실효금리를 뺀 값입니다.",
            )
            st.line_chart(
                rate_data.history.set_index("날짜")[
                    ["한국 단기금리", "미국 연방기금 실효금리", "한-미 스프레드"]
                ],
                width="stretch",
                height=235,
                y_label="금리 (%)",
            )
            st.caption(
                "한국 콜금리와 미국 연방기금 실효금리 비교 "
                "(두 계열 모두 FRED 공개 CSV)"
            )

    if "recent_business_day" not in st.session_state:
        st.session_state["recent_business_day"] = _recent_weekday_fallback()
    if "scan_date_input" not in st.session_state:
        st.session_state["scan_date_input"] = st.session_state["recent_business_day"]

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="brand-mark">M</div>
                <div>
                    <div class="brand-name">민호 놀이터</div>
                    <div class="brand-caption">국내 주식 스윙 스캐너</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### 검색 필터")
        st.caption("원하는 조건을 설정한 뒤 후보를 찾아보세요.")
        if st.button("KRX 최근 영업일 확인", width="stretch"):
            try:
                latest = datetime.strptime(
                    get_recent_business_day(), "%Y%m%d"
                ).date()
                st.session_state["recent_business_day"] = latest
                st.session_state["scan_date_input"] = latest
            except Exception as exc:
                LOGGER.warning("KRX 최근 영업일 조회 실패: %s", exc)
                st.error(f"최근 영업일을 가져오지 못했습니다: {exc}")
        scan_date = st.date_input(
            "기준일",
            key="scan_date_input",
            max_value=date.today(),
        )
        st.caption("기본값은 최근 평일입니다. 공휴일이 있으면 위 버튼으로 KRX 기준일을 확인하세요.")
        min_market_cap_eok = st.number_input(
            "최소 시가총액 (억원)",
            min_value=0,
            max_value=1_000_000,
            value=3_000,
            step=100,
        )
        min_trade_value_eok = st.number_input(
            "최소 거래대금 (억원)",
            min_value=0,
            max_value=100_000,
            value=100,
            step=10,
        )
        supply_days = st.slider("수급 집계일 (거래일)", 1, 20, 5)
        rsi_pullback_max = st.slider("RSI 눌림 기준", 0, 100, 45)
        st.markdown(
            """
            <div class="sidebar-note">
                <strong>데이터 안내</strong><br>
                KRX 일봉 및 수급 데이터 기준입니다. 검색 결과는 참고용이며 주문을 실행하지 않습니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    summary_columns = st.columns(3)
    summary_columns[0].metric("기준일", scan_date.strftime("%Y.%m.%d"))
    summary_columns[1].metric(
        "유동성 기준",
        f"시총 {min_market_cap_eok:,}억 · 거래대금 {min_trade_value_eok:,}억",
    )
    summary_columns[2].metric(
        "수급 · 눌림 조건",
        f"{supply_days}거래일 · RSI {rsi_pullback_max} 이하",
    )

    st.markdown(
        '<div class="section-kicker">DAILY MARKET BRIEFING</div>',
        unsafe_allow_html=True,
    )
    st.header("오늘의 시장 브리핑")
    st.caption(f"기준일: {scan_date:%Y.%m.%d} · 시장 데이터는 10분간 캐시됩니다.")
    with st.spinner("시장 지표를 불러오는 중입니다..."):
        briefing = _cached_market_briefing(scan_date.strftime("%Y%m%d"))

    quote_cards = st.columns(4)
    quote_definitions = (
        ("코스피", "kospi", True, ""),
        ("코스닥", "kosdaq", True, ""),
        ("원/달러 환율", "usdkrw", False, "원"),
        ("나스닥", "nasdaq", False, ""),
    )
    for column, (label, key, show_trend, unit) in zip(
        quote_cards, quote_definitions
    ):
        quote = briefing.quotes.get(key)
        with column:
            if quote is None:
                st.metric(label, "데이터 불러오기 실패")
                continue
            st.metric(
                label,
                f"{quote.close:,.2f}{unit}",
                delta=f"{quote.change_pct:+.2f}%",
            )
            if show_trend and quote.above_sma20 is not None:
                st.caption(
                    "🟢 추세 양호 · 20일선 상회"
                    if quote.above_sma20
                    else "🟠 주의 · 20일선 하회"
                )

    flow_column, breadth_column = st.columns(2)
    with flow_column:
        st.subheader("시장 수급 현황")
        flow_cards = st.columns(3)
        for column, investor in zip(flow_cards, ("외국인", "기관", "개인")):
            value = briefing.flows_eok.get(investor)
            column.metric(
                investor,
                "데이터 불러오기 실패"
                if value is None
                else f"{value:+,.0f}억",
            )

    with breadth_column:
        st.subheader("상승·하락 종목 비율")
        if briefing.breadth is None:
            st.info("데이터 불러오기 실패")
        else:
            breadth = briefing.breadth
            st.write(
                f"상승 **{breadth.advancing:,}개** · "
                f"하락 **{breadth.declining:,}개** · "
                f"보합 {breadth.unchanged:,}개"
            )
            if breadth.advance_ratio is not None:
                st.progress(breadth.advance_ratio)
            if len(breadth.markets) < 2:
                st.caption("일부 시장 데이터만 반영되었습니다.")

    st.subheader("오늘의 주도 업종 Top 5")
    if briefing.sectors is None:
        st.info("데이터 불러오기 실패")
    else:
        st.dataframe(
            [
                {
                    "업종": sector.name,
                    "시총 가중 등락률(%)": sector.change_pct,
                    "종목 수": sector.stock_count,
                }
                for sector in briefing.sectors
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "시총 가중 등락률(%)": st.column_config.NumberColumn(
                    format="%.2f%%"
                )
            },
        )
        if len(briefing.markets) < 2:
            st.caption("업종 수익률은 조회에 성공한 시장만 반영되었습니다.")

    if st.button("[스캔 시작]", type="primary", width="stretch"):
        st.session_state["scan_complete"] = False
        try:
            config = replace(
                ScannerConfig.from_environment(),
                min_market_cap=int(min_market_cap_eok * 100_000_000),
                min_trade_value=int(min_trade_value_eok * 100_000_000),
                supply_days=supply_days,
                rsi_pullback_max=float(rsi_pullback_max),
            )
            end_date = scan_date.strftime("%Y%m%d")
            with st.spinner("PyKRX 데이터 조회 및 종목 분석 중입니다..."):
                results = run_scanner(config, end_date=end_date, send_alert=False)
            results = add_scan_presentation_columns(results)
            st.session_state["scan_results"] = results
            st.session_state["scan_date"] = end_date
            st.session_state["scan_complete"] = True
        except Exception as exc:
            LOGGER.exception("Streamlit 스윙 검색 실패")
            st.error(f"스캔을 완료하지 못했습니다: {exc}")

    if not st.session_state.get("scan_complete"):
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
    st.dataframe(
        results,
        width="stretch",
        hide_index=True,
        column_config={
            "현재가": st.column_config.NumberColumn(format="%,d원"),
            "RSI14": st.column_config.NumberColumn(format="%.1f"),
            "외인(억)": st.column_config.NumberColumn(format="%d억"),
            "기관(억)": st.column_config.NumberColumn(format="%d억"),
            "추천손절(-2ATR)": st.column_config.NumberColumn(format="%,d원"),
            "1차익절(+3ATR)": st.column_config.NumberColumn(format="%,d원"),
            "추천 사유": st.column_config.TextColumn(
                width="large",
                help="수급, RSI 구간, 현재가 대비 목표·손절 손익비를 요약합니다.",
            ),
            "차트": st.column_config.LinkColumn(
                display_text="트레이딩뷰 열기",
                help="TradingView에서 해당 종목 차트를 새 탭으로 엽니다.",
            ),
        },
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


if __name__ == "__main__":
    _render_streamlit_app()
