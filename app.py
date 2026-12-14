import asyncio
import html
import logging
import os
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from plotly.subplots import make_subplots

from ai_decider import should_execute
from kr_swing_scanner import (
    ScannerConfig,
    _format_alert,
    get_recent_business_day,
    run_scanner,
    send_telegram,
)
from market_briefing import MarketBriefing, fetch_market_briefing
from models import OrderResult, WebhookEvent
from paper_trader import (
    INITIAL_CAPITAL,
    load_account,
)
from rate_spread import RateSpread, fetch_rate_spread
from scan_presentation import add_scan_presentation_columns
from upbit_paper_trader import (
    load_account as load_upbit_account,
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
      "colorTheme": "light",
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


def _signed_number_style(value: float) -> str:
    if value > 0:
        return "color: #F04452; font-variant-numeric: tabular-nums;"
    if value < 0:
        return "color: #3182F6; font-variant-numeric: tabular-nums;"
    return "font-variant-numeric: tabular-nums;"


def _build_rate_spread_figure(history: pd.DataFrame) -> go.Figure:
    axis_color = "#6B7684"
    axis_line_color = "rgba(25, 31, 40, 0.08)"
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
            "#F04452",
            "rgba(240, 68, 82, 0.12)",
            True,
        ),
        (
            spread.where(spread < 0),
            "#3182F6",
            "rgba(49, 130, 246, 0.12)",
            False,
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=history["날짜"],
                y=values,
                mode="lines",
                name="스프레드",
                line={"color": color, "width": 2, "shape": "spline"},
                fill="tozeroy",
                fillcolor=fillcolor,
                connectgaps=False,
                customdata=customdata,
                hovertemplate=hovertemplate,
                showlegend=showlegend,
            )
        )

    for name, values, color in (
        ("한국", korean_rate, "#3182F6"),
        ("미국", us_rate, "#8B95A1"),
    ):
        figure.add_trace(
            go.Scatter(
                x=history["날짜"],
                y=values,
                mode="lines",
                name=name,
                line={"color": color, "width": 2, "shape": "spline"},
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    figure.update_layout(
        height=235,
        margin={"l": 10, "r": 10, "t": 30, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#191F28", "family": "Pretendard, sans-serif", "size": 11},
        hovermode="closest",
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": axis_line_color,
            "font": {"color": "#191F28", "size": 12},
        },
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.08,
            "font": {"color": axis_color, "size": 9},
        },
        xaxis={
            "showgrid": False,
            "linecolor": axis_line_color,
            "tickfont": {"color": axis_color, "size": 10},
            "tickformat": "%Y-%m",
        },
        yaxis={
            "showgrid": False,
            "zerolinecolor": axis_line_color,
            "tickfont": {"color": axis_color, "size": 10},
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
            )
            end_date = scan_date.strftime("%Y%m%d")
            with st.spinner("PyKRX 데이터 조회 및 종목 분석 중입니다..."):
                results = run_scanner(config, end_date=end_date, send_alert=False)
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


def _render_paper_dashboard(
    st: Any,
    *,
    title: str,
    start_date_label: str,
    chart_exchange: str,
    account_loader: Any,
) -> None:
    try:
        account = account_loader()
    except RuntimeError as exc:
        LOGGER.exception("가상계좌 상태 읽기 실패")
        st.error(str(exc))
        return

    history = account["history"]
    holdings = account["holdings"]
    trades = account.get("closed_trades", account.get("trades", []))
    trade_logs = account.get("trade_logs", [])
    crypto_format = chart_exchange == "UPBIT"
    price_format = "%,.8f원" if crypto_format else "%,d원"
    trade_number_format = "%,.8f" if crypto_format else "%,.0f"
    equity = float(history[-1]["equity"]) if history else float(account["cash"])
    pnl = equity - INITIAL_CAPITAL
    return_pct = pnl / INITIAL_CAPITAL * 100.0
    account_start_date = str(
        account.get("start_date", start_date_label)
    ).replace("-", ".")
    winning_trades = sum(float(trade["realized_pnl"]) > 0 for trade in trades)
    win_rate = winning_trades / len(trades) * 100.0 if trades else 0.0
    cash_ratio = float(account["cash"]) / equity * 100.0 if equity else 0.0

    st.markdown('<div class="section-kicker">MINHOBOT · PAPER ACCOUNT</div>', unsafe_allow_html=True)
    st.header(title)
    st.caption(
        f"가상 매매 전용 · 시작 기준일 {account_start_date} · "
        f"마지막 업데이트 {account['last_updated_date'] or '아직 없음'}"
    )

    kpis = st.columns(4)
    kpis[0].metric("총 평가자산(원)", f"{equity:,.0f}")
    kpis[1].metric(
        "누적 수익률 / 손익",
        f"{return_pct:+.2f}%",
        delta=f"{pnl:+,.0f}원",
    )
    kpis[2].metric("승률 / 완료 거래", f"{win_rate:.1f}%", f"{len(trades)}건")
    kpis[3].metric(
        "현재 홀딩 종목 / 현금 비중",
        f"{len(holdings)}/5",
        f"현금 {cash_ratio:.1f}%",
    )

    st.subheader("수익률 및 평가자산")
    if history:
        frame = pd.DataFrame(history)
        frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
        figure = make_subplots(specs=[[{"secondary_y": True}]])
        figure.add_trace(
            go.Scatter(
                x=frame["date"],
                y=frame["return_pct"],
                name="누적 수익률",
                mode="lines",
                line={"color": "#3182F6", "width": 2, "shape": "spline"},
                fill="tozeroy",
                fillcolor="rgba(49, 130, 246, 0.12)",
                hovertemplate="%{x|%Y-%m-%d}<br>수익률 %{y:.2f}%<extra></extra>",
            ),
            secondary_y=False,
        )
        figure.add_trace(
            go.Scatter(
                x=frame["date"],
                y=frame["equity"],
                name="총 평가자산",
                mode="lines",
                line={"color": "#8B95A1", "width": 2, "shape": "spline"},
                hovertemplate="%{x|%Y-%m-%d}<br>평가자산 %{y:,.0f}원<extra></extra>",
            ),
            secondary_y=True,
        )
        figure.add_hline(
            y=INITIAL_CAPITAL,
            line_dash="dot",
            line_color="#787B86",
            secondary_y=True,
        )
        figure.update_layout(
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#191F28", "family": "Pretendard, sans-serif"},
            legend={"orientation": "h", "y": 1.12, "x": 0},
            margin={"l": 10, "r": 10, "t": 30, "b": 20},
            hovermode="x unified",
            hoverlabel={
                "bgcolor": "#FFFFFF",
                "bordercolor": "rgba(25, 31, 40, 0.08)",
                "font": {"color": "#191F28"},
            },
        )
        figure.update_xaxes(
            showgrid=False,
            linecolor="rgba(25, 31, 40, 0.08)",
            tickfont={"color": "#6B7684"},
        )
        figure.update_yaxes(
            title_text="수익률(%)",
            showgrid=False,
            zerolinecolor="rgba(25, 31, 40, 0.08)",
            tickfont={"color": "#6B7684"},
            secondary_y=False,
        )
        figure.update_yaxes(
            title_text="평가자산(원)",
            showgrid=False,
            tickfont={"color": "#6B7684"},
            secondary_y=True,
        )
        st.plotly_chart(
            figure,
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
        st.caption("점선은 초기자본 1,000만 원 기준입니다.")
    else:
        st.info("첫 거래일 장 마감 후 자동 기록됩니다.")

    st.subheader("현재 보유 종목")
    if holdings:
        holding_rows = []
        for ticker, position in holdings.items():
            quantity = float(position["shares"])
            buy_cost = (
                float(position["buy_price"]) * quantity
                + float(position["buy_fee"])
            )
            marked_value = float(position["current_price"]) * quantity
            holding_rows.append(
                {
                    "종목명(코드)": f"{position['name']} ({ticker})",
                    "매수일": position["buy_date"],
                    "매수가": position["buy_price"],
                    "현재가": position["current_price"],
                    "평가손익(%)": (marked_value / buy_cost - 1.0) * 100.0,
                    "손절가(-2 ATR)": position["stop_price"],
                    "목표가(+3 ATR)": position["target_price"],
                    "차트": (
                        f"https://www.tradingview.com/chart/"
                        f"?symbol={chart_exchange}:{ticker}"
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(holding_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "매수가": st.column_config.NumberColumn(format=price_format),
                "현재가": st.column_config.NumberColumn(format=price_format),
                "평가손익(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "손절가(-2 ATR)": st.column_config.NumberColumn(format=price_format),
                "목표가(+3 ATR)": st.column_config.NumberColumn(format=price_format),
                "차트": st.column_config.LinkColumn(
                    display_text="열기 ↗", width="small"
                ),
            },
        )
    else:
        st.caption("현재 보유 종목이 없습니다.")

    st.subheader("완료된 거래 내역")
    if trades:
        trade_frame = pd.DataFrame(
            [
                {
                    "매수일": trade["buy_date"],
                    "매도일": trade["sell_date"],
                    "종목명": f"{trade['name']} ({trade['ticker']})",
                    "매수가": trade["buy_price"],
                    "매도가": trade["sell_price"],
                    "수익률(%)": trade["return_pct"],
                    "실현손익(원)": trade["realized_pnl"],
                    "청산사유": trade["reason"],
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
                "실현손익(원)": st.column_config.NumberColumn(format="%+,.0f원"),
            },
        )
    else:
        st.caption("청산된 거래가 없습니다.")

    st.subheader("전체 매수·매도 체결 로그")
    if trade_logs:
        log_frame = pd.DataFrame(
            [
                {
                    "일시": event["timestamp"],
                    "구분": event["side"],
                    "종목명(코드)": f"{event['name']} ({event['ticker']})",
                    "체결가": event["fill_price"],
                    "수량": event["quantity"],
                    "체결금액(원)": event["amount"],
                    "수수료/세금(원)": event["fee_tax"],
                    "사유": event["reason"],
                    "실현손익(원)": event["realized_pnl"],
                    "수익률(%)": event["return_pct"],
                }
                for event in sorted(
                    trade_logs,
                    key=lambda item: item["timestamp"],
                    reverse=True,
                )
            ]
        )
        st.dataframe(
            log_frame,
            width="stretch",
            hide_index=True,
            column_config={
                "체결가": st.column_config.NumberColumn(
                    format=trade_number_format
                ),
                "수량": st.column_config.NumberColumn(format=trade_number_format),
                "체결금액(원)": st.column_config.NumberColumn(format="%,.0f원"),
                "수수료/세금(원)": st.column_config.NumberColumn(format="%,.2f원"),
                "실현손익(원)": st.column_config.NumberColumn(format="%+,.2f원"),
                "수익률(%)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )
    else:
        st.caption("기록된 매수·매도 체결 로그가 없습니다.")


def _render_streamlit_app() -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    load_dotenv(Path(__file__).with_name(".env"), override=True)
    st.set_page_config(
        page_title="Minho Playground",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    custom_css = (Path(__file__).parent / ".streamlit" / "custom.css").read_text(
        encoding="utf-8"
    )
    st.markdown(f"<style>{custom_css}</style>", unsafe_allow_html=True)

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
              <div class="hero-title-row">
                <span class="brand-mark">M</span>
                <h1>Minho Playground</h1>
                <span class="hero-badge">KRX SWING TERMINAL</span>
              </div>
              <p class="hero-message">주식에 미친놈과 가상봇 놀이터입니다</p>
              <span class="hero-status">Analysis only · No automated orders</span>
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
        st.subheader("주요 경제지표")
        st.caption("TRADINGVIEW · HIGH IMPORTANCE · KR, US, JP, EU, CN")
        components.html(
            TRADINGVIEW_ECONOMIC_CALENDAR_HTML,
            height=480,
            scrolling=False,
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
            st.plotly_chart(
                _build_rate_spread_figure(rate_data.history),
                width="stretch",
                config={"displayModeBar": False},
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
                    <div class="brand-name">Minho Playground</div>
                    <div class="brand-caption">KRX Swing Terminal</div>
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
        with st.expander("스캔 조건 설정", expanded=False):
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
                trend_class = (
                    "flow-positive" if quote.above_sma20 else "flow-negative"
                )
                trend_label = (
                    "추세 양호 · 20일선 상회"
                    if quote.above_sma20
                    else "주의 · 20일선 하회"
                )
                st.markdown(
                    f'<div class="trend-status {trend_class}">{trend_label}</div>',
                    unsafe_allow_html=True,
                )

    flow_column, breadth_column = st.columns(2)
    with flow_column:
        st.subheader("시장 수급 현황")
        flow_cards = st.columns(3)
        for column, investor in zip(flow_cards, ("외국인", "기관", "개인")):
            value = briefing.flows_eok.get(investor)
            if value is None:
                column.metric(investor, "데이터 불러오기 실패")
                continue
            flow_class = (
                "flow-positive"
                if value > 0
                else "flow-negative"
                if value < 0
                else "flow-neutral"
            )
            column.markdown(
                f"""
                <div class="flow-value">
                  <span>{investor}</span>
                  <strong class="{flow_class}">{value:+,.0f}억</strong>
                </div>
                """,
                unsafe_allow_html=True,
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
        sector_frame = pd.DataFrame(
            [
                {
                    "업종": sector.name,
                    "시총 가중 등락률(%)": sector.change_pct,
                    "종목 수": sector.stock_count,
                }
                for sector in briefing.sectors
            ]
        )
        st.dataframe(
            sector_frame.style.map(
                _signed_number_style,
                subset=["시총 가중 등락률(%)"],
            ),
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

    scanner_tab, stock_paper_tab, crypto_paper_tab = st.tabs(
        [
            "🔍 스윙 스캐너",
            "🤖 민호봇 가상투자 (한국주식)",
            "🪙 민호봇 가상투자 (가상화폐)",
        ]
    )
    with scanner_tab:
        _render_scanner_tab(
            st,
            scan_date,
            min_market_cap_eok,
            min_trade_value_eok,
            supply_days,
            rsi_pullback_max,
        )
    with stock_paper_tab:
        _render_paper_dashboard(
            st,
            title="민호봇 가상투자 (한국주식)",
            start_date_label="2026.12.12",
            chart_exchange="KRX",
            account_loader=load_account,
        )
    with crypto_paper_tab:
        _render_paper_dashboard(
            st,
            title="민호봇 가상투자 (가상화폐)",
            start_date_label="2026.12.12",
            chart_exchange="UPBIT",
            account_loader=load_upbit_account,
        )


if __name__ == "__main__":
    _render_streamlit_app()
