"""Parallel US stock screener supporting TradingView modern confluence and pullback modes."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pandas as pd

from quant_ml_engine import predict_symbol_ml
from swing_3day_engine import compute_effective_rvol, evaluate_3day_swing
from tv_strategies import analyze_tv_strategies
from us_paper_trader import USMarketDataAPI

LOGGER = logging.getLogger(__name__)

US_SCAN_UNIVERSE: tuple[tuple[str, str, str], ...] = (
    ("NVDA", "엔비디아", "반도체/AI"),
    ("AVGO", "브로드컴", "반도체/AI"),
    ("AMD", "AMD", "반도체/AI"),
    ("MU", "마이크론", "반도체/AI"),
    ("QCOM", "퀄컴", "반도체/AI"),
    ("ARM", "ARM", "반도체/AI"),
    ("ANET", "아리스타네트웍스", "반도체/AI"),
    ("AAPL", "애플", "빅테크"),
    ("MSFT", "마이크로소프트", "빅테크"),
    ("AMZN", "아마존", "빅테크"),
    ("GOOGL", "알파벳", "빅테크"),
    ("META", "메타", "빅테크"),
    ("TSLA", "테슬라", "모빌리티/AI"),
    ("NFLX", "넷플릭스", "빅테크"),
    ("PLTR", "팔란티어", "소프트웨어/AI"),
    ("ORCL", "오라클", "소프트웨어/AI"),
    ("CRM", "세일즈포스", "소프트웨어/AI"),
    ("ADBE", "어도비", "소프트웨어/AI"),
    ("NOW", "서비스나우", "소프트웨어/AI"),
    ("CRWD", "크라우드스트라이크", "사이버보안"),
    ("PANW", "팔로알토", "사이버보안"),
    ("NET", "클라우드플레어", "사이버보안"),
    ("SNOW", "스노우플레이크", "소프트웨어/AI"),
    ("UBER", "우버", "플랫폼"),
    ("SHOP", "쇼피파이", "플랫폼"),
    ("COIN", "코인베이스", "핀테크/크립토"),
    ("MSTR", "스트래티지", "핀테크/크립토"),
    ("JPM", "JP모건", "금융"),
    ("V", "비자", "금융"),
    ("MA", "마스터카드", "금융"),
    ("BAC", "뱅크오브아메리카", "금융"),
    ("LLY", "일라이릴리", "헬스케어"),
    ("UNH", "유나이티드헬스", "헬스케어"),
    ("JNJ", "존슨앤드존슨", "헬스케어"),
    ("XOM", "엑슨모빌", "에너지"),
    ("COST", "코스트코", "소비재"),
    ("WMT", "월마트", "소비재"),
    ("HD", "홈디포", "소비재"),
    ("PG", "프록터앤드갬블", "소비재"),
    ("GE", "GE에어로스페이스", "산업/방산"),
)


@dataclass(frozen=True)
class USScannerConfig:
    mode: str = "swing_3d"  # "swing_3d" | "tv_modern" | "pullback"
    min_confluence_score: int = 60
    require_supertrend_bull: bool = False
    max_rsi: float = 74.0
    min_rvol: float = 0.6
    sectors: tuple[str, ...] = ()
    period: str = "1y"
    max_workers: int = 8
    budget_usd: float = 1_000.0


def _enrich_us_quant_metrics(
    frame: pd.DataFrame,
    *,
    close: float,
    stop: float,
    target: float,
    budget_usd: float,
) -> dict[str, Any]:
    rr = (target - close) / max(close - stop, 1e-6) if target > close > stop else 1.5
    sepa_label = "—"
    ml_prob_pct: float | None = None
    kelly_weight_pct: float | None = None
    rec_qty = 0
    rec_amt = 0.0
    try:
        ml_info = predict_symbol_ml(
            "US",
            frame,
            rr_ratio=rr,
            budget=budget_usd,
            entry_price=close,
        )
        sepa = ml_info.get("minervini_sepa") or {}
        if sepa:
            sepa_label = f"{sepa.get('passed', 0)}/{sepa.get('total', 8)}"
        ml_prob_pct = ml_info.get("win_prob_pct")
        ks = ml_info.get("kelly_sizing") or {}
        kelly_weight_pct = ks.get("recommended_weight_pct")
        rec_qty = int(ks.get("recommended_qty") or 0)
        rec_amt = round(float(ks.get("recommended_amount") or 0.0), 2)
    except Exception:
        pass
    return {
        "SEPA": sepa_label,
        "ML 승률(%)": ml_prob_pct,
        "Half-Kelly(%)": kelly_weight_pct,
        "추천 주수": rec_qty,
        "추천 금액($)": rec_amt,
        "2차목표($)": round(close + (target - close) * 1.65, 2),
    }


def evaluate_us_stock(
    ticker: str,
    name: str,
    sector: str,
    frame: pd.DataFrame,
    config: USScannerConfig,
) -> dict[str, Any] | None:
    """Evaluate a single US stock OHLCV DataFrame against the selected scan config."""
    if frame is None or len(frame) < 40:
        return None

    if config.mode == "swing_3d":
        res = evaluate_3day_swing(frame, market="US")
        if res.score < config.min_confluence_score:
            return None
        if config.require_supertrend_bull and not res.supertrend_bull:
            return None
        if res.rsi14 > config.max_rsi or res.rvol < config.min_rvol:
            return None
        q_extra = _enrich_us_quant_metrics(
            frame,
            close=res.close,
            stop=res.stop_3d,
            target=res.target_3d,
            budget_usd=config.budget_usd,
        )
        return {
            "종목명": name,
            "티커": ticker,
            "섹터": sector,
            "현재가($)": round(res.close, 2),
            "등락률(%)": res.change_pct,
            "TV 점수": res.score,
            "셋업 유형": res.setup_type,
            **q_extra,
            "RSI(2)": res.rsi2,
            "기준봉":str(frame.index[-1])[:10], "거래량":float(frame.volume.iloc[-1]),
            "RVOL 환산":"장중 추정" if res.rvol_projected else "관측",
            "일목추세":"통과" if res.ichimoku_bull else "미통과",
            "+DI":res.plus_di, "-DI":res.minus_di, "ADX14":res.adx14,
            "RSI14": res.rsi14,
            "RVOL": res.rvol,
            "3일 기대폭(%)": res.expected_3d_move_pct,
            "추천손절($)": round(res.stop_3d, 2),
            "목표가($)": round(res.target_3d, 2),
            "추천 사유": res.reason,
            "차트": f"https://www.tradingview.com/chart/?symbol={ticker}",
        }

    result = analyze_tv_strategies(frame)
    enriched = result.enriched
    last = enriched.iloc[-1]
    prev = enriched.iloc[-2]
    rsi_val = float(last["rsi14"])
    rvol_val, _ = compute_effective_rvol(enriched, enriched["rvol"], market="US")
    prev_close = float(prev["close"])
    change_pct = ((result.close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0

    if config.mode == "pullback":
        recent_rsi_min = float(enriched["rsi14"].iloc[-5:].min())
        above_trend = result.close > float(last["ema55"])
        pullback_ok = recent_rsi_min <= config.max_rsi
        bounce_ok = result.close > float(last["open"]) and rsi_val > float(prev["rsi14"])
        if not (above_trend and pullback_ok and bounce_ok and rvol_val >= config.min_rvol):
            return None
    else:
        if result.confluence_score < config.min_confluence_score:
            return None
        if config.require_supertrend_bull and result.supertrend_direction != 1:
            return None
        if rsi_val > config.max_rsi or rvol_val < config.min_rvol:
            return None

    tags_text = " · ".join(result.active_tags[:3]) if result.active_tags else result.signals[0].headline
    risk = max(result.close - result.dynamic_stop, 1e-6)
    rr = (result.dynamic_target - result.close) / risk
    q_extra = _enrich_us_quant_metrics(
        frame,
        close=result.close,
        stop=result.dynamic_stop,
        target=result.dynamic_target,
        budget_usd=config.budget_usd,
    )
    return {
        "종목명": name,
        "티커": ticker,
        "섹터": sector,
        "현재가($)": round(result.close, 2),
        "등락률(%)": round(change_pct, 2),
        "TV 점수": result.confluence_score,
        "셋업 유형": result.grade.split(" ", 1)[0],
        **q_extra,
        "기준봉":str(frame.index[-1])[:10], "거래량":float(frame.volume.iloc[-1]),
        "RSI14": round(rsi_val, 1),
        "RVOL": round(rvol_val, 2),
        "3일 기대폭(%)": round(((result.dynamic_target - result.close) / result.close) * 100.0, 1),
        "추천손절($)": round(result.dynamic_stop, 2),
        "목표가($)": round(result.dynamic_target, 2),
        "추천 사유": f"{tags_text} (손익비 {rr:.1f}:1)",
        "차트": f"https://www.tradingview.com/chart/?symbol={ticker}",
    }


def run_us_scanner(
    config: USScannerConfig | None = None,
    *,
    api: USMarketDataAPI | None = None,
    universe: tuple[tuple[str, str, str], ...] = US_SCAN_UNIVERSE,
) -> pd.DataFrame:
    """Scan US equities concurrently and return ranked candidates."""
    cfg = config or USScannerConfig()
    provider = api or USMarketDataAPI()

    targets = [
        item
        for item in universe
        if not cfg.sectors or item[2] in cfg.sectors
    ]
    if not targets:
        return pd.DataFrame()

    def _scan_one(item: tuple[str, str, str]) -> dict[str, Any] | None:
        ticker, name, sector = item
        try:
            frame = provider.get_daily_ohlcv(ticker, period=cfg.period)
            return evaluate_us_stock(ticker, name, sector, frame, cfg)
        except Exception as exc:
            LOGGER.warning("미국주식 스캔 제외(%s): %s", ticker, exc)
            return None

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
        for outcome in pool.map(_scan_one, targets):
            if outcome is not None:
                rows.append(outcome)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["TV 점수", "RVOL"],
        ascending=[False, False],
        kind="stable",
    ).reset_index(drop=True)


def format_us_scan_alert(results: pd.DataFrame) -> str:
    """Format US stock scan results for Telegram alert delivery."""
    if results.empty:
        return "[MinhoView] 미국주식 조건 충족 후보 종목이 없습니다."
    lines = [f"[MinhoView] 🇺🇸 미국주식 스캔 후보 ({len(results)}건)"]
    for _, row in results.head(10).iterrows():
        lines.append(
            f"\n{row['종목명']} ({row['티커']}) · TV {row['TV 점수']}점\n"
            f"현재가: ${row['현재가($)']:,.2f} ({row['등락률(%)']:+.2f}%) | RSI {row['RSI14']} | RVOL {row['RVOL']}x\n"
            f"손절: ${row['추천손절($)']:,.2f} | 목표: ${row['목표가($)']:,.2f}\n"
            f"사유: {row['추천 사유']}"
        )
    return "\n".join(lines)
