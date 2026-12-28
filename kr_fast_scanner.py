"""Fast parallel 3-trading-day swing scanner for top 30 Korean leading stocks.

Works immediately during market hours without waiting for KRX EOD settlement
or requiring KRX_ID/KRX_PW login by combining yfinance daily OHLCV with
real-time 3-day foreign/institutional flows from kr_realtime_flow.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pandas as pd

from kr_realtime_flow import fetch_stock_realtime_flow
from quant_ml_engine import predict_symbol_ml
from swing_3day_engine import evaluate_3day_swing
from us_paper_trader import USMarketDataAPI

LOGGER = logging.getLogger(__name__)

KR_LEADER_UNIVERSE: tuple[tuple[str, str, str, str], ...] = (
    ("005930", "005930.KS", "삼성전자", "반도체"),
    ("000660", "000660.KS", "SK하이닉스", "반도체"),
    ("042700", "042700.KS", "한미반도체", "반도체"),
    ("005380", "005380.KS", "현대차", "자동차"),
    ("000270", "000270.KS", "기아", "자동차"),
    ("035420", "035420.KS", "NAVER", "플랫폼/AI"),
    ("035720", "035720.KS", "카카오", "플랫폼/AI"),
    ("373220", "373220.KS", "LG에너지솔루션", "2차전지"),
    ("006400", "006400.KS", "삼성SDI", "2차전지"),
    ("247540", "247540.KQ", "에코프로비엠", "2차전지"),
    ("207940", "207940.KS", "삼성바이오로직스", "바이오"),
    ("068270", "068270.KS", "셀트리온", "바이오"),
    ("196170", "196170.KQ", "알테오젠", "바이오"),
    ("141080", "141080.KQ", "리가켐바이오", "바이오"),
    ("028300", "028300.KQ", "HLB", "바이오"),
    ("012450", "012450.KS", "한화에어로스페이스", "방산/우주"),
    ("064350", "064350.KS", "현대로템", "방산/우주"),
    ("079550", "079550.KS", "LIG넥스원", "방산/우주"),
    ("329180", "329180.KS", "HD현대중공업", "조선/중공업"),
    ("010140", "010140.KS", "삼성중공업", "조선/중공업"),
    ("034020", "034020.KS", "두산에너빌리티", "원전/전력"),
    ("298040", "298040.KS", "효성중공업", "원전/전력"),
    ("010120", "010120.KS", "LS ELECTRIC", "원전/전력"),
    ("105560", "105560.KS", "KB금융", "금융"),
    ("055550", "055550.KS", "신한지주", "금융"),
    ("005490", "005490.KS", "POSCO홀딩스", "철강/소재"),
    ("010130", "010130.KS", "고려아연", "철강/소재"),
    ("259960", "259960.KS", "크래프톤", "게임/엔터"),
    ("352820", "352820.KS", "하이브", "게임/엔터"),
    ("003230", "003230.KS", "삼양식품", "소비재/식품"),
)


@dataclass(frozen=True)
class KRFast3DayConfig:
    min_score: int = 60
    require_positive_flow: bool = False
    min_rvol: float = 0.6
    sectors: tuple[str, ...] = ()
    period: str = "6mo"
    max_workers: int = 8
    budget_krw: float = 1_000_000.0
    require_ichimoku: bool = False
    require_dmi_adx: bool = False


def evaluate_kr_3day_stock(
    code: str,
    name: str,
    sector: str,
    frame: pd.DataFrame,
    config: KRFast3DayConfig,
    *,
    foreign_3d_eok: float = 0.0,
    institution_3d_eok: float = 0.0,
) -> dict[str, Any] | None:
    if frame is None or len(frame) < 40:
        return None
    res = evaluate_3day_swing(
        frame,
        foreign_3d_eok=foreign_3d_eok,
        institution_3d_eok=institution_3d_eok,
        market="KR",
    )
    if res.score < config.min_score:
        return None
    if config.require_ichimoku and not res.ichimoku_bull:
        return None
    if config.require_dmi_adx and not res.dmi_bull:
        return None
    if res.rvol < config.min_rvol:
        return None
    if config.require_positive_flow and (foreign_3d_eok + institution_3d_eok) <= 0:
        return None

    sepa_label = "—"
    ml_prob_pct: float | None = None
    kelly_weight_pct: float | None = None
    rec_qty = 0
    rec_amount = 0
    try:
        ml_info = predict_symbol_ml(
            "KRX",
            frame,
            rr_ratio=res.rr_ratio,
            budget=config.budget_krw,
            entry_price=res.close,
        )
        sepa = ml_info.get("minervini_sepa") or {}
        if sepa:
            sepa_label = f"{sepa.get('passed', 0)}/{sepa.get('total', 8)}"
        ml_prob_pct = ml_info.get("win_prob_pct")
        ks = ml_info.get("kelly_sizing") or {}
        kelly_weight_pct = ks.get("recommended_weight_pct")
        rec_qty = int(ks.get("recommended_qty") or 0)
        rec_amount = int(round(float(ks.get("recommended_amount") or 0.0)))
    except Exception:
        pass

    target_2 = int(round(res.close + (res.target_3d - res.close) * 1.65))
    return {
        "종목명": name,
        "티커": code,
        "섹터": sector,
        "현재가": int(round(res.close)),
        "등락률(%)": res.change_pct,
        "3일 점수": res.score,
        "셋업 유형": res.setup_type,
        "SEPA": sepa_label,
        "ML 승률(%)": ml_prob_pct,
        "Half-Kelly(%)": kelly_weight_pct,
        "추천 주수": rec_qty,
        "추천 금액": rec_amount,
        "RSI(2)": res.rsi2,
        "RVOL": res.rvol,
        "일목추세": "통과" if res.ichimoku_bull else "미통과",
        "+DI": res.plus_di,
        "-DI": res.minus_di,
        "ADX14": res.adx14,
        "3일 기대폭(%)": res.expected_3d_move_pct,
        "3일 외인(억)": round(foreign_3d_eok, 1),
        "3일 기관(억)": round(institution_3d_eok, 1),
        "추천손절": int(round(res.stop_3d)),
        "3일목표가": int(round(res.target_3d)),
        "2차목표가": target_2,
        "추천 사유": res.reason,
        "차트": f"https://www.tradingview.com/chart/?symbol=KRX:{code}",
    }


def _estimate_3d_flow_and_price(code: str, fallback_price: float) -> tuple[float, float, float | None]:
    """Fetch recent 3-trading-day foreign/institution net buy (억원) and live price."""
    try:
        stock_flow = fetch_stock_realtime_flow(code, limit=3)
        live_price = stock_flow.price if (stock_flow.price is not None and stock_flow.price > 0) else None
        if not stock_flow.rows:
            return 0.0, 0.0, live_price
        f_won = sum(r.foreign_qty * (r.close or fallback_price) for r in stock_flow.rows[:3])
        i_won = sum(r.institution_qty * (r.close or fallback_price) for r in stock_flow.rows[:3])
        return round(f_won / 100_000_000.0, 1), round(i_won / 100_000_000.0, 1), live_price
    except Exception:
        return 0.0, 0.0, None


def _estimate_3d_flow_eok(code: str, fallback_price: float) -> tuple[float, float]:
    """Estimate recent 3-trading-day foreign & institution net buy (억원)."""
    f_eok, i_eok, _ = _estimate_3d_flow_and_price(code, fallback_price)
    return f_eok, i_eok


def run_kr_fast_3day_scanner(
    config: KRFast3DayConfig | None = None,
    *,
    api: USMarketDataAPI | None = None,
    flow_estimator: Any | None = None,
    universe: tuple[tuple[str, str, str, str], ...] = KR_LEADER_UNIVERSE,
) -> pd.DataFrame:
    cfg = config or KRFast3DayConfig()
    provider = api or USMarketDataAPI()

    targets = [
        item for item in universe if not cfg.sectors or item[3] in cfg.sectors
    ]
    if not targets:
        return pd.DataFrame()

    def _scan_one(item: tuple[str, str, str, str]) -> dict[str, Any] | None:
        code, yf_symbol, name, sector = item
        try:
            frame = provider.get_daily_ohlcv(yf_symbol, period=cfg.period)
            if frame is None or len(frame) < 40:
                return None
            frame = frame.copy()
            last_close = float(frame["close"].iloc[-1])
            if flow_estimator is not None:
                f_eok, i_eok = flow_estimator(code, last_close)
                live_price = None
            else:
                f_eok, i_eok, live_price = _estimate_3d_flow_and_price(code, last_close)
            if live_price is not None and live_price > 0:
                last_idx = frame.index[-1]
                frame.at[last_idx, "close"] = live_price
                if live_price > float(frame.at[last_idx, "high"]):
                    frame.at[last_idx, "high"] = live_price
                if live_price < float(frame.at[last_idx, "low"]):
                    frame.at[last_idx, "low"] = live_price
            return evaluate_kr_3day_stock(
                code,
                name,
                sector,
                frame,
                cfg,
                foreign_3d_eok=f_eok,
                institution_3d_eok=i_eok,
            )
        except Exception as exc:
            LOGGER.warning("한국 주도주 3일 스윙 스캔 제외(%s): %s", code, exc)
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
        by=["3일 점수", "3일 외인(억)"],
        ascending=[False, False],
        kind="stable",
    ).reset_index(drop=True)


def format_kr_3day_alert(results: pd.DataFrame) -> str:
    if results.empty:
        return "[MinhoView] 🇰🇷 한국주식 3거래일 스윙 조건 충족 종목이 없습니다."
    lines = [f"[MinhoView] 🇰🇷 한국주식 3일 스윙 후보 ({len(results)}건)"]
    for _, row in results.head(10).iterrows():
        lines.append(
            f"\n{row['종목명']} ({row['티커']}) · 3일 점수 {row['3일 점수']}점 ({row['셋업 유형']})\n"
            f"현재가: {row['현재가']:,}원 ({row['등락률(%)']:+.2f}%) | 3일 수급 외인 {row['3일 외인(억)']:+,.0f}억 / 기관 {row['3일 기관(억)']:+,.0f}억\n"
            f"손절: {row['추천손절']:,}원 | 3일 목표: {row['3일목표가']:,}원\n"
            f"사유: {row['추천 사유']}"
        )
    return "\n".join(lines)
