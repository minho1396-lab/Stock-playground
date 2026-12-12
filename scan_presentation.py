"""Presentation helpers for scanner results shown in the Streamlit UI."""

from __future__ import annotations

import math

import pandas as pd

REQUIRED_SCAN_COLUMNS = (
    "티커",
    "현재가",
    "RSI14",
    "외인(억)",
    "기관(억)",
    "추천손절(-2ATR)",
    "1차익절(+3ATR)",
)
REASON_COLUMN = "추천 사유"
CHART_COLUMN = "차트"


def _flow_reason(label: str, value: float) -> str:
    if value > 0:
        action = "순매수"
    elif value < 0:
        action = "순매도"
    else:
        action = "중립"
    return f"{label} {value:+,.0f}억 {action}"


def _rsi_reason(value: float) -> str:
    if value <= 30:
        return "과매도"
    if value <= 45:
        return "눌림·반등 구간"
    if value < 70:
        return "중립 구간"
    return "과열 구간"


def _recommendation_reason(row: pd.Series) -> str:
    close = float(row["현재가"])
    rsi = float(row["RSI14"])
    foreign = float(row["외인(억)"])
    institution = float(row["기관(억)"])
    stop = float(row["추천손절(-2ATR)"])
    target = float(row["1차익절(+3ATR)"])
    if not all(
        math.isfinite(value)
        for value in (close, rsi, foreign, institution, stop, target)
    ):
        raise ValueError("추천 사유에 사용할 스캔 값이 유효하지 않습니다.")
    if close <= 0:
        raise ValueError("현재가가 0 이하라 추천 사유를 만들 수 없습니다.")

    levels = "목표·손절가 기준을 확인할 수 없음"
    risk = close - stop
    reward = target - close
    if close > 0 and risk > 0 and reward > 0:
        reward_pct = reward / close * 100
        risk_pct = risk / close * 100
        risk_reward = reward / risk
        levels = (
            f"목표 +{reward_pct:.1f}% / 손절 -{risk_pct:.1f}% "
            f"(손익비 {risk_reward:.2f}:1)"
        )

    return (
        f"{_flow_reason('외인', foreign)} · "
        f"{_flow_reason('기관', institution)}; "
        f"RSI14 {rsi:.1f} ({_rsi_reason(rsi)}); {levels}."
    )


def add_scan_presentation_columns(results: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_SCAN_COLUMNS if column not in results]
    if not results.empty and missing:
        raise ValueError(
            f"추천 사유 생성에 필요한 스캔 열이 없습니다: {', '.join(missing)}"
        )

    presented = results.drop(
        columns=[REASON_COLUMN, CHART_COLUMN],
        errors="ignore",
    ).copy()
    if presented.empty:
        presented[REASON_COLUMN] = pd.Series(dtype="string")
        presented[CHART_COLUMN] = pd.Series(dtype="string")
        return presented

    presented[REASON_COLUMN] = presented.apply(_recommendation_reason, axis=1)
    presented[CHART_COLUMN] = presented["티커"].map(
        lambda ticker: (
            "https://www.tradingview.com/chart/?symbol=KRX:"
            f"{str(ticker).zfill(6)}"
        )
    )
    return presented
