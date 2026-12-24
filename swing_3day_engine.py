"""Quantitative 3-trading-day swing scoring engine (market-agnostic).

Designed specifically for short-horizon 1~3 trading day swings (T+0 entry -> T+1~T+3 exit),
replacing rigid legacy conditions with a 5-factor 0~100 probability/quality score:
  1. Short-term trend & VWAP support (EMA8 / EMA20 / 20D VWAP)
  2. 3-day snapback / Connors RSI(2) & Close Location Value (IBS)
  3. Volatility contraction & micro-breakout (NR4 / TTM Squeeze / 3D high break)
  4. 3-day money flow & Relative Volume (RVOL / KR foreign+institution flow / OBV)
  5. 3-day expected range sweet spot (ATR14 * sqrt(3)) & tight asymmetric R:R
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tv_strategies import (
    _wilder_atr,
    _wilder_rsi,
    compute_squeeze_momentum,
    compute_supertrend,
    compute_vwap_ribbon,
    normalize_ohlcv_frame,
)


@dataclass(frozen=True)
class Swing3DayResult:
    score: int
    grade: str
    setup_type: str
    close: float
    change_pct: float
    rsi2: float
    rsi14: float
    rvol: float
    close_strength_pct: float
    expected_3d_move_pct: float
    stop_3d: float
    target_3d: float
    rr_ratio: float
    supertrend_bull: bool
    tags: tuple[str, ...]
    reason: str


def evaluate_3day_swing(
    frame: pd.DataFrame,
    *,
    foreign_3d_eok: float | None = None,
    institution_3d_eok: float | None = None,
) -> Swing3DayResult:
    """Score how suitable a stock is right now for a 3-trading-day swing (0~100)."""
    df = normalize_ohlcv_frame(frame)
    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]
    open_s = df["open"]
    vol_s = df["volume"]

    atr14_s = _wilder_atr(df, 14)
    rsi2_s = _wilder_rsi(close_s, 2)
    rsi14_s = _wilder_rsi(close_s, 14)
    ema8_s = close_s.ewm(span=8, adjust=False).mean()
    ema20_s = close_s.ewm(span=20, adjust=False).mean()
    st_df = compute_supertrend(df, period=10, multiplier=3.0)
    sqz_df = compute_squeeze_momentum(df)
    vwap_df = compute_vwap_ribbon(df, vwap_window=20)

    close = float(close_s.iloc[-1])
    prev_close = float(close_s.iloc[-2])
    open_p = float(open_s.iloc[-1])
    high_p = float(high_s.iloc[-1])
    low_p = float(low_s.iloc[-1])
    atr = float(atr14_s.iloc[-1]) if np.isfinite(atr14_s.iloc[-1]) and atr14_s.iloc[-1] > 0 else close * 0.02
    rsi2 = float(rsi2_s.iloc[-1]) if np.isfinite(rsi2_s.iloc[-1]) else 50.0
    prev_rsi2 = float(rsi2_s.iloc[-2]) if np.isfinite(rsi2_s.iloc[-2]) else 50.0
    min_rsi2_3d = float(rsi2_s.iloc[-4:-1].min()) if len(rsi2_s) >= 4 else rsi2
    rsi14 = float(rsi14_s.iloc[-1]) if np.isfinite(rsi14_s.iloc[-1]) else 50.0
    ema8 = float(ema8_s.iloc[-1])
    prev_ema8 = float(ema8_s.iloc[-2])
    ema20 = float(ema20_s.iloc[-1])
    vwap20 = float(vwap_df["vwap20"].iloc[-1])
    rvol = float(vwap_df["rvol"].iloc[-1])
    st_bull = int(st_df["supertrend_dir"].iloc[-1]) == 1

    change_pct = ((close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
    ret_3d_pct = ((close / float(close_s.iloc[-4])) - 1.0) * 100.0 if len(close_s) >= 4 and close_s.iloc[-4] > 0 else 0.0
    bar_range = max(high_p - low_p, 1e-9)
    close_strength = (close - low_p) / bar_range  # IBS / Close Location Value (0~1)
    close_strength_pct = close_strength * 100.0

    tags: list[str] = []

    # 1. Short-term Trend & Institutional Support (20 pts)
    f1 = 0
    if close > ema20:
        f1 += 8
    elif close >= ema20 * 0.985:
        f1 += 4
    if ema8 > ema20 or ema8 > prev_ema8:
        f1 += 6
    if close > vwap20:
        f1 += 6
        tags.append("VWAP 상회")
    f1 = min(20, f1)

    # 2. 3-Day Snapback / Connors RSI(2) & Intraday Close Strength (20 pts)
    f2 = 0
    high_10d = float(high_s.iloc[-11:-1].max()) if len(high_s) >= 11 else float(high_s.iloc[:-1].max())
    pullback_from_high = (high_10d - float(low_s.iloc[-4:].min())) / high_10d * 100.0 if high_10d > 0 else 0.0
    snapback_hit = False
    if min_rsi2_3d <= 30.0 and rsi2 > prev_rsi2 and close >= open_p:
        f2 += 10
        snapback_hit = True
        tags.append(f"RSI(2) 스냅백")
    elif 1.5 <= pullback_from_high <= 9.0 and close > open_p and close > prev_close:
        f2 += 8
        snapback_hit = True
        tags.append("3일 눌림 반등")
    elif close > open_p and close > prev_close:
        f2 += 5

    if close_strength >= 0.65 and close >= open_p:
        f2 += 6
        tags.append(f"종가강도 {close_strength_pct:.0f}%")
    elif close_strength >= 0.50:
        f2 += 3

    # Guard against chasing already parabolic moves (bad for next 3 days!)
    if ret_3d_pct < 12.0 and rsi14 <= 72.0:
        f2 += 4
    elif ret_3d_pct >= 18.0 or rsi14 >= 82.0:
        f2 = max(0, f2 - 6)
    f2 = min(20, f2)

    # 3. Volatility Contraction (NR4 / Squeeze) & 3-Day Breakout Energy (20 pts)
    f3 = 0
    recent_ranges = (high_s - low_s).iloc[-5:-1]
    had_contraction = bool((recent_ranges.min() <= atr * 0.85) or sqz_df["squeeze_on"].iloc[-5:].any())
    prior_3d_high = float(high_s.iloc[-4:-1].max()) if len(high_s) >= 4 else high_p
    micro_breakout = close > prior_3d_high
    sqz_mom = float(sqz_df["squeeze_mom"].iloc[-1]) if np.isfinite(sqz_df["squeeze_mom"].iloc[-1]) else 0.0
    prev_sqz_mom = float(sqz_df["squeeze_mom"].iloc[-2]) if np.isfinite(sqz_df["squeeze_mom"].iloc[-2]) else 0.0

    if had_contraction and (micro_breakout or sqz_mom > prev_sqz_mom):
        f3 += 11
        tags.append("변동성 응축 돌파")
    elif had_contraction:
        f3 += 6
    elif micro_breakout:
        f3 += 7
        tags.append("3일 고점 돌파")

    if st_bull:
        f3 += 6
    if sqz_mom > prev_sqz_mom:
        f3 += 3
    f3 = min(20, f3)

    # 4. 3-Day Money Flow & Volume Ignition (20 pts)
    f4 = 0
    if rvol >= 1.4 and close >= open_p:
        f4 += 10
        tags.append(f"RVOL {rvol:.1f}x")
    elif rvol >= 1.1 and close >= open_p:
        f4 += 7
    elif float(vol_s.iloc[-1]) > float(vol_s.iloc[-2]):
        f4 += 4

    if foreign_3d_eok is not None or institution_3d_eok is not None:
        f_val = float(foreign_3d_eok or 0.0)
        i_val = float(institution_3d_eok or 0.0)
        if f_val > 0 and i_val > 0:
            f4 += 10
            tags.append("3일 쌍끌이 수급")
        elif (f_val + i_val) > 0:
            f4 += 6
            tags.append("외인·기관 순유입")
    else:
        # OBV 3-day institutional accumulation proxy for US equities
        direction = np.sign(close_s.diff().fillna(0.0))
        obv = (direction * vol_s).cumsum()
        obv_rising_3d = len(obv) >= 4 and float(obv.iloc[-1]) > float(obv.iloc[-4])
        if obv_rising_3d and close > vwap20:
            f4 += 10
            tags.append("OBV 매집 유입")
        elif obv_rising_3d:
            f4 += 6
    f4 = min(20, f4)

    # 5. 3-Day Expected Range & Tight Asymmetric Risk/Reward (20 pts)
    expected_3d_move_pct = (atr * math.sqrt(3.0) / close) * 100.0 if close > 0 else 0.0
    atr_stop = close - 1.2 * atr
    recent_3d_low = float(low_s.iloc[-3:].min()) * 0.992
    stop_3d = max(atr_stop, recent_3d_low)
    if (close - stop_3d) < 0.75 * atr or stop_3d >= close * 0.992:
        stop_3d = atr_stop
    stop_3d = max(stop_3d, close * 0.88)
    risk = max(close - stop_3d, atr * 0.5)
    target_3d = close + max(1.8 * atr, risk * 1.55)
    rr_ratio = (target_3d - close) / risk

    f5 = 0
    if 3.0 <= expected_3d_move_pct <= 14.5:
        f5 += 12
    elif 2.0 <= expected_3d_move_pct < 3.0 or 14.5 < expected_3d_move_pct <= 19.0:
        f5 += 7
    else:
        f5 += 2

    if rr_ratio >= 1.5:
        f5 += 8
    elif rr_ratio >= 1.2:
        f5 += 5
    f5 = min(20, f5)

    total_score = int(min(100, f1 + f2 + f3 + f4 + f5))

    if snapback_hit and f2 >= 14:
        setup_type = "3일 눌림 스냅백"
    elif had_contraction and micro_breakout:
        setup_type = "3일 응축 돌파"
    elif st_bull and f1 >= 14 and f4 >= 14:
        setup_type = "단기 모멘텀 가속"
    else:
        setup_type = "단기 스윙 후보"

    if total_score >= 80:
        grade = "S (최적 3일 스윙)"
    elif total_score >= 68:
        grade = "A (우수 3일 스윙)"
    elif total_score >= 55:
        grade = "B (관심 3일 스윙)"
    else:
        grade = "C (보류)"

    top_tags = tuple(dict.fromkeys(tags))[:3]
    summary_tags = " · ".join(top_tags) if top_tags else setup_type
    reason = (
        f"{setup_type} | {summary_tags} · "
        f"3일 기대폭 ±{expected_3d_move_pct:.1f}% (손익비 {rr_ratio:.1f}:1 · 최대 3거래일)"
    )

    return Swing3DayResult(
        score=total_score,
        grade=grade,
        setup_type=setup_type,
        close=close,
        change_pct=round(change_pct, 2),
        rsi2=round(rsi2, 1),
        rsi14=round(rsi14, 1),
        rvol=round(rvol, 2),
        close_strength_pct=round(close_strength_pct, 1),
        expected_3d_move_pct=round(expected_3d_move_pct, 1),
        stop_3d=round(stop_3d, 4),
        target_3d=round(target_3d, 4),
        rr_ratio=round(rr_ratio, 2),
        supertrend_bull=st_bull,
        tags=top_tags,
        reason=reason,
    )
