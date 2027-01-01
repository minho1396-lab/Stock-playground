"""Verified Institutional Quant Criteria & Purged Walk-Forward ML Engine.

Built directly from verified open-source GitHub repositories & academic/quant literature:
  1. Marcos López de Prado, *Advances in Financial Machine Learning* (Wiley, 2018)
     - Triple-Barrier Labeling (Ch. 3): volatility-scaled TP/SL + vertical time expiry
     - Meta-Labeling (Ch. 3): ML model predicts P(win) to filter setups & size bets
     - Purged Walk-Forward CV with Embargo (Ch. 7/12): zero label-overlap leakage
     - Reference repos: github.com/BlackArbsCEO/Adv_Fin_ML_Exercises, github.com/boyboi86/AFML
  2. Microsoft Qlib — Alpha158 Factor Library (github.com/microsoft/qlib)
     - 30 stationary, scale-invariant OHLCV factors (KBAR, ROC, MA, STD, RSV, CORR + Momentum)
  3. Mark Minervini — SEPA 8-Point Stage-2 Trend Template
  4. Larry Connors — RSI(2) Quantitative Mean Reversion
  5. Freqtrade / FreqAI (github.com/freqtrade/freqtrade)
     - Periodic GBDT retraining + Dissimilarity Index (DI) out-of-distribution guard
  6. Fractional Kelly Criterion + Volatility Targeting (Thorp / Carver / AFML Ch. 10)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from functools import lru_cache
import inspect
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except Exception:
    LGBMClassifier = None  # type: ignore[assignment]
    HAS_LIGHTGBM = False

from tv_strategies import _wilder_atr, _wilder_rsi, normalize_ohlcv_frame

LOGGER = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "data" / "quant_models"

# ---------------------------------------------------------------------------
# Verified Open-Source GitHub & Institutional References
# ---------------------------------------------------------------------------
VERIFIED_QUANT_SOURCES: tuple[dict[str, str], ...] = (
    {
        "id": "afml",
        "name": "Marcos López de Prado (AFML)",
        "repo": "BlackArbsCEO/Adv_Fin_ML_Exercises · boyboi86/AFML",
        "url": "https://github.com/BlackArbsCEO/Adv_Fin_ML_Exercises",
        "applied": "Triple-Barrier 라벨링 · Meta-Labeling · Purged Walk-Forward CV(엠바고 누수 차단)",
    },
    {
        "id": "qlib",
        "name": "Microsoft Qlib (Alpha158 · LightGBM)",
        "repo": "microsoft/qlib",
        "url": "https://github.com/microsoft/qlib",
        "applied": "30개 정상성 알파 팩터 + 6개 CSRank + 6개 거시·레짐 팩터(총 42) + LightGBM 앙상블",
    },
    {
        "id": "freqai",
        "name": "Freqtrade / FreqAI",
        "repo": "freqtrade/freqtrade",
        "url": "https://github.com/freqtrade/freqtrade",
        "applied": "주간 자동 GBDT/LightGBM 재학습 + Dissimilarity Index(DI) 시장 이상치(OOD) 경보",
    },
    {
        "id": "sepa_rsi2",
        "name": "Minervini SEPA · TradingAgents",
        "repo": "TauricResearch/TradingAgents · Connors RSI(2)",
        "url": "https://github.com/TauricResearch/TradingAgents",
        "applied": "SEPA 8항목 · RSI(2) · Half-Kelly 비중 + Gemini 3.5 멀티에이전트(기술·리스크·거시) 합의",
    },
)

# Curated liquid training universes per market (2Y history -> thousands of clean Triple-Barrier samples)
TRAINING_UNIVERSES: dict[str, tuple[tuple[str, str], ...]] = {
    "US": (
        ("SPY", "S&P 500 ETF"),
        ("QQQ", "Nasdaq 100 ETF"),
        ("NVDA", "NVIDIA"),
        ("AAPL", "Apple"),
        ("MSFT", "Microsoft"),
        ("AMZN", "Amazon"),
        ("META", "Meta"),
        ("GOOGL", "Alphabet"),
        ("TSLA", "Tesla"),
        ("AMD", "AMD"),
        ("AVGO", "Broadcom"),
        ("NFLX", "Netflix"),
        ("PLTR", "Palantir"),
        ("JPM", "JPMorgan"),
        ("LLY", "Eli Lilly"),
        ("XOM", "ExxonMobil"),
    ),
    "KRX": (
        ("005930.KS", "삼성전자"),
        ("000660.KS", "SK하이닉스"),
        ("005380.KS", "현대차"),
        ("000270.KS", "기아"),
        ("035420.KS", "NAVER"),
        ("035720.KS", "카카오"),
        ("373220.KS", "LG에너지솔루션"),
        ("207940.KS", "삼성바이오로직스"),
        ("068270.KS", "셀트리온"),
        ("012450.KS", "한화에어로스페이스"),
        ("064350.KS", "현대로템"),
        ("329180.KS", "HD현대중공업"),
        ("034020.KS", "두산에너빌리티"),
        ("105560.KS", "KB금융"),
        ("005490.KS", "POSCO홀딩스"),
        ("196170.KQ", "알테오젠"),
    ),
    "UPBIT": (
        ("KRW-BTC", "비트코인"),
        ("KRW-ETH", "이더리움"),
        ("KRW-SOL", "솔라나"),
        ("KRW-XRP", "리플"),
        ("KRW-DOGE", "도지코인"),
        ("KRW-ADA", "에이다"),
        ("KRW-AVAX", "아발란체"),
        ("KRW-LINK", "체인링크"),
        ("KRW-SUI", "수이"),
        ("KRW-ETC", "이더리움클래식"),
        ("KRW-BCH", "비트코인캐시"),
        ("KRW-TRX", "트론"),
    ),
}

# Feature catalog with Qlib Alpha158 group & human-readable Korean labels
QLIB_FEATURE_CATALOG: tuple[tuple[str, str, str], ...] = (
    # Group 1: KBAR (Qlib Alpha158 Candle Geometry)
    ("kmid", "KBAR", "캔들 몸통 비율 (KMID)"),
    ("klen", "KBAR", "일중 변동폭 (KLEN)"),
    ("kup", "KBAR", "윗꼬리 저항 비율 (KUP)"),
    ("klow", "KBAR", "아랫꼬리 지지 비율 (KLOW)"),
    ("ksft", "KBAR", "종가 위치 강도 (IBS/KSFT)"),
    # Group 2: ROC (Qlib Alpha158 Multi-Horizon Momentum)
    ("roc_3", "ROC", "3일 수익률 (ROC3)"),
    ("roc_5", "ROC", "5일 수익률 (ROC5)"),
    ("roc_10", "ROC", "10일 수익률 (ROC10)"),
    ("roc_20", "ROC", "20일 수익률 (ROC20)"),
    ("roc_60", "ROC", "60일 추세 수익률 (ROC60)"),
    # Group 3: MA (Qlib Alpha158 Moving Average Disparity)
    ("ma5_ratio", "MA", "5일선 이격도 (MA5)"),
    ("ma10_ratio", "MA", "10일선 이격도 (MA10)"),
    ("ma20_ratio", "MA", "20일선 이격도 (MA20)"),
    ("ma60_ratio", "MA", "60일선 이격도 (MA60)"),
    ("ema20_60_gap", "MA", "EMA 20/60 추세 괴리"),
    # Group 4: STD / Volatility Regime
    ("std_5", "STD", "5일 수익률 변동성 (STD5)"),
    ("std_20", "STD", "20일 수익률 변동성 (STD20)"),
    ("atr14_pct", "STD", "ATR(14) 대비 가격 변동률"),
    ("vol_contraction", "STD", "변동성 응축 비율 (STD5/STD20)"),
    # Group 5: RSV (Qlib Alpha158 Stochastic Range Position)
    ("rsv_5", "RSV", "5일 가격 위치 (RSV5)"),
    ("rsv_20", "RSV", "20일 가격 위치 (RSV20)"),
    ("rsv_60", "RSV", "60일 가격 위치 (RSV60)"),
    # Group 6: CORR / Volume / Technical Oscillators
    ("corr_cv_10", "CORR", "10일 가격-거래량 상관계수"),
    ("corr_cv_20", "CORR", "20일 가격-거래량 상관계수"),
    ("rvol_20", "FLOW", "20일 평균 대비 상대거래량 (RVOL)"),
    ("vwap20_dist", "FLOW", "20일 VWAP 이격률"),
    ("rsi2_norm", "OSC", "Connors RSI(2)"),
    ("rsi14_norm", "OSC", "Wilder RSI(14)"),
    ("macd_hist_atr", "OSC", "ATR 정규화 MACD 히스토그램"),
    ("adx14_norm", "OSC", "추세 강도 ADX(14)"),
)

# Group 7: Qlib CSRank Cross-Sectional & Market Regime Factors (computed strictly per calendar date t)
REGIME_FEATURE_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("cs_roc_20_rank", "CSRANK", "시장 내 20일 상대강도 순위 (RS)"),
    ("cs_roc_60_rank", "CSRANK", "시장 내 60일 추세 순위 (RS60)"),
    ("cs_vol_rank", "CSRANK", "시장 내 저변동성 순위 (Low-Vol)"),
    ("cs_rsi2_rank", "CSRANK", "시장 내 단기 RSI(2) 순위"),
    ("mkt_breadth_ma20", "REGIME", "시장 20일선 상회 종목 비중"),
    ("mkt_roc_20", "REGIME", "시장 평균 20일 추세 수익률"),
)

# Group 8: Cross-Asset & Macro Regime Factors (strictly causal, zero lookahead)
MACRO_FEATURE_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("macro_bench_roc_20", "MACRO", "벤치마크 20일 추세 (SPY/KOSPI/BTC)"),
    ("macro_bench_ma20_ratio", "MACRO", "벤치마크 20일선 이격률"),
    ("macro_rel_strength_20", "MACRO", "벤치마크 대비 20일 초과수익 (Alpha)"),
    ("macro_beta_corr_20", "MACRO", "벤치마크 20일 동조화 상관계수"),
    ("macro_global_roc_20", "MACRO", "글로벌 위험선호·로테이션 20일 추세"),
    ("macro_stress_z", "MACRO", "시장 스트레스·환율·변동성 Z-Score"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(item[0] for item in QLIB_FEATURE_CATALOG)
ALL_MODEL_FEATURES: tuple[str, ...] = (
    FEATURE_NAMES
    + tuple(item[0] for item in REGIME_FEATURE_CATALOG)
    + tuple(item[0] for item in MACRO_FEATURE_CATALOG)
)
FEATURE_META: dict[str, tuple[str, str]] = {
    name: (group, label)
    for name, group, label in (QLIB_FEATURE_CATALOG + REGIME_FEATURE_CATALOG + MACRO_FEATURE_CATALOG)
}


@dataclass(frozen=True)
class QuantMLConfig:
    pt_atr_mult: float = 2.0
    sl_atr_mult: float = 1.6
    max_holding_bars: int = 7
    round_trip_cost: float = 0.0020
    n_folds: int = 4
    embargo_days: int = 3
    min_train_fraction: float = 0.45
    lgbm_weight: float = 0.35
    rf_weight: float = 0.30
    hgb_weight: float = 0.15
    decision_threshold: float = 0.52
    meta_labeling_only: bool = True
    random_state: int = 42


def _normalize_market_key(market: str) -> str:
    m = str(market or "US").strip().upper()
    if m in {"KR", "KRX", "KOSPI", "KOSDAQ"}:
        return "KRX"
    if m in {"UPBIT", "CRYPTO", "COIN"}:
        return "UPBIT"
    return "US"


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    atr = _wilder_atr(df, period).replace(0.0, np.nan)
    up_move = high.diff()
    down_move = -low.diff()
    pos_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    neg_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    pos_di = 100.0 * pos_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    neg_di = 100.0 * neg_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    denom = (pos_di + neg_di).replace(0.0, np.nan)
    dx = 100.0 * (pos_di - neg_di).abs() / denom
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


# ---------------------------------------------------------------------------
# 1. Microsoft Qlib Alpha158-Inspired Stationary Feature Extractor
# ---------------------------------------------------------------------------
def extract_qlib_alpha_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract 30 strictly causal (point-in-time), scale-invariant Qlib/Quant features."""
    df = normalize_ohlcv_frame(frame)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float).clip(lower=0.0)

    eps = 1e-9
    open_safe = o.replace(0.0, np.nan)
    close_safe = c.replace(0.0, np.nan)
    hl_range = (h - l).clip(lower=eps)
    ret_1d = c.pct_change()

    # KBAR (Qlib Alpha158 candle structure)
    kmid = (c - o) / open_safe
    klen = (h - l) / open_safe
    kup = (h - np.maximum(o, c)) / open_safe
    klow = (np.minimum(o, c) - l) / open_safe
    ksft = (c - l) / hl_range  # Close Location Value / IBS in [0, 1]

    # ROC (Multi-horizon momentum)
    roc_3 = c.pct_change(3)
    roc_5 = c.pct_change(5)
    roc_10 = c.pct_change(10)
    roc_20 = c.pct_change(20)
    roc_60 = c.pct_change(60)

    # MA disparity & EMA trend gap
    ma5 = c.rolling(5, min_periods=5).mean()
    ma10 = c.rolling(10, min_periods=10).mean()
    ma20 = c.rolling(20, min_periods=20).mean()
    ma60 = c.rolling(60, min_periods=40).mean()
    ema20 = c.ewm(span=20, adjust=False, min_periods=15).mean()
    ema60 = c.ewm(span=60, adjust=False, min_periods=35).mean()

    ma5_ratio = (c / ma5.replace(0.0, np.nan)) - 1.0
    ma10_ratio = (c / ma10.replace(0.0, np.nan)) - 1.0
    ma20_ratio = (c / ma20.replace(0.0, np.nan)) - 1.0
    ma60_ratio = (c / ma60.replace(0.0, np.nan)) - 1.0
    ema20_60_gap = (ema20 - ema60) / close_safe

    # STD / ATR volatility regime & contraction
    std_5 = ret_1d.rolling(5, min_periods=5).std()
    std_20 = ret_1d.rolling(20, min_periods=15).std()
    atr14 = _wilder_atr(df, 14)
    atr14_pct = atr14 / close_safe
    vol_contraction = (std_5 / std_20.replace(0.0, np.nan)).clip(0.0, 5.0)

    # RSV (Stochastic relative position in rolling High-Low window)
    def _rsv(win: int) -> pd.Series:
        llv = l.rolling(win, min_periods=max(3, win // 2)).min()
        hhv = h.rolling(win, min_periods=max(3, win // 2)).max()
        return ((c - llv) / (hhv - llv + eps)).clip(0.0, 1.0)

    rsv_5 = _rsv(5)
    rsv_20 = _rsv(20)
    rsv_60 = _rsv(60)

    # CORR (Price vs log-volume rolling correlation) & Volume / VWAP flow
    log_v = np.log1p(v)
    corr_cv_10 = c.rolling(10, min_periods=8).corr(log_v).fillna(0.0).clip(-1.0, 1.0)
    corr_cv_20 = c.rolling(20, min_periods=15).corr(log_v).fillna(0.0).clip(-1.0, 1.0)
    vol_ma20 = v.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    rvol_20 = (v / vol_ma20).fillna(1.0).clip(0.0, 10.0)
    typical_p = (h + l + c) / 3.0
    vwap_num = (typical_p * v).rolling(20, min_periods=10).sum()
    vwap_den = v.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    vwap20 = (vwap_num / vwap_den).fillna(ma20)
    vwap20_dist = (c / vwap20.replace(0.0, np.nan)) - 1.0

    # Oscillators (Connors RSI2, Wilder RSI14, ATR-normalized MACD Hist, ADX14)
    rsi2_norm = _wilder_rsi(c, 2) / 100.0
    rsi14_norm = _wilder_rsi(c, 14) / 100.0
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_hist = macd - macd.ewm(span=9, adjust=False).mean()
    macd_hist_atr = (macd_hist / atr14.replace(0.0, np.nan)).clip(-5.0, 5.0)
    adx14_norm = (_compute_adx(df, 14) / 100.0).clip(0.0, 1.0)

    feat_df = pd.DataFrame(
        {
            "kmid": kmid,
            "klen": klen,
            "kup": kup,
            "klow": klow,
            "ksft": ksft,
            "roc_3": roc_3,
            "roc_5": roc_5,
            "roc_10": roc_10,
            "roc_20": roc_20,
            "roc_60": roc_60,
            "ma5_ratio": ma5_ratio,
            "ma10_ratio": ma10_ratio,
            "ma20_ratio": ma20_ratio,
            "ma60_ratio": ma60_ratio,
            "ema20_60_gap": ema20_60_gap,
            "std_5": std_5,
            "std_20": std_20,
            "atr14_pct": atr14_pct,
            "vol_contraction": vol_contraction,
            "rsv_5": rsv_5,
            "rsv_20": rsv_20,
            "rsv_60": rsv_60,
            "corr_cv_10": corr_cv_10,
            "corr_cv_20": corr_cv_20,
            "rvol_20": rvol_20,
            "vwap20_dist": vwap20_dist,
            "rsi2_norm": rsi2_norm,
            "rsi14_norm": rsi14_norm,
            "macd_hist_atr": macd_hist_atr,
            "adx14_norm": adx14_norm,
        },
        index=df.index,
    )
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan)
    return feat_df


# ---------------------------------------------------------------------------
# 2. Marcos López de Prado Triple-Barrier Method (AFML Ch. 3)
# ---------------------------------------------------------------------------
def generate_triple_barrier_labels(
    frame: pd.DataFrame,
    *,
    pt_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.2,
    max_holding_bars: int = 5,
    round_trip_cost: float = 0.0025,
) -> pd.DataFrame:
    """Path-aware Triple-Barrier labels with next-bar entry and exact exit timestamp t1.

    Strictly avoids lookahead bias:
      - Features are computed at bar i close.
      - Simulated entry executes at bar i+1 open.
      - Upper TP barrier = entry + pt_atr_mult * ATR14[i]
      - Lower SL barrier = entry - sl_atr_mult * ATR14[i]
      - Vertical barrier = bar i + max_holding_bars close
      - Conservative intrabar priority: SL checked before TP if both touched in same bar.
    """
    df = normalize_ohlcv_frame(frame)
    n = len(df)
    if n < max_holding_bars + 25:
        return pd.DataFrame(
            columns=["event_date", "exit_date", "entry_price", "exit_price", "net_return", "barrier", "label"]
        )

    atr = _wilder_atr(df, 14).to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    dates = pd.DatetimeIndex(df.index).tz_localize(None)

    rows: list[dict[str, Any]] = []
    # Need at least 20 warmup bars and max_holding_bars future bars for clean resolution
    for i in range(20, n - max_holding_bars - 1):
        atr_i = atr[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue
        entry_idx = i + 1
        entry_p = opens[entry_idx]
        if not np.isfinite(entry_p) or entry_p <= 0:
            continue

        tp_level = entry_p + pt_atr_mult * atr_i
        sl_level = max(entry_p * 0.5, entry_p - sl_atr_mult * atr_i)
        last_idx = min(n - 1, entry_idx + max_holding_bars - 1)

        exit_idx = last_idx
        exit_p = closes[last_idx]
        barrier = "TIME"

        for j in range(entry_idx, last_idx + 1):
            # Gap check on bars after entry
            if j > entry_idx:
                if opens[j] <= sl_level:
                    exit_idx, exit_p, barrier = j, opens[j], "SL"
                    break
                if opens[j] >= tp_level:
                    exit_idx, exit_p, barrier = j, opens[j], "TP"
                    break
            # Conservative intrabar ordering: stop checked before target
            if lows[j] <= sl_level:
                exit_idx, exit_p, barrier = j, sl_level, "SL"
                break
            if highs[j] >= tp_level:
                exit_idx, exit_p, barrier = j, tp_level, "TP"
                break

        net_ret = (exit_p / entry_p) - 1.0 - round_trip_cost
        label = 1 if (barrier == "TP" or (barrier == "TIME" and net_ret > 0.002)) else 0
        rows.append(
            {
                "bar_pos": i,
                "event_date": dates[i],
                "exit_date": dates[exit_idx],
                "entry_price": float(entry_p),
                "exit_price": float(exit_p),
                "net_return": float(net_ret),
                "barrier": barrier,
                "label": int(label),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.set_index("bar_pos")
    return out


# ---------------------------------------------------------------------------
# 3. Verified Institutional Criteria: Minervini SEPA + Connors RSI(2) + Kelly/Vol
# ---------------------------------------------------------------------------
def evaluate_minervini_sepa(frame: pd.DataFrame) -> dict[str, Any]:
    """Mark Minervini 8-point SEPA Stage-2 Trend Template evaluation."""
    df = normalize_ohlcv_frame(frame)
    c = df["close"].astype(float)
    n = len(c)
    close = float(c.iloc[-1])

    w50 = min(50, max(20, n // 3))
    w150 = min(150, max(40, int(n * 0.65)))
    w200 = min(200, max(50, int(n * 0.85)))
    w52 = min(252, n)

    sma50 = float(c.rolling(w50, min_periods=max(10, w50 // 2)).mean().iloc[-1])
    sma150 = float(c.rolling(w150, min_periods=max(20, w150 // 2)).mean().iloc[-1])
    sma200_s = c.rolling(w200, min_periods=max(25, w200 // 2)).mean()
    sma200 = float(sma200_s.iloc[-1])
    sma200_prev = float(sma200_s.iloc[max(0, n - 21)]) if n > 21 else float(sma200_s.dropna().iloc[0])

    low_52w = float(df["low"].tail(w52).min())
    high_52w = float(df["high"].tail(w52).max())
    above_low_pct = ((close / low_52w) - 1.0) * 100.0 if low_52w > 0 else 0.0
    from_high_pct = ((close / high_52w) - 1.0) * 100.0 if high_52w > 0 else 0.0

    checks = [
        ("현재가 > SMA50", bool(close > sma50), f"{close:,.2f} vs {sma50:,.2f}"),
        ("현재가 > SMA150", bool(close > sma150), f"{close:,.2f} vs {sma150:,.2f}"),
        ("현재가 > SMA200", bool(close > sma200), f"{close:,.2f} vs {sma200:,.2f}"),
        ("SMA50 > SMA150", bool(sma50 > sma150), f"{sma50:,.2f} vs {sma150:,.2f}"),
        ("SMA150 > SMA200", bool(sma150 > sma200), f"{sma150:,.2f} vs {sma200:,.2f}"),
        ("SMA200 1개월 상승 추세", bool(sma200 > sma200_prev), f"{sma200_prev:,.2f} → {sma200:,.2f}"),
        ("52주 저점 대비 +30% 이상", bool(above_low_pct >= 30.0), f"+{above_low_pct:.1f}%"),
        ("52주 고점 대비 -25% 이내", bool(from_high_pct >= -25.0), f"{from_high_pct:.1f}%"),
    ]
    passed = sum(1 for _, ok, _ in checks if ok)
    grade = (
        "Stage 2 완전 정배열"
        if passed >= 7
        else ("Stage 2 진입 후보" if passed >= 5 else ("혼조 · 횡보" if passed >= 3 else "Stage 4 하락/약세"))
    )
    return {
        "passed": passed,
        "total": len(checks),
        "ratio_pct": round(passed / len(checks) * 100.0, 1),
        "grade": grade,
        "lookback_bars": n,
        "above_52w_low_pct": round(above_low_pct, 1),
        "from_52w_high_pct": round(from_high_pct, 1),
        "checks": [{"rule": r, "passed": ok, "detail": d} for r, ok, d in checks],
    }


def evaluate_connors_rsi2(frame: pd.DataFrame) -> dict[str, Any]:
    """Larry Connors RSI(2) Quantitative Mean-Reversion check."""
    df = normalize_ohlcv_frame(frame)
    c = df["close"].astype(float)
    n = len(c)
    close = float(c.iloc[-1])

    rsi2_s = _wilder_rsi(c, 2)
    rsi2 = float(rsi2_s.iloc[-1]) if np.isfinite(rsi2_s.iloc[-1]) else 50.0
    prev_rsi2 = float(rsi2_s.iloc[-2]) if len(rsi2_s) >= 2 and np.isfinite(rsi2_s.iloc[-2]) else rsi2
    sma5 = float(c.rolling(5, min_periods=3).mean().iloc[-1])
    trend_win = min(200, max(50, int(n * 0.85)))
    trend_ma = float(c.rolling(trend_win, min_periods=max(20, trend_win // 2)).mean().iloc[-1])
    above_macro = bool(close > trend_ma)

    if above_macro and rsi2 < 10.0:
        signal = "강력 눌림 매수 (RSI2 < 10)"
        score = 92
    elif above_macro and rsi2 < 25.0 and rsi2 >= prev_rsi2:
        signal = "스냅백 반등 (RSI2 저점 전환)"
        score = 84
    elif above_macro and rsi2 < 35.0:
        signal = "단기 눌림 진입권"
        score = 72
    elif above_macro and rsi2 > 92.0:
        signal = "단기 과열 주의 (추격 자제)"
        score = 35
    elif above_macro:
        signal = "장기 상승 추세 유지 (중립)"
        score = 62
    else:
        signal = "장기 추세선 하회 (관망)"
        score = 30

    return {
        "rsi2": round(rsi2, 1),
        "prev_rsi2": round(prev_rsi2, 1),
        "sma5_exit_ref": round(sma5, 2),
        "above_macro_ma": above_macro,
        "macro_ma_window": trend_win,
        "signal": signal,
        "score": score,
    }


def compute_kelly_vol_sizing(
    *,
    win_prob: float,
    rr_ratio: float,
    annualized_vol: float,
    target_vol: float = 0.15,
    kelly_fraction: float = 0.5,
    max_weight: float = 0.25,
    budget: float | None = None,
    entry_price: float | None = None,
    crypto_fractional: bool = False,
) -> dict[str, Any]:
    """Fractional Half-Kelly + Volatility Targeting position sizing (AFML Ch. 10 / Carver)."""
    p = max(0.05, min(0.95, float(win_prob)))
    b = max(0.1, float(rr_ratio)) if (rr_ratio is not None and rr_ratio > 0) else 1.5
    full_kelly = p - (1.0 - p) / b
    half_kelly = max(0.0, full_kelly * kelly_fraction)
    realized_vol = max(0.08, float(annualized_vol)) if (annualized_vol and np.isfinite(annualized_vol)) else 0.25
    vol_scalar = min(1.5, target_vol / realized_vol)
    rec_weight = min(max_weight, max(0.0, half_kelly * vol_scalar))

    expected_r = p * b - (1.0 - p)
    res: dict[str, Any] = {
        "win_prob_pct": round(p * 100.0, 1),
        "rr_ratio": round(b, 2),
        "expected_r": round(expected_r, 3),
        "full_kelly_pct": round(max(0.0, full_kelly) * 100.0, 1),
        "half_kelly_pct": round(half_kelly * 100.0, 1),
        "realized_vol_pct": round(realized_vol * 100.0, 1),
        "vol_scalar": round(vol_scalar, 2),
        "recommended_weight_pct": round(rec_weight * 100.0, 1),
    }
    if budget and budget > 0 and entry_price and entry_price > 0:
        alloc_amt = budget * rec_weight
        if crypto_fractional:
            qty = round(alloc_amt / entry_price, 6)
            actual_amt = qty * entry_price
        else:
            qty = int(alloc_amt // entry_price)
            actual_amt = qty * entry_price
        res["budget"] = float(budget)
        res["recommended_amount"] = round(actual_amt, 2)
        res["recommended_qty"] = qty
        res["remaining_cash"] = round(max(0.0, budget - actual_amt), 2)
    return res


# ---------------------------------------------------------------------------
# 4. Panel Purged Walk-Forward CV with Embargo (AFML Ch. 7 & Ch. 12)
# ---------------------------------------------------------------------------
def purged_walk_forward_panel_splits(
    event_dates: pd.Series,
    exit_dates: pd.Series,
    *,
    n_folds: int = 4,
    min_train_fraction: float = 0.45,
    embargo_days: int = 3,
) -> list[dict[str, Any]]:
    """Generate calendar-aligned Purged Walk-Forward splits across multi-asset panels.

    Guarantees ZERO future leakage:
      - Every validation fold spans a strictly disjoint future calendar range.
      - Any training event whose Triple-Barrier exit_date reaches into the validation
        start date (exit_date >= val_start) is PURGED from training.
      - An additional embargo buffer (embargo_days) precedes val_start to curb
        serial-correlation leakage.
    """
    ev = pd.to_datetime(event_dates).reset_index(drop=True)
    ex = pd.to_datetime(exit_dates).reset_index(drop=True)
    unique_dates = pd.DatetimeIndex(sorted(ev.dropna().unique()))
    if len(unique_dates) < max(30, n_folds * 8):
        raise ValueError("Purged Walk-Forward 검증을 수행하기에 고유 거래일이 부족합니다.")

    train_end_pos = int(len(unique_dates) * min_train_fraction)
    val_total = len(unique_dates) - train_end_pos
    actual_folds = max(2, min(n_folds, val_total // 5))
    base_size, rem = divmod(val_total, actual_folds)

    splits: list[dict[str, Any]] = []
    cursor = train_end_pos
    embargo_delta = timedelta(days=max(0, int(embargo_days)))

    for fold_idx in range(actual_folds):
        fold_len = base_size + (1 if fold_idx < rem else 0)
        val_start = unique_dates[cursor]
        val_end = unique_dates[min(len(unique_dates) - 1, cursor + fold_len - 1)]
        cursor += fold_len

        val_mask = (ev >= val_start) & (ev <= val_end)
        raw_train_mask = ev < val_start
        clean_train_mask = raw_train_mask & (ex < val_start) & (ev <= (val_start - embargo_delta))

        purged_count = int(raw_train_mask.sum() - clean_train_mask.sum())
        train_idx = np.flatnonzero(clean_train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())
        if len(train_idx) < 40 or len(val_idx) < 10:
            continue

        splits.append(
            {
                "fold": len(splits) + 1,
                "train_idx": train_idx,
                "val_idx": val_idx,
                "purged_count": purged_count,
                "train_start": str(ev.iloc[train_idx].min().date()),
                "train_end": str(ev.iloc[train_idx].max().date()),
                "val_start": str(val_start.date()),
                "val_end": str(val_end.date()),
            }
        )
    if not splits:
        raise ValueError("유효한 Purged Walk-Forward Fold를 생성하지 못했습니다.")
    return splits


def _make_logistic_regression(random_state: int = 42, c_value: float = 0.08) -> LogisticRegression:
    """Build L2 LogisticRegression without scikit-learn 1.10+ C deprecation warnings."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(
            alpha=round(1.0 / max(c_value, 1e-6), 6),
            max_iter=500,
            random_state=random_state,
        )
    return LogisticRegression(C=c_value, max_iter=500, random_state=random_state)


def _build_ensemble_models(random_state: int = 42) -> tuple[Any, Any, Any, Any]:
    """AFML Ch. 6 Bagging + Microsoft Qlib LightGBM + Regularized HGB + L2 Logistic ensemble."""
    rf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=4,
                    min_samples_leaf=35,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )
    lgbm: Any = None
    if HAS_LIGHTGBM and LGBMClassifier is not None:
        lgbm = LGBMClassifier(
            n_estimators=140,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.03,
            min_child_samples=45,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=1.5,
            reg_lambda=8.0,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        )
    hgb = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=2,
        learning_rate=0.04,
        min_samples_leaf=40,
        l2_regularization=6.0,
        max_bins=64,
        random_state=random_state,
    )
    lr = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", _make_logistic_regression(random_state=random_state, c_value=0.08)),
        ]
    )
    return rf, lgbm, hgb, lr


def _predict_blend(
    rf: Any,
    lgbm: Any,
    hgb: Any,
    lr: Any,
    X: np.ndarray,
    *,
    lgbm_weight: float = 0.35,
    rf_weight: float = 0.30,
    hgb_weight: float = 0.15,
) -> np.ndarray:
    p_rf = rf.predict_proba(X)[:, 1]
    p_hgb = hgb.predict_proba(X)[:, 1]
    p_lr = lr.predict_proba(X)[:, 1]
    if lgbm is not None:
        p_lgbm = lgbm.predict_proba(X)[:, 1]
        lr_weight = max(0.0, 1.0 - lgbm_weight - rf_weight - hgb_weight)
        blended = lgbm_weight * p_lgbm + rf_weight * p_rf + hgb_weight * p_hgb + lr_weight * p_lr
    else:
        total_w = max(rf_weight + hgb_weight + max(0.0, 1.0 - lgbm_weight - rf_weight - hgb_weight), 1e-9)
        lr_base = max(0.0, 1.0 - lgbm_weight - rf_weight - hgb_weight)
        blended = (rf_weight * p_rf + hgb_weight * p_hgb + lr_base * p_lr) / total_w
    return np.clip(blended, 0.05, 0.95)


def _rolling_zscore(series: pd.Series, window: int = 60, min_periods: int = 20) -> pd.Series:
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std().replace(0.0, np.nan)
    return ((series - mean) / std).replace([np.inf, -np.inf], np.nan).clip(-3.0, 3.0)


def _normalize_date_index(frame: pd.DataFrame) -> pd.DataFrame:
    df = normalize_ohlcv_frame(frame)
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(KST).tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def build_macro_regime_table(
    market: str,
    macro_frames: dict[str, pd.DataFrame] | None = None,
    *,
    fallback_frames: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Build strictly causal daily macro & cross-asset regime indicators for a market.

    - US: SPY benchmark, QQQ-SPY growth spread, ^VIX 60d stress Z-score
    - KRX: ^KS11 (KOSPI) benchmark, lagged SPY 20d return (1-bar shifted: zero lookahead),
           USD/KRW (KRW=X) 20d FX-stress Z-score
    - UPBIT: KRW-BTC benchmark, ETH-BTC rotation spread, BTC 20d realized vol Z-score
    """
    mkt = _normalize_market_key(market)
    mf = macro_frames or {}

    bench_df = mf.get("bench")
    if bench_df is None and fallback_frames:
        # Build equal-weighted proxy benchmark cleanly when offline/unit-testing
        close_cols = []
        for sym, raw_df in fallback_frames.items():
            if raw_df is not None and len(raw_df) >= 30:
                ndf = _normalize_date_index(raw_df)
                s = ndf["close"].astype(float)
                if len(s) > 0 and s.iloc[0] > 0:
                    close_cols.append((s / s.iloc[0]).rename(sym))
        if close_cols:
            proxy_c = pd.concat(close_cols, axis=1).mean(axis=1).dropna()
            bench_df = pd.DataFrame(
                {"open": proxy_c, "high": proxy_c, "low": proxy_c, "close": proxy_c, "volume": 1.0},
                index=proxy_c.index,
            )

    if bench_df is None or len(bench_df) < 25:
        return pd.DataFrame(
            columns=[
                "bench_ret_1d",
                "macro_bench_roc_20",
                "macro_bench_ma20_ratio",
                "macro_global_roc_20",
                "macro_stress_z",
            ]
        )

    b_df = _normalize_date_index(bench_df)
    b_c = b_df["close"].astype(float)
    b_ret1 = b_c.pct_change()
    b_roc20 = b_c.pct_change(20)
    b_ma20 = b_c.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    b_ma20_ratio = (b_c / b_ma20) - 1.0

    global_roc20 = pd.Series(0.0, index=b_df.index, dtype=float)
    g_raw = mf.get("global")
    if g_raw is not None and len(g_raw) >= 25:
        g_df = _normalize_date_index(g_raw)
        g_roc = g_df["close"].astype(float).pct_change(20)
        if mkt == "KRX":
            # Strictly lag US SPY by 1 trading bar when mapping onto KRX calendar dates
            g_roc = g_roc.shift(1)
            global_roc20 = g_roc.reindex(b_df.index, method="ffill").fillna(0.0)
        else:
            g_aligned = g_roc.reindex(b_df.index, method="ffill")
            global_roc20 = (g_aligned - b_roc20).fillna(0.0)

    stress_z = pd.Series(0.0, index=b_df.index, dtype=float)
    s_raw = mf.get("stress")
    if mkt == "UPBIT":
        btc_vol20 = b_ret1.rolling(20, min_periods=10).std()
        stress_z = _rolling_zscore(btc_vol20, window=60, min_periods=20).fillna(0.0)
    elif s_raw is not None and len(s_raw) >= 25:
        s_df = _normalize_date_index(s_raw)
        s_c = s_df["close"].astype(float)
        if mkt == "KRX":
            # Strictly lag USD/KRW by 1 bar for KRX (KRX closes 15:30 KST, before FX daily close)
            fx_chg20 = s_c.pct_change(20).shift(1)
            stress_z = _rolling_zscore(fx_chg20, window=60, min_periods=20).reindex(b_df.index, method="ffill").fillna(0.0)
        else:
            # US ^VIX 60d stress Z-score
            stress_z = _rolling_zscore(s_c, window=60, min_periods=20).reindex(b_df.index, method="ffill").fillna(0.0)

    table = pd.DataFrame(
        {
            "bench_ret_1d": b_ret1,
            "macro_bench_roc_20": b_roc20.clip(-0.8, 0.8),
            "macro_bench_ma20_ratio": b_ma20_ratio.clip(-0.5, 0.5),
            "macro_global_roc_20": global_roc20.clip(-0.8, 0.8),
            "macro_stress_z": stress_z.clip(-3.0, 3.0),
        },
        index=b_df.index,
    )
    return table.replace([np.inf, -np.inf], np.nan)


def _attach_macro_features_to_symbol(
    raw_df: pd.DataFrame,
    feats: pd.DataFrame,
    macro_table: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly causal macro/benchmark features aligned to daily OR intraday bars."""
    out = feats.copy()
    if macro_table is None or macro_table.empty:
        for col in (
            "macro_bench_roc_20",
            "macro_bench_ma20_ratio",
            "macro_rel_strength_20",
            "macro_beta_corr_20",
            "macro_global_roc_20",
            "macro_stress_z",
        ):
            out[col] = 0.0
        return out

    df_norm = normalize_ohlcv_frame(raw_df)
    idx = pd.DatetimeIndex(df_norm.index)
    if idx.tz is not None:
        idx = idx.tz_convert(KST).tz_localize(None)
    # Map each bar (daily or intraday) to its calendar date without dropping intraday rows
    bar_dates = idx.normalize()
    sym_ret_1d = df_norm["close"].astype(float).pct_change()
    m_aligned = macro_table.reindex(bar_dates, method="ffill")

    bench_roc_20 = m_aligned["macro_bench_roc_20"].to_numpy(dtype=float)
    bench_ma20 = m_aligned["macro_bench_ma20_ratio"].to_numpy(dtype=float)
    global_roc_20 = m_aligned["macro_global_roc_20"].to_numpy(dtype=float)
    stress_z = m_aligned["macro_stress_z"].to_numpy(dtype=float)
    bench_ret_s = pd.Series(m_aligned["bench_ret_1d"].to_numpy(dtype=float), index=df_norm.index)
    beta_corr = sym_ret_1d.rolling(20, min_periods=10).corr(bench_ret_s).fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=float)

    sym_roc_20 = out["roc_20"].to_numpy(dtype=float)
    rel_strength = np.clip(sym_roc_20 - np.where(np.isfinite(bench_roc_20), bench_roc_20, 0.0), -0.8, 0.8)

    out["macro_bench_roc_20"] = np.where(np.isfinite(bench_roc_20), bench_roc_20, 0.0)
    out["macro_bench_ma20_ratio"] = np.where(np.isfinite(bench_ma20), bench_ma20, 0.0)
    out["macro_rel_strength_20"] = np.where(np.isfinite(rel_strength), rel_strength, 0.0)
    out["macro_beta_corr_20"] = np.where(np.isfinite(beta_corr), beta_corr, 0.0)
    out["macro_global_roc_20"] = np.where(np.isfinite(global_roc_20), global_roc_20, 0.0)
    out["macro_stress_z"] = np.where(np.isfinite(stress_z), stress_z, 0.0)
    return out


def _compute_sample_uniqueness_weights(event_dates: pd.Series) -> np.ndarray:
    """AFML Ch. 4 inverse concurrency weight: equalizes days with many simultaneous signals."""
    counts = event_dates.map(event_dates.value_counts()).to_numpy(dtype=float)
    weights = 1.0 / np.maximum(counts, 1.0)
    return weights * (len(weights) / max(float(weights.sum()), 1e-9))


def _add_panel_cross_sectional_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add strictly point-in-time Qlib CSRank & Market Regime features per calendar date t."""
    df = panel.copy()
    grp = df.groupby("event_date")
    df["cs_roc_20_rank"] = grp["roc_20"].rank(pct=True).fillna(0.5)
    df["cs_roc_60_rank"] = grp["roc_60"].rank(pct=True).fillna(0.5)
    df["cs_vol_rank"] = (1.0 - grp["std_20"].rank(pct=True)).fillna(0.5)  # Higher = lower vol
    df["cs_rsi2_rank"] = grp["rsi2_norm"].rank(pct=True).fillna(0.5)
    df["mkt_breadth_ma20"] = grp["ma20_ratio"].transform(lambda s: float((s > 0.0).mean())).fillna(0.5)
    df["mkt_roc_20"] = grp["roc_20"].transform("mean").fillna(0.0)
    return df


def _compute_profit_factor(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    gains = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())
    if losses <= 1e-12:
        return round(min(9.99, gains * 100.0), 2) if gains > 0 else 0.0
    return round(min(9.99, gains / losses), 2)


def _compute_oos_feature_importance(
    X_oos: np.ndarray,
    y_oos: np.ndarray,
    rf_final: Any,
    lgbm_final: Any,
    hgb_final: Any,
    lr_final: Any,
    *,
    lgbm_weight: float = 0.35,
    rf_weight: float = 0.30,
    hgb_weight: float = 0.15,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Compute feature importance via permutation AUC drop + signed direction."""
    if len(y_oos) < 30 or len(np.unique(y_oos)) < 2:
        return []
    rng = np.random.default_rng(random_state)
    base_probs = _predict_blend(
        rf_final,
        lgbm_final,
        hgb_final,
        lr_final,
        X_oos,
        lgbm_weight=lgbm_weight,
        rf_weight=rf_weight,
        hgb_weight=hgb_weight,
    )
    base_auc = float(roc_auc_score(y_oos, base_probs))
    rows: list[dict[str, Any]] = []
    for col_i, feat_name in enumerate(ALL_MODEL_FEATURES):
        drops: list[float] = []
        for _ in range(3):
            X_perm = X_oos.copy()
            X_perm[:, col_i] = rng.permutation(X_perm[:, col_i])
            perm_auc = float(
                roc_auc_score(
                    y_oos,
                    _predict_blend(
                        rf_final,
                        lgbm_final,
                        hgb_final,
                        lr_final,
                        X_perm,
                        lgbm_weight=lgbm_weight,
                        rf_weight=rf_weight,
                        hgb_weight=hgb_weight,
                    ),
                )
            )
            drops.append(max(0.0, base_auc - perm_auc))
        mean_drop = float(np.mean(drops))
        col_vals = X_oos[:, col_i]
        finite_mask = np.isfinite(col_vals)
        corr = 0.0
        if finite_mask.sum() > 20 and np.std(col_vals[finite_mask]) > 1e-9:
            corr = float(np.corrcoef(col_vals[finite_mask], y_oos[finite_mask])[0, 1])
            if not np.isfinite(corr):
                corr = 0.0
        group, label_kr = FEATURE_META[feat_name]
        rows.append(
            {
                "feature": feat_name,
                "group": group,
                "label_kr": label_kr,
                "importance": round(mean_drop * 100.0, 3),
                "direction": "양(+) 모멘텀" if corr >= 0 else "음(-) 눌림·역추세",
                "corr": round(corr, 3),
            }
        )
    rows.sort(key=lambda r: (r["importance"], abs(r["corr"])), reverse=True)
    return rows


# ---------------------------------------------------------------------------
# 5. Panel Training, Persistence & Live Inference
# ---------------------------------------------------------------------------
def train_panel_quant_ml_model(
    market: str,
    frames_by_symbol: dict[str, pd.DataFrame],
    *,
    config: QuantMLConfig | None = None,
    save_dir: Path | None = DEFAULT_MODEL_DIR,
    macro_frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Train & Purged-CV validate an institutional Qlib+LightGBM+Macro+AFML ensemble."""
    cfg = config or QuantMLConfig()
    mkt = _normalize_market_key(market)
    macro_table = build_macro_regime_table(
        mkt,
        macro_frames=macro_frames,
        fallback_frames=frames_by_symbol,
    )

    panel_parts: list[pd.DataFrame] = []
    used_symbols: list[str] = []

    for sym, raw_df in frames_by_symbol.items():
        if raw_df is None or len(raw_df) < 65:
            continue
        try:
            feats = extract_qlib_alpha_features(raw_df)
            feats = _attach_macro_features_to_symbol(raw_df, feats, macro_table)
            labels = generate_triple_barrier_labels(
                raw_df,
                pt_atr_mult=cfg.pt_atr_mult,
                sl_atr_mult=cfg.sl_atr_mult,
                max_holding_bars=cfg.max_holding_bars,
                round_trip_cost=cfg.round_trip_cost,
            )
            if labels.empty:
                continue
            feat_reset = feats.reset_index(drop=True)
            joined = labels.join(feat_reset, how="inner")
            joined["symbol"] = sym
            # Require at least 80% non-null base features before cross-sectional ranking
            min_non_null = int(len(FEATURE_NAMES) * 0.8)
            joined = joined.dropna(subset=list(FEATURE_NAMES), thresh=min_non_null)
            if len(joined) >= 20:
                panel_parts.append(joined)
                used_symbols.append(sym)
        except Exception as exc:
            LOGGER.warning("학습 데이터 생성 실패(%s): %s", sym, exc)

    if not panel_parts:
        raise ValueError(f"{mkt} 시장 학습에 사용할 수 있는 유효 OHLCV 데이터가 없습니다.")

    full_panel = pd.concat(panel_parts, ignore_index=True)
    full_panel = _add_panel_cross_sectional_features(full_panel)

    # Save latest market cross-sectional & macro reference snapshot for live inference
    recent_dates = sorted(full_panel["event_date"].unique())[-20:]
    recent_slice = full_panel[full_panel["event_date"].isin(recent_dates)]
    cs_reference = {
        "roc_20_sorted": np.sort(recent_slice["roc_20"].dropna().to_numpy(dtype=float)).tolist(),
        "roc_60_sorted": np.sort(recent_slice["roc_60"].dropna().to_numpy(dtype=float)).tolist(),
        "std_20_sorted": np.sort(recent_slice["std_20"].dropna().to_numpy(dtype=float)).tolist(),
        "rsi2_sorted": np.sort(recent_slice["rsi2_norm"].dropna().to_numpy(dtype=float)).tolist(),
        "latest_mkt_breadth_ma20": float(recent_slice["mkt_breadth_ma20"].iloc[-1]) if not recent_slice.empty else 0.5,
        "latest_mkt_roc_20": float(recent_slice["mkt_roc_20"].iloc[-1]) if not recent_slice.empty else 0.0,
    }
    macro_reference = {
        "macro_bench_roc_20": float(recent_slice["macro_bench_roc_20"].iloc[-1]) if not recent_slice.empty else 0.0,
        "macro_bench_ma20_ratio": float(recent_slice["macro_bench_ma20_ratio"].iloc[-1]) if not recent_slice.empty else 0.0,
        "macro_global_roc_20": float(recent_slice["macro_global_roc_20"].iloc[-1]) if not recent_slice.empty else 0.0,
        "macro_stress_z": float(recent_slice["macro_stress_z"].iloc[-1]) if not recent_slice.empty else 0.0,
        "macro_beta_corr_20": float(recent_slice["macro_beta_corr_20"].median()) if not recent_slice.empty else 0.5,
    }

    # AFML Ch. 3 Two-Stage Meta-Labeling: keep structured primary swing setups
    # (Stage-2 uptrend ma60 > 0 & (ma20 > 0 or Connors RSI2 < 35) OR strong relative strength)
    if cfg.meta_labeling_only:
        primary_mask = (
            ((full_panel["ma60_ratio"] > -0.02) & ((full_panel["ma20_ratio"] > 0.0) | (full_panel["rsi2_norm"] < 0.35)))
            | (full_panel["cs_roc_20_rank"] >= 0.65)
        )
        panel = full_panel[primary_mask].copy()
        if len(panel) < 120:
            panel = full_panel.copy()
    else:
        panel = full_panel.copy()

    panel = panel.sort_values(["event_date", "symbol"]).reset_index(drop=True)

    X_all = panel[list(ALL_MODEL_FEATURES)].to_numpy(dtype=float)
    y_all = panel["label"].to_numpy(dtype=int)
    ret_all = panel["net_return"].to_numpy(dtype=float)
    w_all = _compute_sample_uniqueness_weights(panel["event_date"])

    if len(np.unique(y_all)) < 2:
        raise ValueError("라벨 클래스가 단일 값이라 분류 모델을 학습할 수 없습니다.")

    splits = purged_walk_forward_panel_splits(
        panel["event_date"],
        panel["exit_date"],
        n_folds=cfg.n_folds,
        min_train_fraction=cfg.min_train_fraction,
        embargo_days=cfg.embargo_days,
    )

    oos_probs = np.full(len(panel), np.nan, dtype=float)
    fold_reports: list[dict[str, Any]] = []
    oof_importance_folds: list[list[dict[str, Any]]] = []
    oof_fold_cutoffs: list[float] = []
    total_purged = 0

    for sp in splits:
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            continue

        rf, lgbm, hgb, lr = _build_ensemble_models(cfg.random_state + sp["fold"])
        w_tr = w_all[tr_idx]
        rf.fit(X_all[tr_idx], y_tr, clf__sample_weight=w_tr)
        if lgbm is not None:
            lgbm.fit(X_all[tr_idx], y_tr, sample_weight=w_tr)
        hgb.fit(X_all[tr_idx], y_tr, sample_weight=w_tr)
        lr.fit(X_all[tr_idx], y_tr, clf__sample_weight=w_tr)
        va_probs = _predict_blend(
            rf,
            lgbm,
            hgb,
            lr,
            X_all[va_idx],
            lgbm_weight=cfg.lgbm_weight,
            rf_weight=cfg.rf_weight,
            hgb_weight=cfg.hgb_weight,
        )
        oos_probs[va_idx] = va_probs

        # Strictly calibrate per-fold cutoff inside the fold's OWN training split (never va_probs!)
        tr_probs = _predict_blend(
            rf,
            lgbm,
            hgb,
            lr,
            X_all[tr_idx],
            lgbm_weight=cfg.lgbm_weight,
            rf_weight=cfg.rf_weight,
            hgb_weight=cfg.hgb_weight,
        )
        fold_cutoff = max(cfg.decision_threshold, round(float(np.quantile(tr_probs, 0.60)), 3))

        # Accumulate strictly out-of-fold permutation importance (never using full-panel final models)
        fold_imp = _compute_oos_feature_importance(
            X_all[va_idx],
            y_va,
            rf,
            lgbm,
            hgb,
            lr,
            lgbm_weight=cfg.lgbm_weight,
            rf_weight=cfg.rf_weight,
            hgb_weight=cfg.hgb_weight,
            random_state=cfg.random_state + int(sp["fold"]),
        )
        if fold_imp:
            oof_importance_folds.append(fold_imp)
        oof_fold_cutoffs.append(fold_cutoff)

        total_purged += int(sp["purged_count"])
        va_auc = float(roc_auc_score(y_va, va_probs))
        base_wr = float(y_va.mean()) * 100.0
        sel_mask = va_probs >= fold_cutoff
        ai_wr = float(y_va[sel_mask].mean()) * 100.0 if sel_mask.sum() > 0 else base_wr
        ai_pf = _compute_profit_factor(ret_all[va_idx][sel_mask])
        base_pf = _compute_profit_factor(ret_all[va_idx])

        fold_reports.append(
            {
                "fold": sp["fold"],
                "train_period": f"{sp['train_start']} ~ {sp['train_end']}",
                "val_period": f"{sp['val_start']} ~ {sp['val_end']}",
                "train_n": int(len(tr_idx)),
                "purged_n": int(sp["purged_count"]),
                "val_n": int(len(va_idx)),
                "fold_cutoff": fold_cutoff,
                "roc_auc": round(va_auc, 4),
                "base_win_rate": round(base_wr, 1),
                "ai_win_rate": round(ai_wr, 1),
                "ai_trades": int(sel_mask.sum()),
                "base_pf": base_pf,
                "ai_pf": ai_pf,
            }
        )

    oos_mask = np.isfinite(oos_probs)
    if oos_mask.sum() < 20 or len(np.unique(y_all[oos_mask])) < 2:
        raise ValueError("Out-of-Sample 검증 샘플이 부족합니다.")

    y_oos = y_all[oos_mask]
    p_oos = oos_probs[oos_mask]
    r_oos = ret_all[oos_mask]

    oos_auc = float(roc_auc_score(y_oos, p_oos))
    oos_brier = float(brier_score_loss(y_oos, p_oos))
    oos_base_wr = float(y_oos.mean()) * 100.0

    # Use median of strictly training-derived fold cutoffs (NEVER calibrate cutoff on pooled p_oos!)
    cand_thresh = (
        round(float(np.median(oof_fold_cutoffs)), 3)
        if oof_fold_cutoffs
        else float(cfg.decision_threshold)
    )
    sel_oos = p_oos >= cand_thresh

    oos_ai_wr = float(y_oos[sel_oos].mean()) * 100.0 if sel_oos.sum() > 0 else oos_base_wr
    oos_lift = round(oos_ai_wr - oos_base_wr, 1)
    oos_base_pf = _compute_profit_factor(r_oos)
    oos_ai_pf = _compute_profit_factor(r_oos[sel_oos])
    oos_expectancy = round(float(r_oos[sel_oos].mean()) * 100.0, 2) if sel_oos.sum() > 0 else 0.0
    base_expectancy = round(float(r_oos.mean()) * 100.0, 2)

    # Fit final production ensemble on full clean panel with AFML Ch. 4 sample weights
    rf_final, lgbm_final, hgb_final, lr_final = _build_ensemble_models(cfg.random_state)
    rf_final.fit(X_all, y_all, clf__sample_weight=w_all)
    if lgbm_final is not None:
        lgbm_final.fit(X_all, y_all, sample_weight=w_all)
    hgb_final.fit(X_all, y_all, sample_weight=w_all)
    lr_final.fit(X_all, y_all, clf__sample_weight=w_all)

    # Compute FreqAI-style feature distribution stats (median/mean/std) for live OOD Dissimilarity Index
    feat_means = np.nanmean(X_all, axis=0)
    feat_stds = np.nanstd(X_all, axis=0)
    feat_stds = np.where((~np.isfinite(feat_stds)) | (feat_stds < 1e-6), 1.0, feat_stds)
    feat_medians = np.nanmedian(X_all, axis=0)

    # Aggregate strictly out-of-fold permutation importances across folds
    feat_importances: list[dict[str, Any]] = []
    if oof_importance_folds:
        by_feat: dict[str, list[dict[str, Any]]] = {}
        for fold_rows in oof_importance_folds:
            for item in fold_rows:
                by_feat.setdefault(str(item["feature"]), []).append(item)
        for fname in ALL_MODEL_FEATURES:
            rows_f = by_feat.get(fname)
            if not rows_f:
                continue
            mean_imp = float(np.mean([float(r["importance"]) for r in rows_f]))
            mean_corr = float(np.mean([float(r["corr"]) for r in rows_f]))
            group, label_kr = FEATURE_META[fname]
            feat_importances.append(
                {
                    "feature": fname,
                    "group": group,
                    "label_kr": label_kr,
                    "importance": round(mean_imp, 3),
                    "direction": "양(+) 모멘텀" if mean_corr >= 0 else "음(-) 눌림·역추세",
                    "corr": round(mean_corr, 3),
                }
            )
        feat_importances.sort(key=lambda r: (r["importance"], abs(r["corr"])), reverse=True)

    barrier_counts = panel["barrier"].value_counts().to_dict()
    trained_at = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")

    report: dict[str, Any] = {
        "market": mkt,
        "engine_version": "quant-ml-afml-qlib-lgbm-v3.1-leakfix" if lgbm_final is not None else "quant-ml-afml-qlib-v3.1-leakfix",
        "lgbm_enabled": bool(lgbm_final is not None),
        "survivorship_bias_warning": True,
        "pit_universe_verified": False,
        "auto_promotion_blocked": True,
        "feature_count": len(ALL_MODEL_FEATURES),
        "trained_at": trained_at,
        "symbols_count": len(used_symbols),
        "symbols": used_symbols,
        "date_range": f"{panel['event_date'].min().date()} ~ {panel['event_date'].max().date()}",
        "total_samples": int(len(panel)),
        "oos_samples": int(oos_mask.sum()),
        "total_purged_samples": int(total_purged),
        "barrier_distribution": {str(k): int(v) for k, v in barrier_counts.items()},
        "config": asdict(cfg),
        "calibrated_threshold": round(float(cand_thresh), 3),
        "metrics": {
            "oos_roc_auc": round(oos_auc, 4),
            "oos_brier_score": round(oos_brier, 4),
            "oos_base_win_rate": round(oos_base_wr, 1),
            "oos_ai_win_rate": round(oos_ai_wr, 1),
            "oos_win_rate_lift": oos_lift,
            "oos_base_pf": oos_base_pf,
            "oos_ai_pf": oos_ai_pf,
            "oos_base_expectancy_pct": base_expectancy,
            "oos_ai_expectancy_pct": oos_expectancy,
            "oos_approved_trades": int(sel_oos.sum()),
        },
        "folds": fold_reports,
        "feature_importances": feat_importances[:15],
        "sources": list(VERIFIED_QUANT_SOURCES),
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        artifact = {
            "market": mkt,
            "feature_names": list(ALL_MODEL_FEATURES),
            "rf": rf_final,
            "lgbm": lgbm_final,
            "hgb": hgb_final,
            "lr": lr_final,
            "lgbm_weight": cfg.lgbm_weight,
            "rf_weight": cfg.rf_weight,
            "hgb_weight": cfg.hgb_weight,
            "threshold": float(cand_thresh),
            "feat_means": feat_means,
            "feat_stds": feat_stds,
            "feat_medians": feat_medians,
            "cs_reference": cs_reference,
            "macro_reference": macro_reference,
            "report": report,
        }
        model_path = save_dir / f"model_{mkt}.joblib"
        report_path = save_dir / f"report_{mkt}.json"
        tmp_model = save_dir / f".model_{mkt}.{os.getpid()}.tmp.joblib"
        with open(tmp_model, "wb") as mfh:
            joblib.dump(artifact, mfh, compress=3)
            mfh.flush()
            os.fsync(mfh.fileno())
        os.replace(tmp_model, model_path)

        tmp_report = save_dir / f".report_{mkt}.{os.getpid()}.tmp.json"
        with open(tmp_report, "w", encoding="utf-8") as rfh:
            rfh.write(json.dumps(report, ensure_ascii=False, indent=2))
            rfh.flush()
            os.fsync(rfh.fileno())
        os.replace(tmp_report, report_path)
        _load_model_cached.cache_clear()

    return report


def quarantine_legacy_models(
    model_dir: Path = DEFAULT_MODEL_DIR,
    *,
    quarantine_root: Path | None = None,
    reason: str = "pre_p1_leakage_audit_quarantine",
) -> dict[str, Any]:
    """Preserve and isolate legacy unverified model/report artifacts without deleting originals."""
    import shutil

    src = Path(model_dir)
    if not src.exists():
        return {"moved": [], "quarantine_dir": None}
    ts = datetime.now(KST).strftime("%Y%m%d-%H%M%S")
    dest_root = Path(quarantine_root) if quarantine_root is not None else src.parent / "quant_models_quarantine"
    dest = dest_root / ts
    targets = [
        p
        for p in sorted(src.iterdir())
        if p.is_file() and (p.name.startswith("model_") and p.suffix == ".joblib" or p.name.startswith("report_") and p.suffix == ".json")
    ]
    if not targets:
        return {"moved": [], "quarantine_dir": None}
    dest.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for p in targets:
        # Preserve original file intact inside quarantine folder
        shutil.move(str(p), str(dest / p.name))
        moved.append(p.name)
    manifest = {
        "quarantined_at": datetime.now(KST).isoformat(timespec="seconds"),
        "reason": reason,
        "auto_promotion_blocked": True,
        "files": moved,
        "quarantine_dir": str(dest),
    }
    manifest_tmp = src / f".quarantine.{os.getpid()}.tmp"
    with open(manifest_tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(manifest_tmp, src / "QUARANTINED.json")
    _load_model_cached.cache_clear()
    return manifest


def _fetch_upbit_daily_extended(ticker: str, target_bars: int = 580) -> pd.DataFrame | None:
    """Fetch up to ~580 daily Upbit candles cleanly via paginated pyupbit calls."""
    import pyupbit

    chunks: list[pd.DataFrame] = []
    to_cursor: str | None = None
    remaining = target_bars
    for _ in range(4):
        if remaining <= 0:
            break
        batch = min(200, remaining)
        df_part = (
            pyupbit.get_ohlcv(ticker, interval="day", count=batch)
            if to_cursor is None
            else pyupbit.get_ohlcv(ticker, interval="day", count=batch, to=to_cursor)
        )
        if df_part is None or df_part.empty:
            break
        chunks.append(df_part)
        if len(df_part) < 150:
            break
        earliest = pd.Timestamp(df_part.index.min()) - timedelta(days=1)
        to_cursor = earliest.strftime("%Y%m%d")
        remaining -= len(df_part)
        time.sleep(0.15)
    if not chunks:
        return None
    combined = pd.concat(list(reversed(chunks)))
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def _fetch_yahoo_chart_requests(symbol: str, *, period: str = "2y", timeout: float = 10.0) -> pd.DataFrame | None:
    """Fetch Yahoo Finance daily OHLCV via Python requests (immune to Windows curl_cffi non-ASCII CA path bug)."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            resp = requests.get(
                f"https://{host}/v8/finance/chart/{symbol}",
                params={"range": period, "interval": "1d", "events": "div,splits"},
                headers=headers,
                timeout=timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                continue
            item = result[0]
            timestamps = item.get("timestamp") or []
            quote = ((item.get("indicators") or {}).get("quote") or [{}])[0]
            adj_list = (item.get("indicators") or {}).get("adjclose") or []
            adj_close = adj_list[0].get("adjclose") if adj_list and isinstance(adj_list[0], dict) else None
            if not timestamps or not quote.get("close"):
                continue
            raw_close = pd.Series(quote.get("close"), dtype="float64")
            raw_open = pd.Series(quote.get("open"), dtype="float64")
            raw_high = pd.Series(quote.get("high"), dtype="float64")
            raw_low = pd.Series(quote.get("low"), dtype="float64")
            raw_vol = pd.Series(quote.get("volume"), dtype="float64").fillna(0.0)
            if adj_close and len(adj_close) == len(timestamps):
                adj_s = pd.Series(adj_close, dtype="float64")
                ratio = (adj_s / raw_close.replace(0.0, np.nan)).where(adj_s.notna() & raw_close.notna(), 1.0)
                ratio = ratio.clip(0.05, 20.0).fillna(1.0)
                raw_open = raw_open * ratio
                raw_high = raw_high * ratio
                raw_low = raw_low * ratio
                raw_close = adj_s.fillna(raw_close)
            dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(KST).tz_localize(None).normalize()
            df = pd.DataFrame(
                {
                    "open": raw_open.to_numpy(),
                    "high": raw_high.to_numpy(),
                    "low": raw_low.to_numpy(),
                    "close": raw_close.to_numpy(),
                    "volume": raw_vol.to_numpy(),
                },
                index=dates,
            ).dropna(subset=["open", "high", "low", "close"])
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if len(df) >= 80:
                return df
        except Exception as exc:
            LOGGER.debug("Yahoo v8 chart 조회 재시도(%s/%s): %s", host, symbol, exc)
    return None


def fetch_training_universe_ohlcv(
    market: str,
    *,
    period: str = "5y",
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Download multi-cycle historical daily OHLCV for the curated liquid universe."""
    mkt = _normalize_market_key(market)
    universe = TRAINING_UNIVERSES.get(mkt, TRAINING_UNIVERSES["US"])
    frames: dict[str, pd.DataFrame] = {}

    if mkt == "UPBIT":
        for ticker, _name in universe:
            try:
                df = _fetch_upbit_daily_extended(ticker, target_bars=580)
                if df is not None and len(df) >= 80:
                    frames[ticker] = df
            except Exception as exc:
                LOGGER.warning("업비트 학습 데이터 조회 실패(%s): %s", ticker, exc)
            time.sleep(0.18)
        return frames

    def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
        df = _fetch_yahoo_chart_requests(sym, period=period)
        if df is not None and len(df) >= 80:
            return sym, df
        try:
            import yfinance as yf

            yf_df = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True)
            if yf_df is not None and len(yf_df) >= 80:
                return sym, yf_df
        except Exception as exc:
            LOGGER.warning("yfinance 학습 데이터 조회 실패(%s): %s", sym, exc)
        return sym, None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sym, df in pool.map(_fetch_one, [s for s, _ in universe]):
            if df is not None:
                frames[sym] = df
    return frames


def fetch_macro_frames(
    market: str,
    *,
    period: str = "5y",
    existing_frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Download market-specific macro & cross-asset regime benchmarks."""
    mkt = _normalize_market_key(market)
    existing = existing_frames or {}
    out: dict[str, pd.DataFrame] = {}

    if mkt == "UPBIT":
        if "KRW-BTC" in existing:
            out["bench"] = existing["KRW-BTC"]
        else:
            df = _fetch_upbit_daily_extended("KRW-BTC", target_bars=580)
            if df is not None:
                out["bench"] = df
        if "KRW-ETH" in existing:
            out["global"] = existing["KRW-ETH"]
        else:
            df = _fetch_upbit_daily_extended("KRW-ETH", target_bars=580)
            if df is not None:
                out["global"] = df
        if "bench" in out:
            out["stress"] = out["bench"]
        return out

    spec = (
        {"bench": "SPY", "global": "QQQ", "stress": "^VIX"}
        if mkt == "US"
        else {"bench": "^KS11", "global": "SPY", "stress": "KRW=X"}
    )
    for role, sym in spec.items():
        if sym in existing:
            out[role] = existing[sym]
            continue
        df = _fetch_yahoo_chart_requests(sym, period=period)
        if df is not None and len(df) >= 40:
            out[role] = df
    return out


@lru_cache(maxsize=6)
def _cached_live_macro_table(market: str, ttl_bucket: int) -> pd.DataFrame:
    del ttl_bucket
    try:
        mframes = fetch_macro_frames(market, period="6mo")
        return build_macro_regime_table(market, macro_frames=mframes)
    except Exception as exc:
        LOGGER.debug("실시간 거시 피처 조회 생략(%s): %s", market, exc)
        return pd.DataFrame()


def train_market_model_live(
    market: str,
    *,
    config: QuantMLConfig | None = None,
    period: str = "5y",
    save_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """End-to-end live download -> Qlib+Macro features -> Triple-Barrier -> Purged CV -> Save."""
    mkt = _normalize_market_key(market)
    frames = fetch_training_universe_ohlcv(mkt, period=period)
    macro_frames = fetch_macro_frames(mkt, period=period, existing_frames=frames)
    return train_panel_quant_ml_model(
        mkt,
        frames,
        config=config,
        save_dir=save_dir,
        macro_frames=macro_frames,
    )


@lru_cache(maxsize=8)
def _load_model_cached(model_path_str: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    return joblib.load(model_path_str)


def load_saved_ml_report(market: str, *, model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any] | None:
    mkt = _normalize_market_key(market)
    report_path = Path(model_dir) / f"report_{mkt}.json"
    if not report_path.exists():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        LOGGER.warning("ML 리포트 로드 실패(%s): %s", report_path, exc)
        return None


def load_saved_ml_artifact(market: str, *, model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any] | None:
    mkt = _normalize_market_key(market)
    model_path = Path(model_dir) / f"model_{mkt}.joblib"
    if not model_path.exists():
        return None
    try:
        stat = model_path.stat()
        return _load_model_cached(str(model_path), stat.st_mtime_ns)
    except Exception as exc:
        LOGGER.warning("ML 모델 아티팩트 로드 실패(%s): %s", model_path, exc)
        return None


def predict_symbol_ml(
    market: str,
    frame: pd.DataFrame,
    *,
    rr_ratio: float | None = None,
    budget: float | None = None,
    entry_price: float | None = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Run trained Purged-CV ML inference + verified Minervini/Connors/Kelly/FreqAI DI analysis."""
    mkt = _normalize_market_key(market)
    df = normalize_ohlcv_frame(frame)
    sepa = evaluate_minervini_sepa(df)
    connors = evaluate_connors_rsi2(df)

    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    ann_factor = 365.0 if mkt == "UPBIT" else 252.0
    realized_vol = float(log_ret.tail(20).std() * math.sqrt(ann_factor)) if len(log_ret) >= 10 else 0.25
    if not np.isfinite(realized_vol) or realized_vol <= 0:
        realized_vol = 0.25

    # Seven-day legacy models remain available to offline experiments only.
    production = Path(model_dir).resolve()==Path(DEFAULT_MODEL_DIR).resolve()
    artifact = None if production else load_saved_ml_artifact(mkt, model_dir=model_dir)
    if artifact is None:
        sizing = compute_kelly_vol_sizing(
            win_prob=0.52,
            rr_ratio=rr_ratio or 1.6,
            annualized_vol=realized_vol,
            budget=budget,
            entry_price=entry_price or float(df["close"].iloc[-1]),
            crypto_fractional=(mkt == "UPBIT"),
        )
        return {
            "model_loaded": False,
            "market": mkt,
            "win_prob": None,
            "win_prob_pct": None,
            "threshold": None,
            "ml_approved": None,
            "freqai_di": None,
            "is_ood_anomaly": False,
            "oos_roc_auc": None,
            "trained_at": None,
            "top_drivers": [],
            "minervini_sepa": sepa,
            "connors_rsi2": connors,
            "kelly_sizing": None if production else sizing,
        }

    feats = extract_qlib_alpha_features(df)
    last_row = feats.iloc[-1].to_dict()
    cs_ref = artifact.get("cs_reference") or {}
    macro_ref = artifact.get("macro_reference") or {}

    def _pct_rank(val: float, sorted_ref: list[float], invert: bool = False) -> float:
        if not np.isfinite(val) or not sorted_ref:
            return 0.5
        arr = np.asarray(sorted_ref, dtype=float)
        pos = float(np.searchsorted(arr, val, side="right")) / max(len(arr), 1)
        pos = max(0.0, min(1.0, pos))
        return (1.0 - pos) if invert else pos

    last_row["cs_roc_20_rank"] = _pct_rank(float(last_row.get("roc_20", np.nan)), cs_ref.get("roc_20_sorted") or [])
    last_row["cs_roc_60_rank"] = _pct_rank(float(last_row.get("roc_60", np.nan)), cs_ref.get("roc_60_sorted") or [])
    last_row["cs_vol_rank"] = _pct_rank(float(last_row.get("std_20", np.nan)), cs_ref.get("std_20_sorted") or [], invert=True)
    last_row["cs_rsi2_rank"] = _pct_rank(float(last_row.get("rsi2_norm", np.nan)), cs_ref.get("rsi2_sorted") or [])
    last_row["mkt_breadth_ma20"] = float(cs_ref.get("latest_mkt_breadth_ma20", 0.5))
    last_row["mkt_roc_20"] = float(cs_ref.get("latest_mkt_roc_20", 0.0))

    # Attach live or saved macro regime indicators when the model uses macro features
    if any(str(fn).startswith("macro_") for fn in artifact["feature_names"]):
        live_macro = pd.DataFrame()
        if Path(model_dir).resolve() == DEFAULT_MODEL_DIR.resolve():
            ttl_bucket = int(time.time() // 900)
            live_macro = _cached_live_macro_table(mkt, ttl_bucket)
        if not live_macro.empty:
            m_attached = _attach_macro_features_to_symbol(df, feats, live_macro)
            for mcol in (
                "macro_bench_roc_20",
                "macro_bench_ma20_ratio",
                "macro_rel_strength_20",
                "macro_beta_corr_20",
                "macro_global_roc_20",
                "macro_stress_z",
            ):
                last_row[mcol] = float(m_attached[mcol].iloc[-1])
        else:
            b_roc = float(macro_ref.get("macro_bench_roc_20", 0.0))
            s_roc = float(last_row.get("roc_20", 0.0))
            if not np.isfinite(s_roc):
                s_roc = 0.0
            last_row["macro_bench_roc_20"] = b_roc
            last_row["macro_bench_ma20_ratio"] = float(macro_ref.get("macro_bench_ma20_ratio", 0.0))
            last_row["macro_rel_strength_20"] = float(np.clip(s_roc - b_roc, -0.8, 0.8))
            last_row["macro_beta_corr_20"] = float(macro_ref.get("macro_beta_corr_20", 0.5))
            last_row["macro_global_roc_20"] = float(macro_ref.get("macro_global_roc_20", 0.0))
            last_row["macro_stress_z"] = float(macro_ref.get("macro_stress_z", 0.0))

    last_vec = np.array([float(last_row.get(fname, np.nan)) for fname in artifact["feature_names"]], dtype=float)
    medians = np.asarray(artifact["feat_medians"], dtype=float)
    means = np.asarray(artifact["feat_means"], dtype=float)
    stds = np.asarray(artifact["feat_stds"], dtype=float)

    clean_vec = np.where(np.isfinite(last_vec), last_vec, medians)
    X_row = clean_vec.reshape(1, -1)
    if "rf" in artifact:
        win_prob = float(
            _predict_blend(
                artifact["rf"],
                artifact.get("lgbm"),
                artifact["hgb"],
                artifact["lr"],
                X_row,
                lgbm_weight=float(artifact.get("lgbm_weight", 0.35)),
                rf_weight=float(artifact.get("rf_weight", 0.30 if artifact.get("lgbm") is not None else 0.45)),
                hgb_weight=float(artifact.get("hgb_weight", 0.15 if artifact.get("lgbm") is not None else 0.25)),
            )[0]
        )
    else:
        p_hgb = artifact["hgb"].predict_proba(X_row)[:, 1]
        p_lr = artifact["lr"].predict_proba(X_row)[:, 1]
        w_h = float(artifact.get("hgb_weight", 0.65))
        win_prob = float(np.clip(w_h * p_hgb + (1.0 - w_h) * p_lr, 0.05, 0.95)[0])

    # FreqAI Dissimilarity Index (RMS standardized Z-distance from training distribution)
    z_scores = (clean_vec - means) / stds
    di_score = float(np.sqrt(np.mean(np.square(np.clip(z_scores, -8.0, 8.0)))))
    is_ood = bool(di_score > 2.5)
    # Softly dampen overconfidence during severe out-of-distribution regime shifts
    effective_prob = 0.5 + (win_prob - 0.5) * 0.7 if is_ood else win_prob

    report = artifact.get("report") or {}
    threshold = float(artifact.get("threshold", 0.52))
    feat_imps = {item["feature"]: item for item in (report.get("feature_importances") or [])}

    drivers: list[dict[str, Any]] = []
    for idx, fname in enumerate(artifact["feature_names"]):
        z_val = float(z_scores[idx])
        imp_meta = feat_imps.get(fname, {})
        corr_sign = 1.0 if float(imp_meta.get("corr", 0.0)) >= 0 else -1.0
        imp_weight = max(0.05, float(imp_meta.get("importance", 0.1)))
        impact = z_val * corr_sign * imp_weight
        group, label_kr = FEATURE_META.get(fname, ("QUANT", fname))
        drivers.append(
            {
                "feature": fname,
                "group": group,
                "label_kr": label_kr,
                "z_score": round(z_val, 2),
                "impact": round(impact, 3),
                "effect": "긍정(+)" if impact >= 0 else "부담(-)",
            }
        )
    drivers.sort(key=lambda d: abs(d["impact"]), reverse=True)

    sizing = compute_kelly_vol_sizing(
        win_prob=effective_prob,
        rr_ratio=rr_ratio or 1.6,
        annualized_vol=realized_vol,
        budget=budget,
        entry_price=entry_price or float(df["close"].iloc[-1]),
        crypto_fractional=(mkt == "UPBIT"),
    )

    return {
        "model_loaded": True,
        "market": mkt,
        "win_prob": round(effective_prob, 4),
        "raw_win_prob": round(win_prob, 4),
        "win_prob_pct": round(effective_prob * 100.0, 1),
        "threshold": round(threshold, 3),
        "threshold_pct": round(threshold * 100.0, 1),
        "ml_approved": bool(effective_prob >= threshold and not is_ood),
        "freqai_di": round(di_score, 2),
        "is_ood_anomaly": is_ood,
        "oos_roc_auc": (report.get("metrics") or {}).get("oos_roc_auc"),
        "oos_ai_win_rate": (report.get("metrics") or {}).get("oos_ai_win_rate"),
        "oos_ai_pf": (report.get("metrics") or {}).get("oos_ai_pf"),
        "total_samples": report.get("total_samples"),
        "trained_at": report.get("trained_at"),
        "top_drivers": drivers[:6],
        "minervini_sepa": sepa,
        "connors_rsi2": connors,
        "kelly_sizing": sizing,
    }
