"""Modern TradingView technical strategy engine (SMC, Squeeze, SuperTrend, UT Bot, VWAP, Divergence).

All indicators operate purely on OHLCV DataFrames (columns: open, high, low, close, volume)
and are market-agnostic (Korean equities, US equities, and Upbit crypto).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategySignal:
    key: str
    name: str
    category: str
    status: str  # "BULLISH" | "NEUTRAL" | "BEARISH"
    score: int
    max_score: int
    headline: str
    detail: str


@dataclass(frozen=True)
class TradeSignalPoint:
    side: str  # "BUY" | "SELL"
    number: int  # 1, 2, 3
    label: str  # "매수 1", "매도 1", ...
    timestamp: Any
    price: float
    marker_price: float
    score: int
    grade: str
    rsi14: float
    macd_state: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class TVConfluenceResult:
    confluence_score: int
    grade: str
    bias: str
    signals: tuple[StrategySignal, ...]
    active_tags: tuple[str, ...]
    close: float
    dynamic_stop: float
    dynamic_target: float
    supertrend_direction: int
    squeeze_on: bool
    squeeze_fired: bool
    fvg_zones: tuple[dict[str, Any], ...]
    enriched: pd.DataFrame


def normalize_ohlcv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize English or Korean OHLCV columns into lowercase open/high/low/close/volume."""
    if frame is None or frame.empty:
        raise ValueError("OHLCV 데이터가 비어 있습니다.")
    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    kr_map = {
        "시가": "open",
        "고가": "high",
        "저가": "low",
        "종가": "close",
        "거래량": "volume",
    }
    rename_map: dict[Any, str] = {}
    for col in df.columns:
        label = str(col).strip()
        if label in kr_map:
            rename_map[col] = kr_map[label]
        else:
            rename_map[col] = label.lower()
    df = df.rename(columns=rename_map)
    required = ("open", "high", "low", "close", "volume")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"OHLCV 필수 열이 누락되었습니다: {', '.join(missing)}")
    df = df.loc[:, list(required)].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    if len(df) < 35:
        raise ValueError("트레이딩뷰 최신 전략 분석을 위해 최소 35개 이상의 봉 데이터가 필요합니다.")
    return df


def _wilder_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def _wilder_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = gains.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain == 0.0), 50.0)
    return rsi


def _adx(df: pd.DataFrame, length: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    atr = _wilder_atr(df, length).replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    return plus_di.fillna(0.0), minus_di.fillna(0.0), adx.fillna(0.0)


def compute_supertrend(
    df: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """Compute TradingView-style SuperTrend indicator."""
    atr = _wilder_atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2.0
    basic_upper = (hl2 + multiplier * atr).to_numpy(dtype=float)
    basic_lower = (hl2 - multiplier * atr).to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    direction = np.ones(n, dtype=int)
    supertrend = np.full(n, np.nan)

    start = int(np.argmax(np.isfinite(basic_upper)))
    if not np.isfinite(basic_upper[start]):
        return pd.DataFrame(
            {"supertrend": supertrend, "supertrend_dir": direction},
            index=df.index,
        )

    final_upper[start] = basic_upper[start]
    final_lower[start] = basic_lower[start]
    direction[start] = 1
    supertrend[start] = final_lower[start]

    for i in range(start + 1, n):
        if not np.isfinite(basic_upper[i]) or not np.isfinite(basic_lower[i]):
            final_upper[i] = final_upper[i - 1]
            final_lower[i] = final_lower[i - 1]
            direction[i] = direction[i - 1]
            supertrend[i] = supertrend[i - 1]
            continue

        if basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        prev_dir = direction[i - 1]
        if prev_dir == 1:
            direction[i] = -1 if close[i] < final_lower[i] else 1
        else:
            direction[i] = 1 if close[i] > final_upper[i] else -1

        supertrend[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

    return pd.DataFrame(
        {
            "supertrend": supertrend,
            "supertrend_dir": direction,
        },
        index=df.index,
    )


def compute_ut_bot(
    df: pd.DataFrame,
    key_value: float = 2.0,
    atr_period: int = 10,
) -> pd.DataFrame:
    """Compute UT Bot Alerts ATR trailing stop and Buy/Sell flip flags."""
    atr = _wilder_atr(df, atr_period).bfill().to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)
    n_loss = key_value * atr

    stop = np.zeros(n, dtype=float)
    pos = np.zeros(n, dtype=int)
    stop[0] = close[0] - n_loss[0]
    pos[0] = 1

    for i in range(1, n):
        prev_stop = stop[i - 1]
        if close[i] > prev_stop and close[i - 1] > prev_stop:
            stop[i] = max(prev_stop, close[i] - n_loss[i])
        elif close[i] < prev_stop and close[i - 1] < prev_stop:
            stop[i] = min(prev_stop, close[i] + n_loss[i])
        elif close[i] > prev_stop:
            stop[i] = close[i] - n_loss[i]
        else:
            stop[i] = close[i] + n_loss[i]

        if close[i - 1] < prev_stop and close[i] > prev_stop:
            pos[i] = 1
        elif close[i - 1] > prev_stop and close[i] < prev_stop:
            pos[i] = -1
        else:
            pos[i] = pos[i - 1] if pos[i - 1] != 0 else (1 if close[i] > stop[i] else -1)

    buy_signal = np.zeros(n, dtype=bool)
    sell_signal = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if close[i] > stop[i] and close[i - 1] <= stop[i - 1]:
            buy_signal[i] = True
        elif close[i] < stop[i] and close[i - 1] >= stop[i - 1]:
            sell_signal[i] = True

    return pd.DataFrame(
        {
            "ut_stop": stop,
            "ut_pos": pos,
            "ut_buy": buy_signal,
            "ut_sell": sell_signal,
        },
        index=df.index,
    )


def compute_squeeze_momentum(
    df: pd.DataFrame,
    bb_length: int = 20,
    bb_mult: float = 2.0,
    kc_length: int = 20,
    kc_mult: float = 1.5,
) -> pd.DataFrame:
    """LazyBear TTM Squeeze Momentum (BB inside Keltner + Linear Regression momentum)."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    basis = close.rolling(bb_length, min_periods=bb_length).mean()
    dev = bb_mult * close.rolling(bb_length, min_periods=bb_length).std(ddof=0)
    upper_bb = basis + dev
    lower_bb = basis - dev

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    ma_kc = close.rolling(kc_length, min_periods=kc_length).mean()
    range_ma = tr.rolling(kc_length, min_periods=kc_length).mean()
    upper_kc = ma_kc + range_ma * kc_mult
    lower_kc = ma_kc - range_ma * kc_mult

    squeeze_on = (lower_bb > lower_kc) & (upper_bb < upper_kc)
    squeeze_off = (lower_bb < lower_kc) & (upper_bb > upper_kc)

    highest_h = high.rolling(kc_length, min_periods=kc_length).max()
    lowest_l = low.rolling(kc_length, min_periods=kc_length).min()
    mid_donchian = (highest_h + lowest_l) / 2.0
    delta = close - (mid_donchian + ma_kc) / 2.0

    # Linear regression endpoint over kc_length bars (matches Pine ta.linreg(delta, len, 0))
    x = np.arange(kc_length, dtype=float)
    x_mean = x.mean()
    x_denom = np.sum((x - x_mean) ** 2)

    def _linreg_last(window: np.ndarray) -> float:
        if not np.isfinite(window).all():
            return np.nan
        y_mean = window.mean()
        slope = np.sum((x - x_mean) * (window - y_mean)) / x_denom
        intercept = y_mean - slope * x_mean
        return float(intercept + slope * (kc_length - 1))

    sqz_mom = delta.rolling(kc_length, min_periods=kc_length).apply(_linreg_last, raw=True)

    return pd.DataFrame(
        {
            "squeeze_on": squeeze_on.fillna(False),
            "squeeze_off": squeeze_off.fillna(False),
            "squeeze_mom": sqz_mom,
        },
        index=df.index,
    )


def compute_smc(df: pd.DataFrame, swing_lookback: int = 5) -> dict[str, Any]:
    """Detect ICT/SMC Market Structure (BOS/CHoCH), Fair Value Gaps (FVG), and Liquidity Sweep."""
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    n = len(df)

    # Confirm fractal swing highs/lows
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    for i in range(swing_lookback, n - swing_lookback):
        window_h = highs[i - swing_lookback : i + swing_lookback + 1]
        window_l = lows[i - swing_lookback : i + swing_lookback + 1]
        if highs[i] == window_h.max():
            swing_highs.append((i, float(highs[i])))
        if lows[i] == window_l.min():
            swing_lows.append((i, float(lows[i])))

    last_swing_high = swing_highs[-1][1] if swing_highs else float(highs[:-1].max())
    last_swing_low = swing_lows[-1][1] if swing_lows else float(lows[:-1].min())
    recent_closes = closes[-5:]
    bullish_bos = bool(recent_closes.max() > last_swing_high)
    bearish_bos = bool(recent_closes.min() < last_swing_low)

    # Liquidity Sweep (Stop Hunt): wick briefly swept below prior swing low then closed bullish above it
    liquidity_sweep_bull = bool(
        lows[-3:].min() < last_swing_low
        and closes[-1] > last_swing_low
        and closes[-1] > opens[-1]
    )

    # Unmitigated Fair Value Gaps in the last 30 bars
    fvg_zones: list[dict[str, Any]] = []
    scan_start = max(2, n - 30)
    for i in range(scan_start, n):
        # Bullish FVG: bar i low > bar i-2 high
        if lows[i] > highs[i - 2]:
            gap_bottom = float(highs[i - 2])
            gap_top = float(lows[i])
            mitigated = bool(lows[i + 1 :].min() <= gap_bottom) if i + 1 < n else False
            if not mitigated:
                fvg_zones.append(
                    {
                        "type": "BULLISH_FVG",
                        "start_idx": i - 2,
                        "start_date": df.index[i - 2],
                        "bottom": gap_bottom,
                        "top": gap_top,
                    }
                )
        # Bearish FVG: bar i high < bar i-2 low
        elif highs[i] < lows[i - 2]:
            gap_top = float(lows[i - 2])
            gap_bottom = float(highs[i])
            mitigated = bool(highs[i + 1 :].max() >= gap_top) if i + 1 < n else False
            if not mitigated:
                fvg_zones.append(
                    {
                        "type": "BEARISH_FVG",
                        "start_idx": i - 2,
                        "start_date": df.index[i - 2],
                        "bottom": gap_bottom,
                        "top": gap_top,
                    }
                )

    bullish_fvgs = [z for z in fvg_zones if z["type"] == "BULLISH_FVG"]
    bearish_fvgs = [z for z in fvg_zones if z["type"] == "BEARISH_FVG"]
    last_close = float(closes[-1])
    near_bullish_fvg = any(
        z["bottom"] * 0.985 <= last_close <= z["top"] * 1.03 for z in bullish_fvgs
    )

    return {
        "last_swing_high": last_swing_high,
        "last_swing_low": last_swing_low,
        "bullish_bos": bullish_bos,
        "bearish_bos": bearish_bos,
        "liquidity_sweep_bull": liquidity_sweep_bull,
        "fvg_zones": fvg_zones[-6:],
        "bullish_fvg_count": len(bullish_fvgs),
        "bearish_fvg_count": len(bearish_fvgs),
        "near_bullish_fvg": near_bullish_fvg,
    }


def compute_vwap_ribbon(df: pd.DataFrame, vwap_window: int = 20) -> pd.DataFrame:
    """Compute Institutional Rolling VWAP, Relative Volume (RVOL), and EMA Ribbon (8/21/55/200)."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical_price * df["volume"]
    vol_sum = df["volume"].rolling(vwap_window, min_periods=1).sum().replace(0.0, np.nan)
    rolling_vwap = pv.rolling(vwap_window, min_periods=1).sum() / vol_sum
    vol_ma20 = df["volume"].shift(1).rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    rvol = (df["volume"] / vol_ma20).fillna(1.0)

    ema8 = df["close"].ewm(span=8, adjust=False).mean()
    ema21 = df["close"].ewm(span=21, adjust=False).mean()
    ema55 = df["close"].ewm(span=55, adjust=False).mean()
    ema200 = df["close"].ewm(span=200, adjust=False).mean()

    return pd.DataFrame(
        {
            "vwap20": rolling_vwap,
            "rvol": rvol,
            "ema8": ema8,
            "ema21": ema21,
            "ema55": ema55,
            "ema200": ema200,
        },
        index=df.index,
    )


def compute_momentum_divergence(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate RSI14 Bullish Divergence, MACD histogram turn, and ADX trend strength."""
    rsi = _wilder_rsi(df["close"], 14)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    plus_di, minus_di, adx = _adx(df, 14)

    # Check regular/hidden bullish divergence across two recent 10-bar windows
    recent_slice = df.iloc[-25:]
    rsi_slice = rsi.iloc[-25:]
    half = len(recent_slice) // 2
    regular_bull_div = False
    hidden_bull_div = False
    if half >= 5:
        first_low_idx = recent_slice["low"].iloc[:half].idxmin()
        second_low_idx = recent_slice["low"].iloc[half:].idxmin()
        p1, p2 = float(recent_slice.loc[first_low_idx, "low"]), float(recent_slice.loc[second_low_idx, "low"])
        r1, r2 = float(rsi_slice.loc[first_low_idx]), float(rsi_slice.loc[second_low_idx])
        if np.isfinite(r1) and np.isfinite(r2):
            regular_bull_div = p2 < p1 and r2 > r1 + 2.0 and r2 < 52.0
            hidden_bull_div = p2 > p1 * 1.005 and r2 < r1 - 2.0 and float(df["close"].iloc[-1]) > p2

    macd_turning_up = bool(macd_hist.iloc[-1] > macd_hist.iloc[-2])
    macd_bullish = bool(macd.iloc[-1] > macd_signal.iloc[-1] or (macd_turning_up and macd_hist.iloc[-1] > -abs(macd.iloc[-1]) * 0.25))

    return {
        "rsi": rsi,
        "macd": macd,
        "macd_signal": macd_signal,
        "macd_hist": macd_hist,
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "regular_bull_div": regular_bull_div,
        "hidden_bull_div": hidden_bull_div,
        "macd_turning_up": macd_turning_up,
        "macd_bullish": macd_bullish,
        "adx_strong_bull": bool(adx.iloc[-1] >= 20.0 and plus_di.iloc[-1] > minus_di.iloc[-1]),
    }


def extract_numbered_trade_points(
    enriched: pd.DataFrame,
    *,
    lookback_bars: int = 90,
    max_per_side: int = 3,
    min_gap: int = 6,
) -> tuple[list[TradeSignalPoint], dict[str, Any]]:
    """Score every visible bar using RSI, MACD, SuperTrend, VWAP/EMA, and RVOL,
    then pick clean non-overlapping numbered BUY (1,2,3) and SELL (1,2,3) points.
    """
    window = enriched.tail(lookback_bars).copy()
    n = len(window)
    if n < 5:
        return [], {
            "buy_score": 50,
            "sell_score": 50,
            "verdict": "⚪ 데이터 부족 · 관망",
            "rsi14": 50.0,
            "macd_state": "중립",
            "drivers": "분석 봉 수 부족",
        }

    closes = window["close"].to_numpy(dtype=float)
    opens = window["open"].to_numpy(dtype=float)
    highs = window["high"].to_numpy(dtype=float)
    lows = window["low"].to_numpy(dtype=float)
    rsis = window["rsi14"].fillna(50.0).to_numpy(dtype=float)
    macds = (
        window["macd"].fillna(0.0).to_numpy(dtype=float)
        if "macd" in window.columns
        else window["macd_hist"].fillna(0.0).to_numpy(dtype=float)
    )
    macd_sigs = (
        window["macd_signal"].fillna(0.0).to_numpy(dtype=float)
        if "macd_signal" in window.columns
        else np.zeros(n, dtype=float)
    )
    macd_hists = window["macd_hist"].fillna(0.0).to_numpy(dtype=float)
    st_dirs = window["supertrend_dir"].fillna(1).to_numpy(dtype=int)
    ut_buys = window["ut_buy"].fillna(False).to_numpy(dtype=bool)
    ut_sells = window["ut_sell"].fillna(False).to_numpy(dtype=bool)
    vwaps = window["vwap20"].bfill().to_numpy(dtype=float)
    ema21s = window["ema21"].bfill().to_numpy(dtype=float)
    ema55s = window["ema55"].bfill().to_numpy(dtype=float)
    atrs = window["atr14"].bfill().fillna(window["close"] * 0.02).to_numpy(dtype=float)
    rvols = window["rvol"].fillna(1.0).to_numpy(dtype=float)
    sqz_moms = window["squeeze_mom"].fillna(0.0).to_numpy(dtype=float)

    buy_scores = np.zeros(n, dtype=int)
    sell_scores = np.zeros(n, dtype=int)
    buy_reasons_list: list[list[str]] = [[] for _ in range(n)]
    sell_reasons_list: list[list[str]] = [[] for _ in range(n)]
    macd_states: list[str] = ["중립"] * n

    for i in range(1, n):
        rsi, prev_rsi = float(rsis[i]), float(rsis[i - 1])
        m, pm = float(macds[i]), float(macds[i - 1])
        ms, pms = float(macd_sigs[i]), float(macd_sigs[i - 1])
        mh, pmh = float(macd_hists[i]), float(macd_hists[i - 1])
        c, pc, o, h, l = float(closes[i]), float(closes[i - 1]), float(opens[i]), float(highs[i]), float(lows[i])
        st_d, pst_d = int(st_dirs[i]), int(st_dirs[i - 1])
        vw, pvw = float(vwaps[i]), float(vwaps[i - 1])
        e21, e55 = float(ema21s[i]), float(ema55s[i])
        atr = max(float(atrs[i]), c * 0.005)
        rvol = float(rvols[i])
        sqz, psqz = float(sqz_moms[i]), float(sqz_moms[i - 1])

        golden_cross = m > ms and pm <= pms
        dead_cross = m < ms and pm >= pms
        if golden_cross:
            macd_states[i] = "골든크로스"
        elif dead_cross:
            macd_states[i] = "데드크로스"
        elif mh > 0 and mh > pmh:
            macd_states[i] = "상승 가속"
        elif mh > pmh:
            macd_states[i] = "반등 전환"
        elif mh < 0 and mh < pmh:
            macd_states[i] = "하락 가속"
        else:
            macd_states[i] = "둔화"

        # --- BUY Suitability (0-100) ---
        b_score = 0
        b_why: list[str] = []
        if rsi <= 35.0 and rsi > prev_rsi:
            b_score += 26
            b_why.append(f"RSI {rsi:.0f} 과매도 반등")
        elif 35.0 < rsi <= 48.0 and rsi > prev_rsi:
            b_score += 18
            b_why.append(f"RSI {rsi:.0f} 눌림 반등")
        elif 48.0 < rsi <= 62.0 and rsi > prev_rsi:
            b_score += 10
            b_why.append(f"RSI {rsi:.0f} 상승")
        elif rsi < 30.0:
            b_score += 14
            b_why.append(f"RSI {rsi:.0f} 과매도")

        if golden_cross:
            b_score += 26
            b_why.append("MACD 골든크로스")
        elif mh > 0 and mh > pmh:
            b_score += 16
            b_why.append("MACD 상승 가속")
        elif mh > pmh and pmh < 0:
            b_score += 14
            b_why.append("MACD 저점 반전")

        if (st_d == 1 and pst_d == -1) or ut_buys[i]:
            b_score += 20
            b_why.append("SuperTrend·UT 매수 전환")
        elif st_d == 1:
            b_score += 10
            b_why.append("SuperTrend 상승 추세")

        if c > vw and pc <= pvw:
            b_score += 15
            b_why.append("VWAP 상향 돌파")
        elif c >= e21 and e21 >= e55:
            b_score += 10
            b_why.append("EMA 정배열 지지")
        elif l <= e21 * 1.015 and c > o:
            b_score += 9
            b_why.append("EMA21 눌림 지지")

        if c > o and rvol >= 1.25:
            b_score += 13
            b_why.append(f"거래량 {rvol:.1f}x 양봉")
        elif c > o:
            b_score += 6
            b_why.append("양봉 반등")
        elif sqz > psqz:
            b_score += 5
            b_why.append("스퀴즈 반등")

        buy_scores[i] = min(100, b_score)
        buy_reasons_list[i] = b_why[:4]

        # --- SELL Pressure (0-100) ---
        s_score = 0
        s_why: list[str] = []
        if rsi >= 68.0 and rsi < prev_rsi:
            s_score += 26
            s_why.append(f"RSI {rsi:.0f} 과매수 꺾임")
        elif rsi >= 70.0:
            s_score += 20
            s_why.append(f"RSI {rsi:.0f} 과매수 경계")
        elif 55.0 <= rsi < 68.0 and rsi < prev_rsi - 2.0:
            s_score += 12
            s_why.append(f"RSI {rsi:.0f} 모멘텀 둔화")

        if dead_cross:
            s_score += 26
            s_why.append("MACD 데드크로스")
        elif mh < pmh and pmh > 0:
            s_score += 16
            s_why.append("MACD 고점 둔화")
        elif mh < 0 and mh < pmh:
            s_score += 14
            s_why.append("MACD 하락 가속")

        if (st_d == -1 and pst_d == 1) or ut_sells[i]:
            s_score += 20
            s_why.append("SuperTrend·UT 매도 전환")
        elif st_d == -1:
            s_score += 10
            s_why.append("SuperTrend 하락 추세")

        if c < vw and pc >= pvw:
            s_score += 15
            s_why.append("VWAP 하향 이탈")
        elif c > e21 + 2.0 * atr and c < o:
            s_score += 14
            s_why.append("단기 과열 저항")
        elif c < e21 and e21 < e55:
            s_score += 9
            s_why.append("EMA 역배열 저항")

        if c < o and rvol >= 1.25:
            s_score += 13
            s_why.append(f"거래량 {rvol:.1f}x 음봉")
        elif c < o:
            s_score += 6
            s_why.append("음봉 전환")
        elif sqz < psqz:
            s_score += 5
            s_why.append("스퀴즈 약화")

        sell_scores[i] = min(100, s_score)
        sell_reasons_list[i] = s_why[:4]

    def _pick_peaks(scores: np.ndarray, opposite: np.ndarray, threshold: int) -> list[int]:
        ranked: list[tuple[int, int]] = []
        for idx in range(2, n):
            sc = int(scores[idx])
            if sc < threshold or sc < int(opposite[idx]):
                continue
            lo = max(1, idx - 2)
            hi = min(n, idx + 3)
            if sc >= int(scores[lo:hi].max()):
                ranked.append((sc, idx))
        ranked.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        picked: list[int] = []
        for _sc, idx in ranked:
            if all(abs(idx - prev_idx) >= min_gap for prev_idx in picked):
                picked.append(idx)
                if len(picked) >= max_per_side:
                    break
        return sorted(picked)

    buy_indices = _pick_peaks(buy_scores, sell_scores, threshold=52)
    if len(buy_indices) < max_per_side:
        buy_indices = _pick_peaks(buy_scores, sell_scores, threshold=38)

    sell_indices = _pick_peaks(sell_scores, buy_scores, threshold=52)
    if len(sell_indices) < max_per_side:
        sell_indices = _pick_peaks(sell_scores, buy_scores, threshold=38)

    # Prevent same-bar collision
    buy_set = set(buy_indices)
    sell_indices = [idx for idx in sell_indices if idx not in buy_set or sell_scores[idx] > buy_scores[idx]]
    sell_set = set(sell_indices)
    buy_indices = [idx for idx in buy_indices if idx not in sell_set]

    price_span = max(float(highs.max() - lows.min()), float(closes[-1]) * 0.02)
    offset = price_span * 0.032

    points: list[TradeSignalPoint] = []
    for num, idx in enumerate(buy_indices, start=1):
        sc = int(buy_scores[idx])
        grade = "적극 매수" if sc >= 74 else ("분할 매수" if sc >= 58 else "관심 매수")
        points.append(
            TradeSignalPoint(
                side="BUY",
                number=num,
                label=f"매수 {num}",
                timestamp=window.index[idx],
                price=float(closes[idx]),
                marker_price=float(lows[idx]) - offset,
                score=sc,
                grade=grade,
                rsi14=round(float(rsis[idx]), 1),
                macd_state=macd_states[idx],
                reasons=tuple(buy_reasons_list[idx] or ["RSI/MACD 지지 반등"]),
            )
        )

    for num, idx in enumerate(sell_indices, start=1):
        sc = int(sell_scores[idx])
        grade = "강력 매도(익절)" if sc >= 74 else ("분할 익절" if sc >= 58 else "경계 매도")
        points.append(
            TradeSignalPoint(
                side="SELL",
                number=num,
                label=f"매도 {num}",
                timestamp=window.index[idx],
                price=float(closes[idx]),
                marker_price=float(highs[idx]) + offset,
                score=sc,
                grade=grade,
                rsi14=round(float(rsis[idx]), 1),
                macd_state=macd_states[idx],
                reasons=tuple(sell_reasons_list[idx] or ["RSI/MACD 저항 둔화"]),
            )
        )

    cur_buy = int(buy_scores[-1])
    cur_sell = int(sell_scores[-1])
    if cur_buy >= 74 and cur_buy > cur_sell:
        verdict = "🟢 적극 매수 적정"
    elif cur_buy >= 56 and cur_buy >= cur_sell:
        verdict = "🟡 분할 매수 검토"
    elif cur_sell >= 68 and cur_sell > cur_buy:
        verdict = "🔴 매수 비적정 · 익절/경계"
    else:
        verdict = "⚪ 관망 / 눌림 대기"

    drivers = (
        buy_reasons_list[-1] if cur_buy >= cur_sell else sell_reasons_list[-1]
    ) or ["추세 중립"]
    assessment = {
        "buy_score": cur_buy,
        "sell_score": cur_sell,
        "verdict": verdict,
        "rsi14": round(float(rsis[-1]), 1),
        "macd_state": macd_states[-1],
        "drivers": " · ".join(drivers[:3]),
    }
    return points, assessment


def analyze_tv_strategies(frame: pd.DataFrame) -> TVConfluenceResult:
    """Run all 5 modern TradingView strategies and synthesize a 0-100 Confluence Score."""
    df = normalize_ohlcv_frame(frame)
    atr14 = _wilder_atr(df, 14)
    st_df = compute_supertrend(df, period=10, multiplier=3.0)
    ut_df = compute_ut_bot(df, key_value=2.0, atr_period=10)
    sqz_df = compute_squeeze_momentum(df)
    vwap_df = compute_vwap_ribbon(df)
    smc = compute_smc(df)
    mom = compute_momentum_divergence(df)

    enriched = pd.concat(
        [
            df,
            st_df,
            ut_df,
            sqz_df,
            vwap_df,
            pd.DataFrame(
                {
                    "atr14": atr14,
                    "rsi14": mom["rsi"],
                    "macd": mom["macd"],
                    "macd_signal": mom["macd_signal"],
                    "macd_hist": mom["macd_hist"],
                    "adx14": mom["adx"],
                },
                index=df.index,
            ),
        ],
        axis=1,
    )

    last = enriched.iloc[-1]
    prev = enriched.iloc[-2]
    close = float(last["close"])
    atr = float(last["atr14"]) if np.isfinite(last["atr14"]) and last["atr14"] > 0 else close * 0.02

    signals: list[StrategySignal] = []
    tags: list[str] = []

    # 1. SMC (Smart Money Concepts) — 20 pts
    smc_score = 0
    smc_parts: list[str] = []
    if smc["bullish_bos"]:
        smc_score += 10
        smc_parts.append("상승 BOS 돌파")
    if smc["liquidity_sweep_bull"]:
        smc_score += 6
        smc_parts.append("유동성 스윕 반전")
    if smc["near_bullish_fvg"] or smc["bullish_fvg_count"] > smc["bearish_fvg_count"]:
        smc_score += 6
        smc_parts.append(f"미충전 상승 FVG {smc['bullish_fvg_count']}개")
    if smc["bearish_bos"] and not smc["bullish_bos"]:
        smc_score = max(0, smc_score - 8)
        smc_parts.append("하락 구조 이탈(BOS)")
    smc_score = min(20, smc_score)
    smc_status = "BULLISH" if smc_score >= 12 else ("BEARISH" if smc["bearish_bos"] and not smc["bullish_bos"] else "NEUTRAL")
    if smc_status == "BULLISH":
        tags.append("SMC 구조상승" + ("+FVG" if smc["bullish_fvg_count"] else ""))
    signals.append(
        StrategySignal(
            key="smc",
            name="SMC (BOS · FVG · 유동성 스윕)",
            category="Smart Money Concepts",
            status=smc_status,
            score=smc_score,
            max_score=20,
            headline=" · ".join(smc_parts) if smc_parts else "박스권 구조 유지",
            detail=(
                f"직전 스윙 고점 {smc['last_swing_high']:,.2f} / 저점 {smc['last_swing_low']:,.2f} · "
                f"상승 FVG {smc['bullish_fvg_count']}개 · 하락 FVG {smc['bearish_fvg_count']}개"
            ),
        )
    )

    # 2. TTM Squeeze Momentum (LazyBear) — 20 pts
    sqz_on = bool(last["squeeze_on"])
    sqz_recent_on = bool(enriched["squeeze_on"].iloc[-5:-1].any())
    sqz_fired = bool((not sqz_on) and sqz_recent_on)
    sqz_mom = float(last["squeeze_mom"]) if np.isfinite(last["squeeze_mom"]) else 0.0
    prev_mom = float(prev["squeeze_mom"]) if np.isfinite(prev["squeeze_mom"]) else 0.0
    mom_rising = sqz_mom > prev_mom
    sqz_score = 0
    if sqz_fired and sqz_mom > 0 and mom_rising:
        sqz_score = 20
        sqz_headline = "스퀴즈 상방 폭발(FIRE)"
        tags.append("TTM Squeeze Fire")
    elif sqz_on and mom_rising:
        sqz_score = 15
        sqz_headline = "변동성 응축(Squeeze ON) · 상방 모멘텀 축적"
        tags.append("Squeeze 응축")
    elif sqz_mom > 0 and mom_rising:
        sqz_score = 14
        sqz_headline = "상승 모멘텀 가속 구간"
    elif mom_rising:
        sqz_score = 9
        sqz_headline = "하락 모멘텀 둔화 · 반등 시도"
    else:
        sqz_score = 3 if sqz_mom > 0 else 0
        sqz_headline = "모멘텀 약화 / 하방 압력"
    sqz_status = "BULLISH" if sqz_score >= 13 else ("NEUTRAL" if sqz_score >= 7 else "BEARISH")
    signals.append(
        StrategySignal(
            key="squeeze",
            name="TTM Squeeze Momentum (LazyBear)",
            category="Volatility Breakout",
            status=sqz_status,
            score=sqz_score,
            max_score=20,
            headline=sqz_headline,
            detail=f"Squeeze {'ON(응축)' if sqz_on else ('FIRED(해제)' if sqz_fired else 'OFF')} · 모멘텀 {sqz_mom:+.3f} ({'상승' if mom_rising else '하락'})",
        )
    )

    # 3. SuperTrend + UT Bot ATR Trailing — 20 pts
    st_dir = int(last["supertrend_dir"])
    ut_pos = int(last["ut_pos"])
    ut_recent_buy = bool(enriched["ut_buy"].iloc[-3:].any())
    st_fresh_flip = bool(st_dir == 1 and int(prev["supertrend_dir"]) == -1)
    trend_score = 0
    if st_dir == 1:
        trend_score += 10
    if ut_pos == 1:
        trend_score += 7
    if ut_recent_buy or st_fresh_flip:
        trend_score += 3
    trend_score = min(20, trend_score)
    trend_status = "BULLISH" if trend_score >= 14 else ("NEUTRAL" if trend_score >= 7 else "BEARISH")
    if trend_status == "BULLISH":
        tags.append("SuperTrend+UT Bot 매수")
    st_val = float(last["supertrend"]) if np.isfinite(last["supertrend"]) else close - 2 * atr
    ut_val = float(last["ut_stop"]) if np.isfinite(last["ut_stop"]) else close - 2 * atr
    signals.append(
        StrategySignal(
            key="supertrend_ut",
            name="SuperTrend + UT Bot ATR 트레일링",
            category="Trend Following",
            status=trend_status,
            score=trend_score,
            max_score=20,
            headline=(
                "SuperTrend·UT Bot 동시 상승"
                + (" (신규 전환)" if (ut_recent_buy or st_fresh_flip) else "")
                if (st_dir == 1 and ut_pos == 1)
                else ("추세 혼조" if st_dir != ut_pos else "SuperTrend·UT Bot 동시 하락")
            ),
            detail=f"SuperTrend {st_val:,.2f} ({'상승' if st_dir == 1 else '하락'}) · UT Bot 스탑 {ut_val:,.2f}",
        )
    )

    # 4. Institutional VWAP + RVOL + EMA Ribbon — 20 pts
    vwap_val = float(last["vwap20"])
    rvol = float(last["rvol"])
    above_vwap = close > vwap_val
    ribbon_bull = bool(last["ema8"] > last["ema21"] > last["ema55"])
    above_ema200 = bool(close > last["ema200"])
    vwap_score = 0
    if above_vwap:
        vwap_score += 8
    if ribbon_bull:
        vwap_score += 6
    if above_ema200:
        vwap_score += 3
    if rvol >= 1.3 and close > float(last["open"]):
        vwap_score += 3
    vwap_score = min(20, vwap_score)
    vwap_status = "BULLISH" if vwap_score >= 13 else ("NEUTRAL" if vwap_score >= 7 else "BEARISH")
    if above_vwap and rvol >= 1.3:
        tags.append(f"VWAP 돌파·RVOL {rvol:.1f}x")
    elif ribbon_bull:
        tags.append("EMA 리본 정배열")
    vwap_gap_pct = (close / vwap_val - 1.0) * 100.0 if vwap_val > 0 else 0.0
    signals.append(
        StrategySignal(
            key="vwap_ribbon",
            name="VWAP + RVOL 거래량 + EMA 리본",
            category="Institutional Flow",
            status=vwap_status,
            score=vwap_score,
            max_score=20,
            headline=(
                f"VWAP 상회 ({vwap_gap_pct:+.1f}%) · RVOL {rvol:.2f}x"
                if above_vwap
                else f"VWAP 하회 ({vwap_gap_pct:+.1f}%) · RVOL {rvol:.2f}x"
            ),
            detail=(
                f"20D VWAP {vwap_val:,.2f} · EMA 리본 {'정배열(8>21>55)' if ribbon_bull else '혼조/역배열'} · "
                f"EMA200 {'상회' if above_ema200 else '하회'}"
            ),
        )
    )

    # 5. RSI Divergence + MACD + ADX Trend Strength — 20 pts
    rsi_val = float(last["rsi14"]) if np.isfinite(last["rsi14"]) else 50.0
    adx_val = float(last["adx14"]) if np.isfinite(last["adx14"]) else 0.0
    div_score = 0
    div_notes: list[str] = []
    if mom["regular_bull_div"]:
        div_score += 9
        div_notes.append("RSI 상승 다이버전스")
        tags.append("RSI 상승 다이버전스")
    elif mom["hidden_bull_div"]:
        div_score += 8
        div_notes.append("히든 상승 다이버전스")
        tags.append("히든 다이버전스")
    elif 40.0 <= rsi_val <= 65.0 and rsi_val > float(prev["rsi14"]):
        div_score += 6
        div_notes.append("RSI 건강 반등")
    if mom["macd_bullish"]:
        div_score += 6
        div_notes.append("MACD 상승 전환")
    if mom["adx_strong_bull"]:
        div_score += 5
        div_notes.append(f"ADX 추세강도 {adx_val:.1f}")
    div_score = min(20, div_score)
    div_status = "BULLISH" if div_score >= 12 else ("NEUTRAL" if div_score >= 6 else "BEARISH")
    signals.append(
        StrategySignal(
            key="divergence_macd",
            name="RSI 다이버전스 · MACD · ADX",
            category="Momentum & Divergence",
            status=div_status,
            score=div_score,
            max_score=20,
            headline=" · ".join(div_notes) if div_notes else f"RSI {rsi_val:.1f} · ADX {adx_val:.1f}",
            detail=f"RSI14 {rsi_val:.1f} · MACD 히스토그램 {'상승' if mom['macd_turning_up'] else '하락'} · ADX14 {adx_val:.1f}",
        )
    )

    total_score = int(sum(sig.score for sig in signals))
    if total_score >= 80:
        grade, bias = "S (강력 매수 컨플루언스)", "STRONG_BUY"
    elif total_score >= 65:
        grade, bias = "A (매수 우위)", "BUY"
    elif total_score >= 45:
        grade, bias = "B (관망 / 눌림 대기)", "WATCH"
    elif total_score >= 30:
        grade, bias = "C (중립 / 약세 혼조)", "NEUTRAL"
    else:
        grade, bias = "D (하락 추세 · 진입 회피)", "AVOID"

    # Dynamic stop: tighter valid level between -2 ATR and SuperTrend/UT Bot when bullish
    atr_stop = close - 2.0 * atr
    candidate_stops = [atr_stop]
    if st_dir == 1 and 0 < st_val < close:
        candidate_stops.append(st_val)
    if ut_pos == 1 and 0 < ut_val < close:
        candidate_stops.append(ut_val)
    dynamic_stop = max(candidate_stops)
    if dynamic_stop >= close * 0.992:
        dynamic_stop = atr_stop
    risk = max(close - dynamic_stop, atr)
    dynamic_target = close + risk * 2.0

    return TVConfluenceResult(
        confluence_score=total_score,
        grade=grade,
        bias=bias,
        signals=tuple(signals),
        active_tags=tuple(tags),
        close=close,
        dynamic_stop=round(dynamic_stop, 4),
        dynamic_target=round(dynamic_target, 4),
        supertrend_direction=st_dir,
        squeeze_on=sqz_on,
        squeeze_fired=sqz_fired,
        fvg_zones=tuple(smc["fvg_zones"]),
        enriched=enriched,
    )
