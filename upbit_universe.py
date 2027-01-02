"""Full Upbit KRW universe screening, warning/liquidity safety gates, regime-aware swing rules, and 9-stage funnel diagnostics.

Design backed by 365-day walk-forward study on live Upbit KRW data (zero lookahead, 0.30% round-trip cost):
  - Full KRW universe scan (all ~310 KRW markets -> exclude investment warnings, halted, and thin coins)
  - BTC regime protection: allow `breakout`, `pullback`, `range`; block `weak`, `crash`, `unknown`
  - Volatility / pump-trap gate: daily ATR(14)/close <= 7.5% & stop cap <= 10% (prevents 25-42% Astra stop rejections)
  - Dual swing setups (never unauthorized scalping):
      A) Pullback bounce: close > MA20 & close > MA60 & MA20 > MA60 + 5d pullback + up-bar + RSI rising (<=74) + vol >= 1.2x
      B) 20d Breakout: close > MA20 + close >= prev 20d high * 0.995 + non-extended (<= MA20 * 1.12, RSI 52..72) + vol >= 1.3x
  - Explicit 9-stage funnel counters & structured drop reasons for UI & SQLite observability.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import swing_lab as lab

KST = ZoneInfo("Asia/Seoul")

# Liquidity & safety thresholds (empirical Upbit KRW distribution)
MIN_KRW_TURNOVER_24H = 1_000_000_000.0     # 24h turnover >= 10억원 (captures ~90 liquid KRW coins vs legacy top-30 63억원 cutoff)
MIN_KRW_AVG20_TURNOVER = 500_000_000.0     # 20-day avg daily turnover >= 5억원 (blocks sudden one-day illiquid spikes)
MIN_SWING_ATR_PCT = 0.010                  # Exclude fiat-pegged / zero-volatility stablecoins (ATR < 1.0%)
MAX_SWING_ATR_PCT = 0.075                  # Walk-forward verified: ATR > 7.5% drops OOS PF from 1.15 -> 0.83 & doubles MDD
MAX_SWING_STOP_PCT = 0.10                  # Cap initial stop-loss distance at 10% (prevents Astra 25-42% stop rejections)
MIN_SWING_RR = 1.65                        # Minimum planned reward-to-risk ratio for swing entries
MAX_ORDERBOOK_SPREAD_PCT = 0.30            # Live orderbook spread must be <= 0.30% (matches lab.quote_fill 0.003)
MAX_TICKER_STALE_SECONDS = 1800.0          # Exclude markets with no trade for > 30 minutes (halted / dead)

# USD/fiat-pegged stablecoins excluded from speculative crypto swing scanning
STABLECOIN_MARKETS: frozenset[str] = frozenset(
    {
        "KRW-USDT",
        "KRW-USDC",
        "KRW-USDS",
        "KRW-DAI",
        "KRW-FDUSD",
        "KRW-TUSD",
        "KRW-PYUSD",
        "KRW-USD1",
        "KRW-RLUSD",
    }
)

# Upbit market_event.caution flags that indicate structural manipulation / severe price dislocation
HARD_BLOCK_CAUTION_FLAGS: frozenset[str] = frozenset(
    {
        "CONCENTRATION_OF_SMALL_ACCOUNTS",
        "GLOBAL_PRICE_DIFFERENCES",
    }
)

# Meaningful intraday bar thresholds (prevents useless re-screening of flat coins while catching real breakouts)
INTRADAY_MIN_CHANGE_PCT = 1.5              # >= +1.5% above 09:00 KST open
INTRADAY_MIN_VOL_RATIO = 0.60              # OR observed today volume >= 60% of 20d avg daily volume


def classify_upbit_market_entry(
    market_info: dict[str, Any],
    ticker_row: dict[str, Any] | None,
    *,
    now_ts: float,
    min_turnover_24h: float = MIN_KRW_TURNOVER_24H,
) -> tuple[str, str, dict[str, Any]]:
    """Classify one KRW market into eligible / warning_excluded / caution_excluded / halted_excluded / low_liquidity.

    Returns (status, reason, record_dict).
    """
    ticker = str(market_info.get("market") or "").upper()
    name = str(market_info.get("korean_name") or ticker)
    ev = market_info.get("market_event") or {}
    is_warning = bool(ev.get("warning")) or str(market_info.get("market_warning") or "").upper() == "CAUTION"
    caution_map = ev.get("caution") if isinstance(ev.get("caution"), dict) else {}
    caution_flags = sorted(str(k) for k, v in caution_map.items() if v)

    base: dict[str, Any] = {
        "ticker": ticker,
        "name": name,
        "caution_flags": caution_flags,
        "turnover_24h": 0.0,
    }

    if is_warning:
        return "warning_excluded", "업비트 투자유의 지정 종목 제외", base

    if ticker in STABLECOIN_MARKETS:
        return "caution_excluded", "스테이블코인 스윙 제외", base

    hard_cautions = [f for f in caution_flags if f in HARD_BLOCK_CAUTION_FLAGS]
    if hard_cautions:
        return "caution_excluded", f"업비트 위험 경보 제외({', '.join(hard_cautions)})", base

    if not isinstance(ticker_row, dict):
        return "halted_excluded", "실시간 티커 미수신(거래정지·상장폐지 의심)", base

    try:
        price = float(ticker_row.get("trade_price") or 0.0)
        opening = float(ticker_row.get("opening_price") or 0.0)
        high = float(ticker_row.get("high_price") or 0.0)
        low = float(ticker_row.get("low_price") or 0.0)
        vol_24h = float(ticker_row.get("acc_trade_volume_24h") or 0.0)
        vol_day = float(ticker_row.get("acc_trade_volume") or 0.0)
        turnover_24h = float(ticker_row.get("acc_trade_price_24h") or 0.0)
        trade_ts_ms = float(ticker_row.get("trade_timestamp") or ticker_row.get("timestamp") or 0.0)
    except (TypeError, ValueError):
        return "halted_excluded", "티커 수치 형식 오류", base

    base.update(
        {
            "price": price,
            "open": opening,
            "high": high,
            "low": low,
            "volume_day": vol_day,
            "volume_24h": vol_24h,
            "turnover_24h": turnover_24h,
            "trade_timestamp": trade_ts_ms / 1000.0 if trade_ts_ms > 0 else 0.0,
        }
    )

    if not all(math.isfinite(x) and x > 0 for x in (price, opening, high, low)) or not (low <= min(opening, price) <= max(opening, price) <= high):
        return "halted_excluded", "시세 범위 이상 또는 거래 중단", base
    if vol_24h <= 0 or not math.isfinite(turnover_24h) or turnover_24h <= 0:
        return "halted_excluded", "24시간 거래량 0(거래정지)", base
    if trade_ts_ms > 0 and (now_ts - trade_ts_ms / 1000.0) > MAX_TICKER_STALE_SECONDS:
        return "halted_excluded", "최근 30분 이상 체결 없음(유동성 단절/거래정지)", base

    if ticker != "KRW-BTC" and turnover_24h < min_turnover_24h:
        return (
            "low_liquidity",
            f"24시간 거래대금 부족({turnover_24h / 1e8:.1f}억 < {min_turnover_24h / 1e8:.0f}억)",
            base,
        )

    return "eligible", "ok", base


def evaluate_btc_swing_regime(btc_frame: pd.DataFrame | None) -> tuple[str, bool, str, dict[str, Any]]:
    """Evaluate BTC market regime for Upbit swing trading.

    Walk-forward verified policy:
      - `breakout`, `pullback`, `range`: ALLOW new swing entries (range avoids false block when BTC dips 0.5% under MA20)
      - `weak`, `crash`, `unknown`: BLOCK new swing entries (protects capital during bear trends & dumps)
    """
    if btc_frame is None or len(btc_frame) < 20:
        return "unknown", False, "BTC 확정 일봉 20개 미만(국면 미확인)", {}

    closes = pd.to_numeric(btc_frame["close"], errors="coerce").dropna()
    if len(closes) < 20:
        return "unknown", False, "BTC 종가 결측", {}

    close = float(closes.iloc[-1])
    ma20 = float(closes.tail(20).mean())
    ma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else ma20
    ret_1d = (close / float(closes.iloc[-2]) - 1.0) * 100.0 if len(closes) >= 2 else 0.0
    ret_5d = (close / float(closes.iloc[-6]) - 1.0) * 100.0 if len(closes) >= 6 else 0.0
    above_ma20 = bool(close > ma20)

    regime = lab.regime(btc_frame) if len(closes) >= 50 else ("breakout" if above_ma20 else "weak")
    meta = {
        "btc_close": round(close, 2),
        "btc_ma20": round(ma20, 2),
        "btc_ma50": round(ma50, 2),
        "btc_above_ma20": above_ma20,
        "btc_ret_1d_pct": round(ret_1d, 2),
        "btc_ret_5d_pct": round(ret_5d, 2),
        "regime": regime,
    }

    if regime == "crash":
        return regime, False, f"BTC 급락장(crash · 1일 {ret_1d:+.1f}% · 5일 {ret_5d:+.1f}%) 진입 차단", meta
    if regime == "weak":
        return regime, False, f"BTC 약세장(weak · MA20·MA50 하회) 진입 차단", meta
    if regime == "unknown":
        return regime, False, "BTC 시장 국면 미확인", meta

    label = lab.STYLES.get(regime, regime)
    pos_txt = "MA20 상회" if above_ma20 else "MA20 근접 횡보"
    return regime, True, f"BTC {label}({regime} · {pos_txt}) — 스윙 탐색 허용", meta


def check_coin_historical_liquidity(
    frame: pd.DataFrame | None,
    *,
    min_avg20_turnover: float = MIN_KRW_AVG20_TURNOVER,
) -> tuple[bool, str, float]:
    """Verify 20-day average daily KRW turnover on confirmed candles to block one-day pump spikes."""
    if frame is None or len(frame) < 20:
        return False, "확정 일봉 20개 미만", 0.0
    tail20 = frame.tail(20)
    closes = pd.to_numeric(tail20["close"], errors="coerce")
    vols = pd.to_numeric(tail20["volume"], errors="coerce")
    if closes.isna().any() or vols.isna().any():
        return False, "최근 20일 거래대금 결측", 0.0
    if (vols.tail(3) <= 0).any():
        return False, "최근 3일 내 거래량 0(거래정지 의심)", 0.0
    avg20_turnover = float((closes * vols).mean())
    if avg20_turnover < min_avg20_turnover:
        return (
            False,
            f"20일 평균 거래대금 부족({avg20_turnover / 1e8:.1f}억 < {min_avg20_turnover / 1e8:.0f}억)",
            avg20_turnover,
        )
    return True, "ok", avg20_turnover


def build_forming_intraday_frame(
    confirmed_frame: pd.DataFrame,
    ticker_row: dict[str, Any],
    trade_day: Any,
) -> tuple[pd.DataFrame | None, bool]:
    """Build a temporary forming daily candle from Upbit live `/v1/ticker` if meaningful intraday move occurred.

    Never mutates `confirmed_frame`. Uses ONLY already observed `acc_trade_volume` (no volume extrapolation).
    Returns (combined_frame_or_None, had_meaningful_change).
    """
    if confirmed_frame is None or confirmed_frame.empty or not isinstance(ticker_row, dict):
        return None, False
    try:
        o = float(ticker_row.get("open") or ticker_row.get("opening_price") or 0.0)
        h = float(ticker_row.get("high") or ticker_row.get("high_price") or 0.0)
        l = float(ticker_row.get("low") or ticker_row.get("low_price") or 0.0)
        c = float(ticker_row.get("price") or ticker_row.get("trade_price") or 0.0)
        v = float(ticker_row.get("volume_day") or ticker_row.get("acc_trade_volume") or 0.0)
    except (TypeError, ValueError):
        return None, False

    if not all(math.isfinite(x) and x > 0 for x in (o, h, l, c, v)):
        return None, False
    if not (l <= min(o, c) <= max(o, c) <= h):
        return None, False

    # Confirm today's forming bar is strictly AFTER the latest confirmed candle
    last_ts = pd.Timestamp(confirmed_frame.index[-1])
    target_ts = pd.Timestamp(datetime(trade_day.year, trade_day.month, trade_day.day, 9, 0, tzinfo=KST))
    if last_ts.tzinfo is None:
        target_ts = target_ts.tz_localize(None)
    if target_ts <= last_ts:
        return None, False

    # Meaningful intraday change check: must be an up-bar AND either >= +1.5% above open OR >= 60% of 20d avg volume
    avg20_vol = float(pd.to_numeric(confirmed_frame["volume"], errors="coerce").tail(20).mean() or 0.0)
    pct_from_open = (c / o - 1.0) * 100.0
    vol_ratio = (v / avg20_vol) if avg20_vol > 0 else 0.0
    meaningful = (c > o) and (pct_from_open >= INTRADAY_MIN_CHANGE_PCT or vol_ratio >= INTRADAY_MIN_VOL_RATIO)
    if not meaningful:
        return None, False

    live_row = pd.DataFrame(
        [{"open": o, "high": h, "low": l, "close": c, "volume": v}],
        index=pd.DatetimeIndex([target_ts]),
    )
    combined = pd.concat([confirmed_frame[["open", "high", "low", "close", "volume"]], live_row])
    return combined, True


def format_funnel_scan_note(funnel: dict[str, Any]) -> str:
    """Render concise single-line summary for `session['scan_note']` and dashboard cards."""
    btc = funnel.get("btc") or {}
    reg = str(btc.get("regime") or "unknown")
    reg_label = lab.STYLES.get(reg, reg)
    total = funnel.get("krw_total", 0)
    safe = funnel.get("safety_passed", 0)
    liq = funnel.get("liquidity_passed", 0)
    tech = funnel.get("technical_passed", 0)
    tech_conf = funnel.get("technical_confirmed", 0)
    tech_intra = funnel.get("technical_intraday", 0)
    quote_ok = funnel.get("quote_passed", 0)
    ai_rev = funnel.get("ai_reviewed", 0)
    risk_ok = funnel.get("risk_passed", 0)
    filled = funnel.get("filled", 0)
    drops = funnel.get("drops") or {}

    parts = [
        f"원화 {total}→안전 {safe}→유동성 {liq}",
        f"BTC {reg_label}({reg})",
        f"기술통과 {tech}(일봉 {tech_conf}·장중 {tech_intra})",
        f"시세확인 {quote_ok}→AI심사 {ai_rev}→위험통과 {risk_ok}→체결 {filled}",
    ]
    reasons: list[str] = []
    if not btc.get("allowed", True):
        reasons.append(str(btc.get("reason") or "BTC 차단"))
    if drops.get("warning_excluded"):
        reasons.append(f"유의제외 {drops['warning_excluded']}")
    if drops.get("low_liquidity"):
        reasons.append(f"저유동 {drops['low_liquidity']}")
    if drops.get("volatility_cap"):
        reasons.append(f"고변동성차단 {drops['volatility_cap']}")
    if drops.get("rereview_wait"):
        reasons.append(f"재심사대기 {drops['rereview_wait']}")
    if drops.get("ai_rejected"):
        reasons.append(f"AI거절 {drops['ai_rejected']}")
    if drops.get("ai_limited"):
        reasons.append("심사한도대기")
    if drops.get("risk_blocked"):
        reasons.append(f"위험차단 {drops['risk_blocked']}")
    if drops.get("no_fill"):
        reasons.append(f"미체결 {drops['no_fill']}")
    if reasons:
        parts.append("사유: " + " · ".join(reasons[:5]))
    return " | ".join(parts)


def build_funnel_stage_rows(funnel: dict[str, Any]) -> list[dict[str, Any]]:
    """Build display-ready 9-stage funnel table rows for Streamlit UI (`astra_ui.py` & `minhoview_ui_v2.py`)."""
    drops = funnel.get("drops") or {}
    btc = funnel.get("btc") or {}
    reg = str(btc.get("regime") or "unknown")
    btc_note = str(btc.get("reason") or lab.STYLES.get(reg, reg))
    return [
        {
            "단계": "1. 업비트 원화마켓 전체",
            "통과": int(funnel.get("krw_total", 0)),
            "탈락/제외": 0,
            "근거": "전체 KRW 상장 마켓 조회",
        },
        {
            "단계": "2. 유의·정지·경보 제외",
            "통과": int(funnel.get("safety_passed", 0)),
            "탈락/제외": int(drops.get("warning_excluded", 0))
            + int(drops.get("caution_excluded", 0))
            + int(drops.get("halted_excluded", 0)),
            "근거": (
                f"투자유의 {drops.get('warning_excluded', 0)} · "
                f"위험경보 {drops.get('caution_excluded', 0)} · "
                f"거래정지/미수신 {drops.get('halted_excluded', 0)}"
            ),
        },
        {
            "단계": "3. 유동성·일봉 확보",
            "통과": int(funnel.get("liquidity_passed", 0)),
            "탈락/제외": int(drops.get("low_liquidity", 0)) + int(drops.get("missing_bars", 0)),
            "근거": (
                f"24h<10억/20일평균<5억 제외 {drops.get('low_liquidity', 0)} · "
                f"일봉부족/오류 {drops.get('missing_bars', 0)}"
            ),
        },
        {
            "단계": "4. BTC 시장 상태",
            "통과": int(funnel.get("btc_passed", 0)),
            "탈락/제외": int(drops.get("btc_block", 0)),
            "근거": btc_note,
        },
        {
            "단계": "5. 기술조건·변동성 필터",
            "통과": int(funnel.get("technical_passed", 0)),
            "탈락/제외": int(drops.get("volatility_cap", 0)) + int(drops.get("tech_miss", 0)),
            "근거": (
                f"확정봉 {funnel.get('technical_confirmed', 0)} + 장중변화 {funnel.get('technical_intraday', 0)} "
                f"(과변동성 ATR>7.5% 차단 {drops.get('volatility_cap', 0)} · 조건미충족 {drops.get('tech_miss', 0)})"
            ),
        },
        {
            "단계": "6. 실시간 시세·호가 확인",
            "통과": int(funnel.get("quote_passed", 0)),
            "탈락/제외": int(drops.get("stale_quote", 0)) + int(drops.get("wide_spread", 0)),
            "근거": (
                f"시세지연/누락 {drops.get('stale_quote', 0)} · "
                f"스프레드>0.30% {drops.get('wide_spread', 0)}"
            ),
        },
        {
            "단계": "7. AI(Astra) 최종 심사",
            "통과": int(funnel.get("ai_approved", 0)),
            "탈락/제외": int(drops.get("ai_rejected", 0))
            + int(drops.get("rereview_wait", 0))
            + int(drops.get("ai_limited", 0))
            + int(drops.get("ai_error", 0)),
            "근거": (
                f"심사 {funnel.get('ai_reviewed', 0)}건 "
                f"(승인 {funnel.get('ai_approved', 0)} · 거절 {drops.get('ai_rejected', 0)} · "
                f"재심사대기 {drops.get('rereview_wait', 0)} · 한도대기 {drops.get('ai_limited', 0)} · 오류 {drops.get('ai_error', 0)})"
            ),
        },
        {
            "단계": "8. 위험·비중·한도 검사",
            "통과": int(funnel.get("risk_passed", 0)),
            "탈락/제외": int(drops.get("risk_blocked", 0)),
            "근거": f"비중/낙폭/그룹/보유한도 차단 {drops.get('risk_blocked', 0)}건",
        },
        {
            "단계": "9. 모의 체결 완료",
            "통과": int(funnel.get("filled", 0)),
            "탈락/제외": int(drops.get("no_fill", 0)),
            "근거": f"승인 후 호가·가격범위 미체결 {drops.get('no_fill', 0)}건",
        },
    ]
