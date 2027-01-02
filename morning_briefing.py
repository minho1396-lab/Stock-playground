"""Independent 06:00 KST Morning Briefing generator & approved Telegram group sender.

Completely decoupled from trading bots, ML/learning pipelines, paper/live broker
accounts, and the real-time fill notifier (`minho-telegram-notifier`). Any error
here never impacts order execution, paper ledgers, or fill notifications.

Sections:
  0. 과천시 오늘의 날씨 (기상청·에어코리아 공식 출처 + 관측 시각, 과천시 단위 고정)
  1. 미국 증시 마감 (NASDAQ, S&P 500, DOW, SOX, VIX 정규장 + 핵심 배경)
  2. 관심 종목 동향 (설정 관리, 기본 TSLA·APPS·NVDA, 정규장/시간외 분리 + 뉴스)
  3. 국내 증시 및 야간 선물 (KOSPI, KOSDAQ, 야간/정규 코스피200 선물, 개장/휴장)
  4. CNN Fear & Greed (최신 지수, 전일 대비 변화, 심리 구간 + CNN Business 참고)
  5. 미국·글로벌 주요 뉴스 (3~5개 한국어 요약 + 원문 링크)
  6. 주요 경제 일정 (★★★ 고중요도 기준, 밤사이 결과 + 오늘 KST 예정)
  7. 국내 주목 테마·종목 (3~5개 업종·대표 종목·요인, 매수 추천 금지)
  8. 나스닥100 과매도(Wilder RSI 14) & 코인 동향(BTC·ETH 24h + 업비트)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Callable
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import requests

import session_watch as sw
from telegram_fill_notifier import (
    TELEGRAM_MAX_MESSAGE_CHARS,
    sanitize_text,
    send_telegram_group_message,
    split_telegram_message,
    validate_telegram_group_config,
)

LOGGER = logging.getLogger("minho.morning_briefing")
KST = ZoneInfo("Asia/Seoul")
NY_TZ = ZoneInfo("America/New_York")

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "morning_briefing.sqlite3"
DEFAULT_CONFIG_PATH = DEFAULT_DATA_DIR / "morning_briefing_config.json"

DEFAULT_WATCHLIST: tuple[str, ...] = ("TSLA", "APPS", "NVDA")

# Gwacheon-si administrative code (fixed to city level only; never personal address)
GWACHEON_KMA_CODE = "4129052000"
GWACHEON_LAT = 37.4292
GWACHEON_LON = 126.9876

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
}

US_INDICES: tuple[tuple[str, str], ...] = (
    ("^IXIC", "나스닥"),
    ("^GSPC", "S&P 500"),
    ("^DJI", "다우존스"),
    ("^SOX", "필라델피아 반도체(SOX)"),
    ("^VIX", "VIX"),
)

MACRO_AUX_TICKERS: tuple[tuple[str, str, str], ...] = (
    ("^TNX", "미 10년물 국채금리", "%"),
    ("KRW=X", "원/달러 환율", "원"),
    ("CL=F", "WTI 유가", "$"),
    ("EWY", "MSCI Korea ETF(EWY)", "$"),
)

# Curated fallback Nasdaq-100 constituent list (used if live Wikipedia list fetch fails)
NASDAQ100_FALLBACK: tuple[str, ...] = (
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "ALNY", "AMAT", "AMD",
    "AMGN", "AMZN", "APP", "ARM", "ASML", "AVGO", "AXON", "AZN", "BIIB", "BKNG",
    "BKR", "CCEP", "CDNS", "CDW", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD",
    "CSCO", "CSGP", "CSX", "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EXC", "FANG",
    "FAST", "FTNT", "GEHC", "GFS", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "INTC",
    "INTU", "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "LULU", "MAR", "MCHP",
    "MDB", "MDLZ", "MELI", "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR", "MU",
    "NFLX", "NVDA", "NXPI", "ODFL", "ON", "ORLY", "PANW", "PAYX", "PCAR", "PDD",
    "PEP", "PLTR", "PYPL", "QCOM", "REGN", "ROP", "ROST", "SBUX", "SHOP", "SNPS",
    "STX", "TEAM", "TMUS", "TSLA", "TTD", "TTWO", "TXN", "VRSK", "VRTX", "WDAY",
    "WDC", "XEL", "ZS",
)

FEAR_GREED_KR: dict[str, str] = {
    "extreme fear": "극단적 공포",
    "fear": "공포",
    "neutral": "중립",
    "greed": "탐욕",
    "extreme greed": "극단적 탐욕",
}

WMO_WEATHER_KR: dict[int, str] = {
    0: "맑음",
    1: "대체로 맑음",
    2: "구름 조금",
    3: "흐림",
    45: "안개",
    48: "상고대 안개",
    51: "약한 이슬비",
    53: "이슬비",
    55: "강한 이슬비",
    61: "약한 비",
    63: "비",
    65: "강한 비",
    71: "약한 눈",
    73: "눈",
    75: "강한 눈",
    77: "싸락눈",
    80: "약한 소나기",
    81: "소나기",
    82: "강한 소나기",
    85: "약한 눈보라",
    86: "눈보라",
    95: "뇌우",
}

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS briefing_runs (
    run_date TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    parts_total INTEGER NOT NULL DEFAULT 0,
    parts_sent INTEGER NOT NULL DEFAULT 0,
    message_ids TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    sent_at REAL,
    last_error TEXT
);
"""


# ---------------------------------------------------------------------------
# Configuration & Helpers
# ---------------------------------------------------------------------------


def load_briefing_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load watchlist & briefing settings from JSON config + env override (no personal/account info)."""
    cfg: dict[str, Any] = {
        "watchlist": list(DEFAULT_WATCHLIST),
        "location": "경기도 과천시",
        "kma_code": GWACHEON_KMA_CODE,
        "ai_enabled": True,
    }
    p = Path(config_path)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                wl = raw.get("watchlist")
                if isinstance(wl, list):
                    cleaned = [
                        str(x).strip().upper()
                        for x in wl
                        if re.fullmatch(r"[A-Z0-9.\-]{1,12}", str(x).strip().upper())
                    ]
                    if cleaned:
                        cfg["watchlist"] = list(dict.fromkeys(cleaned))
                if isinstance(raw.get("ai_enabled"), bool):
                    cfg["ai_enabled"] = raw["ai_enabled"]
        except Exception as exc:
            LOGGER.warning("브리핑 설정 파일 로드 보류(%s): %s", type(exc).__name__, sanitize_text(exc))

    env_wl = os.getenv("BRIEFING_WATCHLIST", "").strip()
    if env_wl:
        parsed = [
            tok.strip().upper()
            for tok in env_wl.split(",")
            if re.fullmatch(r"[A-Z0-9.\-]{1,12}", tok.strip().upper())
        ]
        if parsed:
            cfg["watchlist"] = list(dict.fromkeys(parsed))

    env_ai = os.getenv("BRIEFING_AI_ENABLED", "").strip().lower()
    if env_ai in {"0", "false", "no", "off"}:
        cfg["ai_enabled"] = False
    elif env_ai in {"1", "true", "yes", "on"}:
        cfg["ai_enabled"] = True

    return cfg


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_num_str(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _finite(raw)
    cleaned = str(raw).strip().replace(",", "").replace("%", "").replace("+", "")
    if not cleaned or cleaned in {"-", "--", "N/A"}:
        return None
    return _finite(cleaned)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "미확인"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f}%"


def _fmt_price(val: float | None, *, prefix: str = "", suffix: str = "", decimals: int = 2) -> str:
    if val is None:
        return "미확인"
    return f"{prefix}{val:,.{decimals}f}{suffix}"


def _trend_arrow(val: float | None) -> str:
    if val is None:
        return "▫️"
    if val > 0:
        return "🔴▲"
    if val < 0:
        return "🔵▼"
    return "➖"


def _pm10_grade(val: float | None) -> str:
    if val is None:
        return "미확인"
    if val <= 30:
        return "좋음"
    if val <= 80:
        return "보통"
    if val <= 150:
        return "나쁨"
    return "매우나쁨"


def _pm25_grade(val: float | None) -> str:
    if val is None:
        return "미확인"
    if val <= 15:
        return "좋음"
    if val <= 35:
        return "보통"
    if val <= 75:
        return "나쁨"
    return "매우나쁨"


def compute_wilder_rsi(closes: pd.Series | list[float] | np.ndarray, period: int = 14) -> float | None:
    """Compute exact Wilder's RSI(period) on daily closing prices.

    Uses Wilder's canonical initialization (SMA of first `period` gains/losses) followed
    by recursive smoothing: avg = (prev_avg * (period - 1) + cur) / period.
    Returns None when fewer than `period + 1` finite positive closes exist.
    """
    arr = np.asarray(closes, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) < period + 1:
        return None
    deltas = np.diff(arr)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return round(float(rsi), 2) if math.isfinite(rsi) else None


# ---------------------------------------------------------------------------
# Section 0: Gwacheon Weather (KMA + AirKorea official, Open-Meteo fallback)
# ---------------------------------------------------------------------------


def fetch_gwacheon_weather(
    *,
    session: Any = requests,
    now_kst: datetime | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch Gwacheon-si official weather & air quality (KMA + AirKorea primary, Open-Meteo fallback)."""
    now = (now_kst or datetime.now(KST)).astimezone(KST)
    result: dict[str, Any] = {
        "location": "경기도 과천시",
        "source": "기상청·에어코리아",
        "observed_at": "미확인",
        "current_temp_c": None,
        "feels_like_c": None,
        "today_min_c": None,
        "today_max_c": None,
        "today_rain_prob_pct": None,
        "today_sky": "미확인",
        "pm10": None,
        "pm10_grade": "미확인",
        "pm25": None,
        "pm25_grade": "미확인",
        "warnings": [],
        "tomorrow_summary": "미확인",
        "ok": False,
    }

    # 1) KMA current weather + integrated AirKorea PM10/PM2.5 + local impact/warning notice
    try:
        r_cur = session.get(
            f"https://www.kma.go.kr/w/wnuri-fct2021/main/current-weather.do?code={GWACHEON_KMA_CODE}",
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r_cur.status_code == 200 and r_cur.text:
            soup = BeautifulSoup(r_cur.text, "html.parser")
            tokens = [t.strip() for t in soup.stripped_strings if t.strip()]
            joined = " | ".join(tokens)

            m_obs = re.search(r"(\d{2}\.\d{2}\.\([월화수목금토일]\)\s*\d{2}:\d{2})", joined)
            if m_obs:
                result["observed_at"] = f"{m_obs.group(1)} KST"

            m_temp = re.search(r"기온:\s*\|\s*([+-]?\d+(?:\.\d+)?)\s*\|\s*℃", joined)
            if not m_temp:
                m_temp = re.search(r"([+-]?\d+(?:\.\d+)?)\s*℃", joined)
            if m_temp:
                result["current_temp_c"] = _finite(m_temp.group(1))

            m_feel = re.search(r"체감\(([+-]?\d+(?:\.\d+)?)℃\)", joined)
            if m_feel:
                result["feels_like_c"] = _finite(m_feel.group(1))

            m_pm25 = re.search(r"초미세먼지\s*\|\s*\(PM2\.5\)\s*\|\s*(\d+(?:\.\d+)?)\s*\|\s*㎍/m³\s*\|\s*([가-힣]+)", joined)
            if m_pm25:
                result["pm25"] = _finite(m_pm25.group(1))
                result["pm25_grade"] = m_pm25.group(2)

            m_pm10 = re.search(r"(?<!초)미세먼지\s*\|\s*\(PM10\)\s*\|\s*(\d+(?:\.\d+)?)\s*\|\s*㎍/m³\s*\|\s*([가-힣]+)", joined)
            if m_pm10:
                result["pm10"] = _finite(m_pm10.group(1))
                result["pm10_grade"] = m_pm10.group(2)

            # Regional warnings / impact advisories (e.g., "한파영향예보 , 한파 주의보 발효중")
            warns: list[str] = []
            for m_w in re.finditer(r"해당지역에\s*\|\s*(.{2,120}?)\s*\|\s*발효중", joined):
                for part in re.split(r"[|,]", m_w.group(1)):
                    w = " ".join(part.split()).strip()
                    if w and len(w) >= 2 and w not in warns:
                        warns.append(w)
            for m_w2 in re.finditer(r"([가-힣\s]{2,14}(?:주의보|경보|특보))\s*(?:\|\s*)?발효", joined):
                w = " ".join(m_w2.group(1).split()).strip()
                if w and w not in warns:
                    warns.append(w)
            result["warnings"] = warns
            if result["current_temp_c"] is not None:
                result["ok"] = True
    except Exception as exc:
        LOGGER.warning("기상청 과천 실황 조회 보류(%s): %s", type(exc).__name__, sanitize_text(exc))

    # 2) KMA digital short-term forecast (today min/max/rain + tomorrow change)
    try:
        r_fct = session.get(
            f"https://www.kma.go.kr/w/wnuri-fct2021/main/digital-forecast.do?code={GWACHEON_KMA_CODE}&hr1=Y",
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r_fct.status_code == 200 and r_fct.text:
            soup2 = BeautifulSoup(r_fct.text, "html.parser")
            joined2 = " | ".join(t.strip() for t in soup2.stripped_strings if t.strip())

            def _parse_day_block(label: str) -> dict[str, Any] | None:
                m = re.search(
                    rf"(?:^|\|\s*){label}\s*\|\s*오전\s*\|\s*([^|]+)\|\s*오후\s*\|\s*([^|]+)\|\s*"
                    rf"최저\s*:\s*\|\s*([+-]?\d+)℃\s*\|\s*최고\s*:\s*\|\s*([+-]?\d+)℃\s*\|\s*"
                    rf"오전 강수확률\s*\|\s*([^|]+)\|\s*오후 강수확률\s*\|\s*([^|]+)",
                    joined2,
                )
                if not m:
                    return None
                am_sky, pm_sky = m.group(1).strip(), m.group(2).strip()
                tmin, tmax = _finite(m.group(3)), _finite(m.group(4))
                am_p = _parse_num_str(m.group(5))
                pm_p = _parse_num_str(m.group(6))
                probs = [x for x in (am_p, pm_p) if x is not None]
                return {
                    "am_sky": am_sky,
                    "pm_sky": pm_sky,
                    "min_c": tmin,
                    "max_c": tmax,
                    "am_prob": am_p,
                    "pm_prob": pm_p,
                    "max_prob": max(probs) if probs else None,
                }

            today_b = _parse_day_block("오늘")
            if today_b:
                result["today_min_c"] = today_b["min_c"]
                result["today_max_c"] = today_b["max_c"]
                result["today_rain_prob_pct"] = today_b["max_prob"]
                skies = [s for s in (today_b["am_sky"], today_b["pm_sky"]) if s and s != "-"]
                if skies:
                    result["today_sky"] = skies[0] if len(set(skies)) == 1 else f"오전 {today_b['am_sky']} → 오후 {today_b['pm_sky']}"
                result["ok"] = True

            tom_b = _parse_day_block("내일")
            if tom_b:
                t_min = f"{tom_b['min_c']:.0f}℃" if tom_b["min_c"] is not None else "미확인"
                t_max = f"{tom_b['max_c']:.0f}℃" if tom_b["max_c"] is not None else "미확인"
                t_prob = f"강수확률 최대 {tom_b['max_prob']:.0f}%" if tom_b["max_prob"] is not None else "강수확률 미확인"
                t_sky = (
                    tom_b["am_sky"]
                    if tom_b["am_sky"] == tom_b["pm_sky"]
                    else f"오전 {tom_b['am_sky']} → 오후 {tom_b['pm_sky']}"
                )
                result["tomorrow_summary"] = f"{t_min}~{t_max} · {t_sky} ({t_prob})"
    except Exception as exc:
        LOGGER.warning("기상청 과천 예보 조회 보류(%s): %s", type(exc).__name__, sanitize_text(exc))

    # 3) Fallback to Open-Meteo ONLY for fields missing from KMA/AirKorea
    need_weather_fb = (
        result["current_temp_c"] is None
        or result["today_min_c"] is None
        or result["today_max_c"] is None
    )
    need_air_fb = result["pm10"] is None or result["pm25"] is None
    used_fb = False

    if need_weather_fb:
        try:
            r_om = session.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": GWACHEON_LAT,
                    "longitude": GWACHEON_LON,
                    "current": "temperature_2m,apparent_temperature,weather_code",
                    "daily": "temperature_2m_min,temperature_2m_max,precipitation_probability_max,weather_code",
                    "timezone": "Asia/Seoul",
                    "forecast_days": 2,
                },
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if r_om.status_code == 200:
                om = r_om.json()
                cur = om.get("current") or {}
                daily = om.get("daily") or {}
                if result["current_temp_c"] is None:
                    result["current_temp_c"] = _finite(cur.get("temperature_2m"))
                if result["feels_like_c"] is None:
                    result["feels_like_c"] = _finite(cur.get("apparent_temperature"))
                if result["observed_at"] == "미확인" and cur.get("time"):
                    result["observed_at"] = f"{cur['time'].replace('T', ' ')} KST"
                mins = daily.get("temperature_2m_min") or []
                maxs = daily.get("temperature_2m_max") or []
                probs = daily.get("precipitation_probability_max") or []
                codes = daily.get("weather_code") or []
                if result["today_min_c"] is None and mins:
                    result["today_min_c"] = _finite(mins[0])
                if result["today_max_c"] is None and maxs:
                    result["today_max_c"] = _finite(maxs[0])
                if result["today_rain_prob_pct"] is None and probs:
                    result["today_rain_prob_pct"] = _finite(probs[0])
                if result["today_sky"] == "미확인" and codes:
                    result["today_sky"] = WMO_WEATHER_KR.get(int(codes[0]), "미확인")
                if result["tomorrow_summary"] == "미확인" and len(mins) >= 2 and len(maxs) >= 2:
                    t_sky = WMO_WEATHER_KR.get(int(codes[1]), "미확인") if len(codes) >= 2 else "미확인"
                    t_prob = f"강수확률 최대 {float(probs[1]):.0f}%" if len(probs) >= 2 and _finite(probs[1]) is not None else "강수확률 미확인"
                    result["tomorrow_summary"] = f"{float(mins[1]):.0f}℃~{float(maxs[1]):.0f}℃ · {t_sky} ({t_prob})"
                used_fb = True
                result["ok"] = True
        except Exception as exc:
            LOGGER.warning("Open-Meteo 날씨 보조 조회 보류(%s)", type(exc).__name__)

    if need_air_fb:
        try:
            r_aq = session.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={
                    "latitude": GWACHEON_LAT,
                    "longitude": GWACHEON_LON,
                    "current": "pm10,pm2_5",
                    "timezone": "Asia/Seoul",
                },
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if r_aq.status_code == 200:
                aq = (r_aq.json() or {}).get("current") or {}
                if result["pm10"] is None and _finite(aq.get("pm10")) is not None:
                    result["pm10"] = _finite(aq.get("pm10"))
                    result["pm10_grade"] = _pm10_grade(result["pm10"])
                    used_fb = True
                if result["pm25"] is None and _finite(aq.get("pm2_5")) is not None:
                    result["pm25"] = _finite(aq.get("pm2_5"))
                    result["pm25_grade"] = _pm25_grade(result["pm25"])
                    used_fb = True
        except Exception as exc:
            LOGGER.warning("Open-Meteo 대기질 보조 조회 보류(%s)", type(exc).__name__)

    if used_fb:
        if result["observed_at"] == "미확인":
            result["observed_at"] = now.strftime("%m.%d %H:%M KST")
        result["source"] = "기상청·에어코리아 (일부 Open-Meteo 보완)"

    return result


# ---------------------------------------------------------------------------
# Section 1 & 2: US Market Close + Watchlist (Regular vs Extended-Hours strictly separated)
# ---------------------------------------------------------------------------


def _fetch_yahoo_regular_and_extended(
    symbol: str,
    *,
    session: Any = requests,
    include_extended: bool = False,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch strictly separated regular-session close/daily return and optional extended-hours quote."""
    out: dict[str, Any] = {
        "symbol": symbol,
        "regular_price": None,
        "regular_change": None,
        "regular_change_pct": None,
        "regular_trade_date": "미확인",
        "regular_time_kst": "미확인",
        "extended_session": None,  # "애프터마켓" or "프리마켓"
        "extended_price": None,
        "extended_change_pct": None,  # vs regular close
        "extended_time_kst": "미확인",
        "source": "Yahoo Finance",
    }
    try:
        r_daily = session.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"range": "15d", "interval": "1d"},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        r_daily.raise_for_status()
        res_list = (r_daily.json().get("chart") or {}).get("result") or []
        if not res_list:
            return out
        res = res_list[0]
        meta = res.get("meta") or {}
        ts_list = res.get("timestamp") or []
        closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []

        # Deduplicate by exchange local date, keeping latest valid regular close per date
        by_day: dict[str, tuple[int, float]] = {}
        for ts, px in zip(ts_list, closes):
            val = _finite(px)
            if val is None or val <= 0 or not isinstance(ts, (int, float)):
                continue
            d_ny = datetime.fromtimestamp(float(ts), tz=NY_TZ).strftime("%Y-%m-%d")
            by_day[d_ny] = (int(ts), val)

        ordered_days = sorted(by_day.items())
        if ordered_days:
            last_day, (last_ts, last_px) = ordered_days[-1]
            # Prefer meta.regularMarketPrice if it matches the latest regular session date
            reg_ts = meta.get("regularMarketTime")
            reg_px = _finite(meta.get("regularMarketPrice"))
            if isinstance(reg_ts, (int, float)) and reg_px is not None and reg_px > 0:
                reg_day = datetime.fromtimestamp(float(reg_ts), tz=NY_TZ).strftime("%Y-%m-%d")
                if reg_day >= last_day:
                    by_day[reg_day] = (int(reg_ts), reg_px)
                    ordered_days = sorted(by_day.items())
                    last_day, (last_ts, last_px) = ordered_days[-1]

            out["regular_price"] = round(last_px, 4)
            out["regular_trade_date"] = last_day
            out["regular_time_kst"] = datetime.fromtimestamp(float(last_ts), tz=KST).strftime("%m.%d %H:%M KST")

            if len(ordered_days) >= 2:
                prev_px = ordered_days[-2][1][1]
                if prev_px > 0:
                    chg = last_px - prev_px
                    out["regular_change"] = round(chg, 4)
                    out["regular_change_pct"] = round((chg / prev_px) * 100.0, 2)
    except Exception as exc:
        LOGGER.warning("Yahoo 정규장 시세 조회 보류(%s): %s", symbol, type(exc).__name__)
        return out

    if include_extended and out["regular_price"] is not None:
        try:
            r_ext = session.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                params={"range": "5d", "interval": "5m", "includePrePost": "true"},
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            r_ext.raise_for_status()
            res_list = (r_ext.json().get("chart") or {}).get("result") or []
            if res_list:
                res = res_list[0]
                meta = res.get("meta") or {}
                tp = meta.get("currentTradingPeriod") or {}
                ts_list = res.get("timestamp") or []
                closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
                post_win = tp.get("post") or {}
                pre_win = tp.get("pre") or {}

                post_pts = [
                    (int(t), float(c))
                    for t, c in zip(ts_list, closes)
                    if _finite(c) is not None
                    and float(c) > 0
                    and post_win.get("start") is not None
                    and post_win.get("end") is not None
                    and int(post_win["start"]) <= int(t) <= int(post_win["end"])
                ]
                pre_pts = [
                    (int(t), float(c))
                    for t, c in zip(ts_list, closes)
                    if _finite(c) is not None
                    and float(c) > 0
                    and pre_win.get("start") is not None
                    and pre_win.get("end") is not None
                    and int(pre_win["start"]) <= int(t) <= int(pre_win["end"])
                ]
                chosen: tuple[str, int, float] | None = None
                if post_pts and pre_pts:
                    if post_pts[-1][0] >= pre_pts[-1][0]:
                        chosen = ("애프터마켓", post_pts[-1][0], post_pts[-1][1])
                    else:
                        chosen = ("프리마켓", pre_pts[-1][0], pre_pts[-1][1])
                elif post_pts:
                    chosen = ("애프터마켓", post_pts[-1][0], post_pts[-1][1])
                elif pre_pts:
                    chosen = ("프리마켓", pre_pts[-1][0], pre_pts[-1][1])

                if chosen is not None:
                    sess_label, ext_ts, ext_px = chosen
                    reg_px = float(out["regular_price"])
                    out["extended_session"] = sess_label
                    out["extended_price"] = round(ext_px, 4)
                    out["extended_change_pct"] = round(((ext_px / reg_px) - 1.0) * 100.0, 2) if reg_px > 0 else None
                    out["extended_time_kst"] = datetime.fromtimestamp(float(ext_ts), tz=KST).strftime("%m.%d %H:%M KST")
        except Exception as exc:
            LOGGER.warning("Yahoo 시간외 시세 조회 보류(%s): %s", symbol, type(exc).__name__)

    return out


def _clean_url(url: str) -> str:
    """Strip noisy tracking parameters (utm_*) while preserving exact original article link."""
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if not parsed.query:
            return raw
        kept = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k != ".tsrc"
        ]
        return urlunparse(parsed._replace(query=urlencode(kept)))
    except Exception:
        return raw


def fetch_rss_items(
    url: str,
    *,
    source_name: str,
    limit: int = 8,
    max_age_days: float | None = 14.0,
    session: Any = requests,
    timeout: float = 8.0,
) -> list[dict[str, str]]:
    """Parse standard RSS/Atom XML feed cleanly with original links, freshness filter, and KST timestamps."""
    items: list[dict[str, str]] = []
    now_ts = time.time()
    try:
        resp = session.get(url, headers=HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        nodes = root.findall(".//item")
        for node in nodes[: limit * 3]:
            title = (node.findtext("title") or "").strip()
            link = (node.findtext("link") or "").strip()
            pub_raw = (node.findtext("pubDate") or "").strip()
            desc = (node.findtext("description") or "").strip()
            src_el = node.find("source")
            item_src = (src_el.text.strip() if (src_el is not None and src_el.text) else "") or source_name
            if not title or not link:
                continue
            pub_kst = "미확인"
            pub_ts = 0.0
            if pub_raw:
                try:
                    dt = parsedate_to_datetime(pub_raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    pub_ts = dt.timestamp()
                    if max_age_days is not None and (now_ts - pub_ts) > max_age_days * 86400.0:
                        continue
                    pub_kst = dt.astimezone(KST).strftime("%m.%d %H:%M KST")
                except Exception:
                    pass
            clean_desc = re.sub(r"<[^>]+>", " ", desc)
            clean_desc = " ".join(clean_desc.split())[:220]
            items.append(
                {
                    "title": title,
                    "link": _clean_url(link),
                    "source": item_src,
                    "published_kst": pub_kst,
                    "published_ts": str(pub_ts),
                    "snippet": clean_desc,
                }
            )
            if len(items) >= limit:
                break
    except Exception as exc:
        LOGGER.warning("RSS 조회 보류(%s): %s", source_name, type(exc).__name__)
    return items


def fetch_us_market_and_watchlist(
    watchlist: list[str],
    *,
    session: Any = requests,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch 5 US indices, auxiliary macro quotes, and configured watchlist (regular + extended + news)."""
    indices: list[dict[str, Any]] = []
    macro_aux: list[dict[str, Any]] = []
    watch_rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        idx_futs = [(sym, label, pool.submit(_fetch_yahoo_regular_and_extended, sym, session=session, include_extended=False, timeout=timeout)) for sym, label in US_INDICES]
        aux_futs = [(sym, label, unit, pool.submit(_fetch_yahoo_regular_and_extended, sym, session=session, include_extended=False, timeout=timeout)) for sym, label, unit in MACRO_AUX_TICKERS]
        wl_futs = [(sym, pool.submit(_fetch_yahoo_regular_and_extended, sym, session=session, include_extended=True, timeout=timeout)) for sym in watchlist]
        wl_news_futs = [
            (
                sym,
                pool.submit(
                    fetch_rss_items,
                    f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US",
                    source_name=f"Yahoo Finance({sym})",
                    limit=3,
                    max_age_days=None,
                    session=session,
                    timeout=timeout,
                ),
            )
            for sym in watchlist
        ]

        for sym, label, fut in idx_futs:
            q = fut.result()
            q["label"] = label
            indices.append(q)

        for sym, label, unit, fut in aux_futs:
            q = fut.result()
            q["label"] = label
            q["unit"] = unit
            macro_aux.append(q)

        news_map = {sym: fut.result() for sym, fut in wl_news_futs}
        for sym, fut in wl_futs:
            q = fut.result()
            q["news"] = news_map.get(sym, [])
            watch_rows.append(q)

    trade_dates = [r["regular_trade_date"] for r in indices if r.get("regular_trade_date") not in (None, "미확인")]
    latest_us_day = max(trade_dates) if trade_dates else "미확인"
    return {
        "latest_trade_date": latest_us_day,
        "indices": indices,
        "macro_aux": macro_aux,
        "watchlist": watch_rows,
        "source": "Yahoo Finance",
    }


# ---------------------------------------------------------------------------
# Section 3: Domestic Market (KOSPI / KOSDAQ / KOSPI200 Futures / Session Calendar)
# ---------------------------------------------------------------------------


def fetch_kr_market_and_futures(
    *,
    session: Any = requests,
    now_kst: datetime | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch KOSPI/KOSDAQ previous close, KOSPI200 futures (distinguishing day vs night), and today's KRX schedule."""
    now = (now_kst or datetime.now(KST)).astimezone(KST)
    day_key = now.strftime("%Y%m%d")

    def _get_naver_index(code: str) -> dict[str, Any]:
        info: dict[str, Any] = {
            "code": code,
            "price": None,
            "change": None,
            "change_pct": None,
            "traded_at": "미확인",
            "volume": None,
            "source": "네이버 증권",
        }
        try:
            r = session.get(f"https://m.stock.naver.com/api/index/{code}/basic", headers=HTTP_HEADERS, timeout=timeout)
            r.raise_for_status()
            d = r.json()
            info["price"] = _parse_num_str(d.get("closePrice"))
            info["change"] = _parse_num_str(d.get("compareToPreviousClosePrice"))
            info["change_pct"] = _parse_num_str(d.get("fluctuationsRatio"))
            raw_at = str(d.get("localTradedAt") or "").strip()
            if raw_at:
                try:
                    dt = datetime.fromisoformat(raw_at.replace("Z", "+00:00")).astimezone(KST)
                    info["traded_at"] = dt.strftime("%Y-%m-%d %H:%M KST")
                    info["traded_dt"] = dt
                except ValueError:
                    info["traded_at"] = raw_at
        except Exception as exc:
            LOGGER.warning("네이버 %s 조회 보류(%s)", code, type(exc).__name__)
        return info

    kospi = _get_naver_index("KOSPI")
    kosdaq = _get_naver_index("KOSDAQ")
    fut = _get_naver_index("FUT")

    # Fetch futures volume from Naver integration endpoint
    try:
        r_fi = session.get("https://m.stock.naver.com/api/index/FUT/integration", headers=HTTP_HEADERS, timeout=timeout)
        if r_fi.status_code == 200:
            fi = r_fi.json()
            for item in fi.get("totalInfos") or []:
                if item.get("code") == "accumulatedTradingVolume":
                    fut["volume"] = _parse_num_str(item.get("value"))
                    break
    except Exception:
        pass

    # Strictly distinguish night futures (18:00~06:00 KST print) vs regular daytime futures
    night_fut: dict[str, Any] = {
        "available": False,
        "price": None,
        "change": None,
        "change_pct": None,
        "volume": None,
        "traded_at": "미확인",
        "note": "무료 야간 파생 시세 미제공 (KRX 야간선물 실시간 피드 미확인)",
    }
    fut_dt = fut.get("traded_dt")
    if isinstance(fut_dt, datetime) and (fut_dt.hour >= 18 or fut_dt.hour < 6):
        night_fut.update(
            available=True,
            price=fut["price"],
            change=fut["change"],
            change_pct=fut["change_pct"],
            volume=fut["volume"],
            traded_at=fut["traded_at"],
            note="네이버 증권 FUT 야간 체결 기준",
        )

    # Today's KRX open/holiday/late-open schedule from single source of truth `session_watch`
    kr_midday = now.replace(hour=12, minute=0, second=0, microsecond=0)
    kr_session = sw.market_session_status("KRX", kr_midday)
    if day_key in sw.KRX_LATE_OPEN_DAYS:
        open_hhmm = sw.KRX_LATE_OPEN_DAYS[day_key]
        schedule_note = f"개장일 (연초 특별 개장 {open_hhmm // 100:02d}:{open_hhmm % 100:02d}~15:30 KST)"
    elif kr_session["is_open"]:
        schedule_note = f"정규 개장 ({kr_session['reason']})"
    else:
        schedule_note = f"{kr_session['status_label']} ({kr_session['reason']})"

    # Also compute next trading day if today is closed
    next_open_note = ""
    if not kr_session["is_open"]:
        probe = kr_midday
        for _ in range(10):
            probe += timedelta(days=1)
            st = sw.market_session_status("KRX", probe)
            if st["is_open"]:
                pday = probe.strftime("%Y%m%d")
                extra = " · 10:00 개장" if pday in sw.KRX_LATE_OPEN_DAYS else ""
                next_open_note = f"다음 개장일: {probe.strftime('%Y-%m-%d')}({['월','화','수','목','금','토','일'][probe.weekday()]}){extra}"
                break

    return {
        "kospi": kospi,
        "kosdaq": kosdaq,
        "day_futures": fut,
        "night_futures": night_fut,
        "today_date": now.strftime("%Y-%m-%d"),
        "schedule_note": schedule_note,
        "next_open_note": next_open_note,
    }


# ---------------------------------------------------------------------------
# Section 4: CNN Fear & Greed + CNN Business Headlines
# ---------------------------------------------------------------------------


def fetch_cnn_fear_greed(
    *,
    session: Any = requests,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch official CNN Fear & Greed index JSON + recent CNN Business headlines."""
    out: dict[str, Any] = {
        "score": None,
        "previous_close": None,
        "change": None,
        "rating": "미확인",
        "rating_kr": "미확인",
        "updated_kst": "미확인",
        "source": "CNN Business Fear & Greed",
        "cnn_news": [],
    }
    try:
        r = session.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            headers={**HTTP_HEADERS, "Referer": "https://edition.cnn.com/"},
            timeout=timeout,
        )
        r.raise_for_status()
        fg = (r.json() or {}).get("fear_and_greed") or {}
        score = _finite(fg.get("score"))
        prev = _finite(fg.get("previous_close"))
        if score is not None:
            out["score"] = round(score, 1)
        if prev is not None:
            out["previous_close"] = round(prev, 1)
        if score is not None and prev is not None:
            out["change"] = round(score - prev, 1)
        rating = str(fg.get("rating") or "").strip().lower()
        if rating:
            out["rating"] = rating
            out["rating_kr"] = FEAR_GREED_KR.get(rating, rating)
        raw_ts = str(fg.get("timestamp") or "").strip()
        if raw_ts:
            try:
                dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone(KST)
                out["updated_kst"] = dt.strftime("%Y-%m-%d %H:%M KST")
            except ValueError:
                out["updated_kst"] = raw_ts
    except Exception as exc:
        LOGGER.warning("CNN Fear & Greed 조회 보류(%s)", type(exc).__name__)

    cnn_items = fetch_rss_items(
        "https://news.google.com/rss/search?q=when:48h+site:cnn.com/business&hl=en-US&gl=US&ceid=US:en",
        source_name="CNN Business",
        limit=4,
        max_age_days=7.0,
        session=session,
        timeout=timeout,
    )
    out["cnn_news"] = cnn_items[:4]
    return out


# ---------------------------------------------------------------------------
# Section 5: US / Global Key News (CNN Business, Reuters, CNBC prioritized)
# ---------------------------------------------------------------------------


def fetch_global_news(
    *,
    cnn_news: list[dict[str, str]] | None = None,
    session: Any = requests,
    timeout: float = 8.0,
) -> list[dict[str, str]]:
    """Collect deduplicated US/global market news prioritizing CNN Business, Reuters, and CNBC."""
    feeds = [
        ("CNBC Top", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
        ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069"),
        ("Reuters", "https://news.google.com/rss/search?q=when:24h+source:Reuters+(Fed+OR+inflation+OR+semiconductor+OR+Treasury+OR+oil+OR+stocks)&hl=en-US&gl=US&ceid=US:en"),
        ("KR Markets", "https://news.google.com/rss/search?q=when:24h+(%EB%AF%B8%EA%B5%AD%EC%A6%9D%EC%8B%9C+OR+%EB%B0%98%EB%8F%84%EC%B2%B4+OR+%EC%97%B0%EC%A4%80+OR+%EC%BD%94%EC%8A%A4%ED%94%BC)&hl=ko&gl=KR&ceid=KR:ko"),
    ]
    collected: list[dict[str, str]] = list(cnn_news or [])
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(fetch_rss_items, url, source_name=name, limit=5, session=session, timeout=timeout) for name, url in feeds]
        for fut in futs:
            try:
                collected.extend(fut.result())
            except Exception:
                continue

    # Deduplicate by normalized title prefix and prioritize macro/AI/semi/earnings keywords
    keywords = (
        "fed", "rate", "treasury", "yield", "inflation", "cpi", "payroll", "jobs", "oil", "dollar",
        "ai", "chip", "semiconductor", "nvidia", "tesla", "earnings", "nasdaq", "s&p", "tariff",
        "연준", "금리", "국채", "환율", "유가", "반도체", "실적", "코스피", "미국증시",
    )
    seen_keys: set[str] = set()
    scored: list[tuple[int, float, dict[str, str]]] = []
    for item in collected:
        title = item.get("title", "").strip()
        key = re.sub(r"[^a-z0-9가-힣]", "", title.lower())[:36]
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        low = title.lower()
        kw_hits = sum(1 for kw in keywords if kw in low)
        src_bonus = 2 if any(s in item.get("source", "") for s in ("Reuters", "CNBC", "CNN")) else 0
        ts = _finite(item.get("published_ts")) or 0.0
        scored.append((kw_hits + src_bonus, ts, item))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [row[2] for row in scored[:12]]


# ---------------------------------------------------------------------------
# Section 6: Major Economic Calendar (High Impact ★★★)
# ---------------------------------------------------------------------------


def _fmt_econ_val(val: Any, unit: str | None = None, scale: str | None = None) -> str:
    num = _finite(val)
    if num is None:
        raw = str(val or "").strip()
        return raw if raw else "미확인"
    txt = f"{num:g}"
    if scale:
        txt += str(scale)
    if unit:
        txt += str(unit)
    return txt


def fetch_economic_calendar(
    *,
    session: Any = requests,
    now_kst: datetime | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch ★★★ high-impact macro calendar (overnight releases + today KST + upcoming 48h).

    Uses TradingView Economic Calendar API (importance=1 -> ★★★) with ForexFactory weekly JSON fallback.
    """
    now = (now_kst or datetime.now(KST)).astimezone(KST)
    start_kst = (now - timedelta(hours=30)).astimezone(timezone.utc)
    end_kst = (now + timedelta(days=4)).astimezone(timezone.utc)

    overnight: list[dict[str, Any]] = []
    today_events: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []
    source = "TradingView Economic Calendar (★★★ 고중요도)"

    raw_events: list[dict[str, Any]] = []
    try:
        r = session.get(
            "https://economic-calendar.tradingview.com/events",
            params={
                "from": start_kst.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "to": end_kst.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "countries": "US,KR,EU,JP,CN",
            },
            headers={**HTTP_HEADERS, "Origin": "https://www.tradingview.com", "Referer": "https://www.tradingview.com/"},
            timeout=timeout,
        )
        if r.status_code == 200:
            payload = r.json()
            for ev in payload.get("result") or []:
                if ev.get("importance") != 1:  # importance 1 = ★★★ High
                    continue
                dt_raw = str(ev.get("date") or "").strip()
                if not dt_raw:
                    continue
                try:
                    dt_kst = datetime.fromisoformat(dt_raw.replace("Z", "+00:00")).astimezone(KST)
                except ValueError:
                    continue
                unit = ev.get("unit")
                scale = ev.get("scale")
                raw_events.append(
                    {
                        "dt_kst": dt_kst,
                        "time_kst": dt_kst.strftime("%m.%d %H:%M KST"),
                        "country": str(ev.get("country") or "").upper(),
                        "title": str(ev.get("title") or "").strip(),
                        "actual": _fmt_econ_val(ev.get("actual"), unit, scale) if ev.get("actual") is not None else None,
                        "forecast": _fmt_econ_val(ev.get("forecast"), unit, scale) if ev.get("forecast") is not None else "미확인",
                        "previous": _fmt_econ_val(ev.get("previous"), unit, scale) if ev.get("previous") is not None else "미확인",
                        "agency": str(ev.get("source") or "").strip(),
                    }
                )
    except Exception as exc:
        LOGGER.warning("TradingView 경제 일정 조회 보류(%s)", type(exc).__name__)

    # Fallback: ForexFactory weekly High-impact JSON
    if not raw_events:
        try:
            r_ff = session.get(
                "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if r_ff.status_code == 200:
                source = "ForexFactory Weekly Calendar (High ★★★)"
                for ev in r_ff.json() or []:
                    if str(ev.get("impact") or "").strip().lower() != "high":
                        continue
                    dt_raw = str(ev.get("date") or "").strip()
                    try:
                        dt_kst = datetime.fromisoformat(dt_raw).astimezone(KST)
                    except ValueError:
                        continue
                    if not (start_kst <= dt_kst.astimezone(timezone.utc) <= end_kst):
                        continue
                    raw_events.append(
                        {
                            "dt_kst": dt_kst,
                            "time_kst": dt_kst.strftime("%m.%d %H:%M KST"),
                            "country": str(ev.get("country") or "").upper(),
                            "title": str(ev.get("title") or "").strip(),
                            "actual": None,
                            "forecast": str(ev.get("forecast") or "").strip() or "미확인",
                            "previous": str(ev.get("previous") or "").strip() or "미확인",
                            "agency": "",
                        }
                    )
        except Exception as exc:
            LOGGER.warning("ForexFactory 경제 일정 보조 조회 보류(%s)", type(exc).__name__)

    raw_events.sort(key=lambda x: x["dt_kst"])
    today_date = now.date()
    for ev in raw_events:
        dt_k: datetime = ev["dt_kst"]
        item = {k: v for k, v in ev.items() if k != "dt_kst"}
        if dt_k <= now:
            if (now - dt_k) <= timedelta(hours=30):
                overnight.append(item)
        elif dt_k.date() == today_date:
            today_events.append(item)
        else:
            upcoming.append(item)

    return {
        "source": source,
        "checked_kst": now.strftime("%Y-%m-%d %H:%M KST"),
        "overnight": overnight[-5:],
        "today": today_events[:6],
        "upcoming": upcoming[:5],
    }


# ---------------------------------------------------------------------------
# Section 8: Nasdaq-100 Wilder RSI(14) & Crypto (BTC/ETH 24h + Upbit)
# ---------------------------------------------------------------------------


def fetch_nasdaq100_tickers(*, session: Any = requests, timeout: float = 8.0) -> tuple[list[str], str]:
    """Fetch live Nasdaq-100 constituent tickers from Wikipedia with verified static fallback."""
    try:
        r = session.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code == 200 and r.text:
            soup = BeautifulSoup(r.text, "html.parser")
            for tbl in soup.find_all("table"):
                rows = tbl.find_all("tr")
                if len(rows) < 90 or len(rows) > 120:
                    continue
                header_cells = [c.get_text(" ", strip=True) for c in rows[0].find_all(["th", "td"])]
                ticker_col = None
                for idx, h in enumerate(header_cells):
                    if h.lower() in {"ticker", "symbol"}:
                        ticker_col = idx
                        break
                if ticker_col is None:
                    continue
                syms: list[str] = []
                for tr in rows[1:]:
                    cells = tr.find_all(["td", "th"])
                    if len(cells) > ticker_col:
                        tk = cells[ticker_col].get_text(strip=True).upper().replace(".", "-")
                        if re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", tk):
                            syms.append(tk)
                dedup = list(dict.fromkeys(syms))
                if len(dedup) >= 95:
                    return dedup, "Wikipedia Nasdaq-100"
    except Exception as exc:
        LOGGER.warning("나스닥100 구성종목 실시간 조회 보류(%s)", type(exc).__name__)
    return list(NASDAQ100_FALLBACK), "내장 Nasdaq-100 기준 목록(폴백)"


def _fetch_daily_closes_yahoo_v8(
    ticker: str,
    *,
    session: Any,
    timeout: float = 8.0,
) -> pd.Series:
    """Fetch 3-month regular daily closing prices via direct Yahoo v8 chart API (no curl_cffi/crumb)."""
    try:
        r = session.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
            params={"range": "3mo", "interval": "1d"},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return pd.Series(dtype=float)
        res_list = (r.json().get("chart") or {}).get("result") or []
        if not res_list:
            return pd.Series(dtype=float)
        res = res_list[0]
        ts_list = res.get("timestamp") or []
        closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        by_day: dict[pd.Timestamp, float] = {}
        for ts, px in zip(ts_list, closes):
            val = _finite(px)
            if val is None or val <= 0 or not isinstance(ts, (int, float)):
                continue
            d = pd.Timestamp(datetime.fromtimestamp(float(ts), tz=NY_TZ).date())
            by_day[d] = val
        if not by_day:
            return pd.Series(dtype=float)
        return pd.Series(by_day).sort_index()
    except Exception:
        return pd.Series(dtype=float)


def compute_nasdaq100_rsi_scan(
    tickers: list[str] | None = None,
    *,
    close_frame: pd.DataFrame | None = None,
    session: Any = requests,
) -> dict[str, Any]:
    """Compute daily-close Wilder RSI(14) across Nasdaq-100, classifying <=30, 30~33, or bottom 5."""
    if tickers is None:
        tickers, list_source = fetch_nasdaq100_tickers(session=session)
    else:
        list_source = "지정 목록"

    total = len(tickers)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    latest_dates: list[str] = []

    series_map: dict[str, pd.Series] = {}
    if close_frame is not None:
        for tk in tickers:
            if tk in close_frame.columns:
                series_map[tk] = pd.to_numeric(close_frame[tk], errors="coerce").dropna()
            else:
                series_map[tk] = pd.Series(dtype=float)
    else:
        http_sess = requests.Session() if session is requests else session
        if isinstance(http_sess, requests.Session):
            from requests.adapters import HTTPAdapter
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            http_sess.mount("https://", adapter)
            http_sess.mount("http://", adapter)
        try:
            with ThreadPoolExecutor(max_workers=10) as pool:
                futs = {tk: pool.submit(_fetch_daily_closes_yahoo_v8, tk, session=http_sess) for tk in tickers}
                for tk, fut in futs.items():
                    try:
                        series_map[tk] = fut.result()
                    except Exception:
                        series_map[tk] = pd.Series(dtype=float)
        finally:
            if http_sess is not session and hasattr(http_sess, "close"):
                http_sess.close()

    for tk in tickers:
        series = series_map.get(tk, pd.Series(dtype=float))
        if len(series) < 15:
            missing.append(tk)
            continue

        rsi = compute_wilder_rsi(series.to_numpy(dtype=float), period=14)
        if rsi is None:
            missing.append(tk)
            continue
        last_px = float(series.iloc[-1])
        prev_px = float(series.iloc[-2]) if len(series) >= 2 else None
        day_chg = round(((last_px / prev_px) - 1.0) * 100.0, 2) if (prev_px and prev_px > 0) else None
        try:
            dt_str = pd.Timestamp(series.index[-1]).strftime("%Y-%m-%d")
            latest_dates.append(dt_str)
        except Exception:
            dt_str = "미확인"
        rows.append(
            {
                "ticker": tk,
                "rsi14": rsi,
                "close": round(last_px, 2),
                "change_pct": day_chg,
                "trade_date": dt_str,
            }
        )

    rows.sort(key=lambda r: (r["rsi14"], r["ticker"]))
    le_30 = [r for r in rows if r["rsi14"] <= 30.0]
    between_30_33 = [r for r in rows if 30.0 < r["rsi14"] <= 33.0]
    bottom5 = rows[:5] if (not le_30 and not between_30_33) else []
    as_of_date = max(latest_dates) if latest_dates else "미확인"

    return {
        "source": f"Yahoo Finance 일봉 종가 ({list_source})",
        "method": "일봉 종가 기준 Wilder RSI(14)",
        "as_of_date": as_of_date,
        "total_constituents": total,
        "collected": len(rows),
        "missing_count": len(missing),
        "missing_tickers": missing,
        "rsi_le_30": le_30,
        "rsi_30_33": between_30_33,
        "bottom5_fallback": bottom5,
    }


def fetch_crypto_and_upbit_overview(
    *,
    session: Any = requests,
    now_kst: datetime | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch BTC/ETH 24h prices & Upbit KRW market leaders + crypto news (strictly 24h change, never mixed with stock daily)."""
    now = (now_kst or datetime.now(KST)).astimezone(KST)
    out: dict[str, Any] = {
        "source": "Upbit 공개 API · Yahoo Finance(USD)",
        "observed_kst": now.strftime("%Y-%m-%d %H:%M KST"),
        "btc": {"krw": None, "usd": None, "change_24h_pct": None, "high_24h_krw": None, "low_24h_krw": None},
        "eth": {"krw": None, "usd": None, "change_24h_pct": None, "high_24h_krw": None, "low_24h_krw": None},
        "upbit_top_volume": [],
        "upbit_breadth": {"advancers": 0, "decliners": 0, "unchanged": 0, "total": 0},
        "news": [],
    }

    # 1) Upbit KRW markets + 24h stats
    try:
        r_all = session.get("https://api.upbit.com/v1/market/all", params={"isDetails": "false"}, headers=HTTP_HEADERS, timeout=timeout)
        r_all.raise_for_status()
        krw_markets = [m for m in r_all.json() if isinstance(m, dict) and str(m.get("market", "")).startswith("KRW-")]
        name_map = {m["market"]: str(m.get("korean_name") or m["market"]) for m in krw_markets}
        codes = [m["market"] for m in krw_markets]
        # Fetch tickers in batches of 90
        tickers_data: list[dict[str, Any]] = []
        for i in range(0, len(codes), 90):
            batch = codes[i : i + 90]
            r_t = session.get(
                "https://api.upbit.com/v1/ticker",
                params={"markets": ",".join(batch)},
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            r_t.raise_for_status()
            tickers_data.extend(r_t.json())

        adv = dec = unch = 0
        ranked: list[dict[str, Any]] = []
        latest_ts_ms = 0
        for row in tickers_data:
            mk = str(row.get("market") or "")
            px = _finite(row.get("trade_price"))
            chg_rate = _finite(row.get("signed_change_rate"))
            vol_24h = _finite(row.get("acc_trade_price_24h")) or 0.0
            ts_ms = int(row.get("trade_timestamp") or 0)
            if ts_ms > latest_ts_ms:
                latest_ts_ms = ts_ms
            chg_pct = round(chg_rate * 100.0, 2) if chg_rate is not None else None
            if chg_pct is not None:
                if chg_pct > 0:
                    adv += 1
                elif chg_pct < 0:
                    dec += 1
                else:
                    unch += 1
            if mk == "KRW-BTC":
                out["btc"].update(
                    krw=px,
                    change_24h_pct=chg_pct,
                    high_24h_krw=_finite(row.get("high_price")),
                    low_24h_krw=_finite(row.get("low_price")),
                )
            elif mk == "KRW-ETH":
                out["eth"].update(
                    krw=px,
                    change_24h_pct=chg_pct,
                    high_24h_krw=_finite(row.get("high_price")),
                    low_24h_krw=_finite(row.get("low_price")),
                )
            ranked.append(
                {
                    "market": mk,
                    "name": name_map.get(mk, mk),
                    "price_krw": px,
                    "change_24h_pct": chg_pct,
                    "turnover_24h_krw": vol_24h,
                }
            )
        ranked.sort(key=lambda x: x["turnover_24h_krw"], reverse=True)
        out["upbit_top_volume"] = ranked[:5]
        out["upbit_breadth"] = {"advancers": adv, "decliners": dec, "unchanged": unch, "total": len(tickers_data)}
        if latest_ts_ms > 0:
            out["observed_kst"] = datetime.fromtimestamp(latest_ts_ms / 1000.0, tz=KST).strftime("%Y-%m-%d %H:%M KST")
    except Exception as exc:
        LOGGER.warning("업비트 시장 현황 조회 보류(%s)", type(exc).__name__)

    # 2) BTC-USD / ETH-USD reference via Yahoo Finance
    for key, sym in (("btc", "BTC-USD"), ("eth", "ETH-USD")):
        try:
            r_u = session.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                params={"range": "2d", "interval": "1h"},
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if r_u.status_code == 200:
                meta = ((r_u.json().get("chart") or {}).get("result") or [{}])[0].get("meta") or {}
                out[key]["usd"] = _finite(meta.get("regularMarketPrice"))
        except Exception:
            pass

    # 3) Crypto news RSS (Cointelegraph + Decrypt)
    c_news = fetch_rss_items("https://cointelegraph.com/rss", source_name="Cointelegraph", limit=3, session=session, timeout=timeout)
    if len(c_news) < 3:
        c_news.extend(fetch_rss_items("https://decrypt.co/feed", source_name="Decrypt", limit=3, session=session, timeout=timeout))
    out["news"] = c_news[:4]
    return out


# ---------------------------------------------------------------------------
# Optional Isolated AI Korean Summarizer (Zero impact on trading quota/state)
# ---------------------------------------------------------------------------


def _build_deterministic_narratives(data: dict[str, Any]) -> dict[str, Any]:
    """100% deterministic zero-API fallback for market backdrop, news summaries, and KR themes."""
    us = data["us"]
    idx_map = {r["symbol"]: r for r in us.get("indices") or []}
    nas = idx_map.get("^IXIC", {})
    spx = idx_map.get("^GSPC", {})
    sox = idx_map.get("^SOX", {})
    vix = idx_map.get("^VIX", {})

    bg_parts: list[str] = []
    if spx.get("regular_change_pct") is not None and nas.get("regular_change_pct") is not None:
        tone = "강세" if spx["regular_change_pct"] > 0 and nas["regular_change_pct"] > 0 else ("약세" if spx["regular_change_pct"] < 0 and nas["regular_change_pct"] < 0 else "혼조")
        bg_parts.append(f"미국 증시 최신 정규장({us.get('latest_trade_date', '미확인')})은 {tone} 마감했습니다.")
    if sox.get("regular_change_pct") is not None:
        bg_parts.append(f"필라델피아 반도체지수(SOX)는 {_fmt_pct(sox['regular_change_pct'])} 변동했습니다.")
    if vix.get("regular_price") is not None:
        bg_parts.append(f"VIX는 {_fmt_price(vix['regular_price'])}({_fmt_pct(vix.get('regular_change_pct'))})로 마감했습니다.")
    us_backdrop = " ".join(bg_parts) if bg_parts else "미확인 (최신 정규장 데이터 부족)"

    # News items (preserve verified titles + links without fabricating Korean)
    global_items = []
    for art in (data.get("global_news") or [])[:5]:
        global_items.append(
            {
                "summary_ko": f"[{art['source']}] {art['title']}",
                "source": art["source"],
                "published_kst": art.get("published_kst", "미확인"),
                "link": art["link"],
            }
        )

    watch_news_ko: dict[str, list[dict[str, str]]] = {}
    for w in us.get("watchlist") or []:
        w_list = []
        for art in (w.get("news") or [])[:2]:
            w_list.append(
                {
                    "summary_ko": art["title"],
                    "source": art["source"],
                    "published_kst": art.get("published_kst", "미확인"),
                    "link": art["link"],
                }
            )
        watch_news_ko[w["symbol"]] = w_list

    # Rule-based US -> KR theme linkage (strictly observational, never buy recommendation)
    themes: list[dict[str, str]] = []
    sox_chg = sox.get("regular_change_pct")
    if sox_chg is not None:
        dir_txt = "상승 우호" if sox_chg > 0 else ("하락 압력" if sox_chg < 0 else "보합")
        nvda_row = next((w for w in us.get("watchlist") or [] if w["symbol"] == "NVDA"), {})
        nvda_txt = f", NVDA {_fmt_pct(nvda_row.get('regular_change_pct'))}" if nvda_row.get("regular_change_pct") is not None else ""
        themes.append(
            {
                "sector": "반도체 · AI 인프라",
                "leaders": "삼성전자, SK하이닉스, 한미반도체",
                "driver": f"SOX {_fmt_pct(sox_chg)}{nvda_txt} 변동에 따른 국내 반도체 업종 {dir_txt} 요인 점검",
            }
        )

    tsla_row = next((w for w in us.get("watchlist") or [] if w["symbol"] == "TSLA"), {})
    if tsla_row.get("regular_change_pct") is not None:
        dir_txt = "긍정적 모멘텀" if tsla_row["regular_change_pct"] > 0 else "단기 경계 요인"
        themes.append(
            {
                "sector": "2차전지 · 전기차 밸류체인",
                "leaders": "LG에너지솔루션, POSCO홀딩스, 에코프로비엠",
                "driver": f"TSLA 정규장 {_fmt_pct(tsla_row['regular_change_pct'])} 마감에 따른 전기차·배터리 투자심리 {dir_txt}",
            }
        )

    aux_map = {a["symbol"]: a for a in us.get("macro_aux") or []}
    tnx = aux_map.get("^TNX", {})
    fx = aux_map.get("KRW=X", {})
    if tnx.get("regular_price") is not None or fx.get("regular_price") is not None:
        themes.append(
            {
                "sector": "자동차 · 조선 · 수출 대형주 / 금융",
                "leaders": "현대차, 기아, KB금융, HD한국조선해양",
                "driver": (
                    f"원/달러 {_fmt_price(fx.get('regular_price'), suffix='원', decimals=1)}({_fmt_pct(fx.get('regular_change_pct'))}), "
                    f"미 10년물 {_fmt_price(tnx.get('regular_price'), suffix='%', decimals=2)} 흐름이 수출주 환차익 및 금융주 금리 민감도에 영향"
                ),
            }
        )

    cl = aux_map.get("CL=F", {})
    if cl.get("regular_price") is not None:
        themes.append(
            {
                "sector": "에너지 · 정유 · 방산",
                "leaders": "S-Oil, SK이노베이션, 한화에어로스페이스",
                "driver": f"WTI 유가 {_fmt_price(cl.get('regular_price'), prefix='$', decimals=2)}({_fmt_pct(cl.get('regular_change_pct'))}) 변화 및 글로벌 지정학·원자재 이슈 연동",
            }
        )

    crypto_news_ko = [
        {
            "summary_ko": f"[{n['source']}] {n['title']}",
            "published_kst": n.get("published_kst", "미확인"),
            "link": n["link"],
        }
        for n in (data.get("crypto", {}).get("news") or [])[:3]
    ]

    return {
        "us_backdrop": us_backdrop,
        "global_news_ko": global_items,
        "watchlist_news_ko": watch_news_ko,
        "kr_themes": themes[:5],
        "crypto_news_ko": crypto_news_ko,
        "summarizer": "deterministic",
    }


def summarize_briefing_korean(
    data: dict[str, Any],
    *,
    ai_enabled: bool = True,
    session: Any = requests,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Translate & synthesize ONLY verified collected headlines/metrics into concise Korean.

    Uses already-approved OpenAI/Gemini key in `.env` completely isolated from trading
    quota ledgers, with automatic deterministic fallback on any error.
    """
    fallback = _build_deterministic_narratives(data)
    if not ai_enabled:
        return fallback

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not openai_key and not gemini_key:
        return fallback

    compact_payload = {
        "us_trade_date": data["us"].get("latest_trade_date"),
        "us_indices": [
            {"label": r["label"], "price": r["regular_price"], "chg_pct": r["regular_change_pct"]}
            for r in data["us"].get("indices") or []
        ],
        "macro_aux": [
            {"label": r["label"], "price": r["regular_price"], "chg_pct": r["regular_change_pct"]}
            for r in data["us"].get("macro_aux") or []
        ],
        "fear_greed": {
            "score": data["fear_greed"].get("score"),
            "prev": data["fear_greed"].get("previous_close"),
            "rating": data["fear_greed"].get("rating_kr"),
        },
        "watchlist": [
            {
                "symbol": w["symbol"],
                "regular_price": w["regular_price"],
                "regular_chg_pct": w["regular_change_pct"],
                "extended_session": w["extended_session"],
                "extended_price": w["extended_price"],
                "news": [{"title": n["title"], "source": n["source"], "link": n["link"], "published_kst": n["published_kst"]} for n in (w.get("news") or [])[:2]],
            }
            for w in data["us"].get("watchlist") or []
        ],
        "global_news": [
            {"idx": i, "source": n["source"], "title": n["title"], "snippet": n.get("snippet", "")[:140], "link": n["link"], "published_kst": n["published_kst"]}
            for i, n in enumerate((data.get("global_news") or [])[:10])
        ],
        "crypto_news": [
            {"idx": i, "source": n["source"], "title": n["title"], "link": n["link"], "published_kst": n["published_kst"]}
            for i, n in enumerate((data.get("crypto", {}).get("news") or [])[:4])
        ],
    }

    system_prompt = (
        "당신은 사실 기반 금융 모닝 브리핑 편집자입니다. 반드시 제공된 JSON 데이터와 기사 제목/요약만 근거로 작성하세요.\n"
        "엄격한 규칙:\n"
        "1. 제공되지 않은 수치·기사·사실을 절대 창작하거나 추정하지 마세요.\n"
        "2. 확정적인 매수/매도 추천 표현('매수 추천', '지금 사라' 등)을 절대 쓰지 마세요.\n"
        "3. 모든 출력은 아래 JSON 스키마만 반환하세요(마크다운 코드블록 없이 순수 JSON).\n"
        "스키마:\n"
        "{\n"
        '  "us_backdrop": "미국 증시 최신 정규장 상승/하락 핵심 배경 한국어 1~2문장",\n'
        '  "global_news_ko": [{"idx": 0, "summary_ko": "핵심 이슈 한국어 1문장 요약"}], // 최대 5개, 반드시 입력 global_news의 idx 사용\n'
        '  "watchlist_news_ko": {"TSLA": [{"idx": 0, "summary_ko": "종목 뉴스 한국어 1문장 요약"}]}, // 각 종목 입력 news의 idx(0~1) 사용\n'
        '  "kr_themes": [{"sector": "업종명", "leaders": "대표 종목 2~3개", "driver": "상승·하락 연결 요인 1문장(매수 추천 금지)"}], // 3~5개\n'
        '  "crypto_news_ko": [{"idx": 0, "summary_ko": "코인 주요 이슈 한국어 1문장 요약"}] // 최대 3개, 입력 crypto_news의 idx 사용\n'
        "}"
    )
    user_prompt = json.dumps(compact_payload, ensure_ascii=False)

    parsed_json: dict[str, Any] | None = None
    used_engine = "deterministic"

    # Prefer OpenAI (already paid/approved in AWS .env, 1 tiny call/day, isolated from trading quota ledger)
    if openai_key:
        try:
            model = os.getenv("BRIEFING_OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
            resp = session.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                parsed_json = json.loads(content)
                used_engine = f"openai:{model}"
        except Exception as exc:
            LOGGER.warning("브리핑 OpenAI 요약 보류(%s)", type(exc).__name__)

    # Secondary fallback: Gemini API (already approved in AWS .env)
    if parsed_json is None and gemini_key:
        try:
            g_model = os.getenv("BRIEFING_GEMINI_MODEL", "gemini-2.5-flash-lite").strip() or "gemini-2.5-flash-lite"
            resp = session.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent",
                params={"key": gemini_key},
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": system_prompt + "\n\n데이터:\n" + user_prompt}]}],
                    "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed_json = json.loads(txt)
                used_engine = f"gemini:{g_model}"
        except Exception as exc:
            LOGGER.warning("브리핑 Gemini 요약 보류(%s)", type(exc).__name__)

    if not isinstance(parsed_json, dict):
        return fallback

    # Merge validated AI summaries strictly bound to real fetched URLs (prevents hallucinated links!)
    out = dict(fallback)
    out["summarizer"] = used_engine

    if isinstance(parsed_json.get("us_backdrop"), str) and parsed_json["us_backdrop"].strip():
        out["us_backdrop"] = parsed_json["us_backdrop"].strip()[:260]

    raw_g = data.get("global_news") or []
    ai_g = parsed_json.get("global_news_ko")
    if isinstance(ai_g, list) and raw_g:
        mapped_g: list[dict[str, str]] = []
        used_idx: set[int] = set()
        for entry in ai_g:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("idx")
            summ = str(entry.get("summary_ko") or "").strip()
            if isinstance(idx, int) and 0 <= idx < len(raw_g) and idx not in used_idx and summ:
                used_idx.add(idx)
                orig = raw_g[idx]
                mapped_g.append(
                    {
                        "summary_ko": summ[:200],
                        "source": orig["source"],
                        "published_kst": orig.get("published_kst", "미확인"),
                        "link": orig["link"],
                    }
                )
            if len(mapped_g) >= 5:
                break
        if mapped_g:
            out["global_news_ko"] = mapped_g

    ai_wl = parsed_json.get("watchlist_news_ko")
    if isinstance(ai_wl, dict):
        wl_map: dict[str, list[dict[str, str]]] = dict(fallback["watchlist_news_ko"])
        for w in data["us"].get("watchlist") or []:
            sym = w["symbol"]
            orig_news = w.get("news") or []
            cand_list = ai_wl.get(sym)
            if isinstance(cand_list, list) and orig_news:
                mapped_w: list[dict[str, str]] = []
                for entry in cand_list:
                    if not isinstance(entry, dict):
                        continue
                    idx = entry.get("idx")
                    summ = str(entry.get("summary_ko") or "").strip()
                    if isinstance(idx, int) and 0 <= idx < len(orig_news) and summ:
                        orig = orig_news[idx]
                        mapped_w.append(
                            {
                                "summary_ko": summ[:160],
                                "source": orig["source"],
                                "published_kst": orig.get("published_kst", "미확인"),
                                "link": orig["link"],
                            }
                        )
                    if len(mapped_w) >= 2:
                        break
                if mapped_w:
                    wl_map[sym] = mapped_w
        out["watchlist_news_ko"] = wl_map

    ai_themes = parsed_json.get("kr_themes")
    if isinstance(ai_themes, list):
        clean_themes: list[dict[str, str]] = []
        banned = ("매수 추천", "적극 매수", "강력 매수", "지금 사라", "무조건 매수")
        for t in ai_themes[:5]:
            if not isinstance(t, dict):
                continue
            sec = str(t.get("sector") or "").strip()
            ldr = str(t.get("leaders") or "").strip()
            drv = str(t.get("driver") or "").strip()
            if sec and ldr and drv and not any(b in drv for b in banned):
                clean_themes.append({"sector": sec[:60], "leaders": ldr[:90], "driver": drv[:180]})
        if len(clean_themes) >= 3:
            out["kr_themes"] = clean_themes

    raw_c = data.get("crypto", {}).get("news") or []
    ai_c = parsed_json.get("crypto_news_ko")
    if isinstance(ai_c, list) and raw_c:
        mapped_c: list[dict[str, str]] = []
        for entry in ai_c:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("idx")
            summ = str(entry.get("summary_ko") or "").strip()
            if isinstance(idx, int) and 0 <= idx < len(raw_c) and summ:
                orig = raw_c[idx]
                mapped_c.append(
                    {
                        "summary_ko": summ[:180],
                        "published_kst": orig.get("published_kst", "미확인"),
                        "link": orig["link"],
                    }
                )
            if len(mapped_c) >= 3:
                break
        if mapped_c:
            out["crypto_news_ko"] = mapped_c

    return out


# ---------------------------------------------------------------------------
# Full Collection & 3-Part Clean Telegram Formatter
# ---------------------------------------------------------------------------


def collect_briefing_data(
    *,
    config: dict[str, Any] | None = None,
    now_kst: datetime | None = None,
    session: Any = requests,
) -> dict[str, Any]:
    """Collect all 9 sections (0~8) in parallel with per-section fault isolation."""
    now = (now_kst or datetime.now(KST)).astimezone(KST)
    cfg = config or load_briefing_config()
    watchlist = list(cfg.get("watchlist") or DEFAULT_WATCHLIST)

    with ThreadPoolExecutor(max_workers=6) as pool:
        f_weather = pool.submit(fetch_gwacheon_weather, session=session, now_kst=now)
        f_us = pool.submit(fetch_us_market_and_watchlist, watchlist, session=session)
        f_kr = pool.submit(fetch_kr_market_and_futures, session=session, now_kst=now)
        f_fg = pool.submit(fetch_cnn_fear_greed, session=session)
        f_cal = pool.submit(fetch_economic_calendar, session=session, now_kst=now)
        f_crypto = pool.submit(fetch_crypto_and_upbit_overview, session=session, now_kst=now)
        f_rsi = pool.submit(compute_nasdaq100_rsi_scan, session=session)

        weather = f_weather.result()
        us = f_us.result()
        kr = f_kr.result()
        fg = f_fg.result()
        cal = f_cal.result()
        crypto = f_crypto.result()
        rsi_scan = f_rsi.result()

    global_news = fetch_global_news(cnn_news=fg.get("cnn_news"), session=session)

    data = {
        "generated_at_kst": now.strftime("%Y.%m.%d %H:%M KST"),
        "run_date": now.strftime("%Y-%m-%d"),
        "weekday_kr": ["월", "화", "수", "목", "금", "토", "일"][now.weekday()],
        "config": cfg,
        "weather": weather,
        "us": us,
        "kr": kr,
        "fear_greed": fg,
        "global_news": global_news,
        "calendar": cal,
        "nasdaq100_rsi": rsi_scan,
        "crypto": crypto,
    }
    data["narratives"] = summarize_briefing_korean(data, ai_enabled=bool(cfg.get("ai_enabled", True)), session=session)
    return data


def format_briefing_messages(
    data: dict[str, Any],
    *,
    max_chars: int = 3700,
) -> list[str]:
    """Format all 9 sections (0~8) into 3 crisp, mobile-readable Telegram messages."""
    gen_at = data.get("generated_at_kst", "미확인")
    wk = data.get("weekday_kr", "")
    div = "━━━━━━━━━━━━━━━━━━"
    nar = data.get("narratives") or _build_deterministic_narratives(data)

    # ---------------- PART 1: Header + 0. Weather + 1. US Close + 2. Watchlist ----------------
    w = data["weather"]
    cur_t = f"{w['current_temp_c']:.1f}℃" if w.get("current_temp_c") is not None else "미확인"
    feel_t = f" (체감 {w['feels_like_c']:.1f}℃)" if w.get("feels_like_c") is not None else ""
    min_t = f"{w['today_min_c']:.0f}℃" if w.get("today_min_c") is not None else "미확인"
    max_t = f"{w['today_max_c']:.0f}℃" if w.get("today_max_c") is not None else "미확인"
    rain_p = f"{w['today_rain_prob_pct']:.0f}%" if w.get("today_rain_prob_pct") is not None else "미확인"
    pm10_txt = f"{w['pm10']:.0f}㎍/m³({w['pm10_grade']})" if w.get("pm10") is not None else "미확인"
    pm25_txt = f"{w['pm25']:.0f}㎍/m³({w['pm25_grade']})" if w.get("pm25") is not None else "미확인"
    warn_txt = ", ".join(w["warnings"]) if w.get("warnings") else "특보 없음"

    p1: list[str] = [
        f"🌅 민호뷰 모닝 브리핑 (1/3)",
        f"🕒 {gen_at} ({wk})",
        div,
        "",
        "0️⃣ 과천시 오늘의 날씨",
        f"• 위치/출처: {w['location']} · {w['source']} ({w['observed_at']})",
        f"• 현재 기온: {cur_t}{feel_t} · 하늘 {w.get('today_sky', '미확인')}",
        f"• 최저/최고: {min_t} / {max_t} · 강수확률 {rain_p}",
        f"• 미세먼지: PM10 {pm10_txt} · PM2.5 {pm25_txt}",
        f"• 기상특보: {warn_txt}",
        f"• 내일 변화: {w.get('tomorrow_summary', '미확인')}",
        "",
        "1️⃣ 미국 증시 마감 (정규장 기준)",
        f"• 출처/확정 거래일: {data['us']['source']} · {data['us'].get('latest_trade_date', '미확인')}",
    ]
    for idx in data["us"].get("indices") or []:
        arrow = _trend_arrow(idx.get("regular_change_pct"))
        px_txt = _fmt_price(idx.get("regular_price"), decimals=2)
        chg_txt = _fmt_pct(idx.get("regular_change_pct"))
        p1.append(f"• {idx['label']}: {px_txt} ({arrow} {chg_txt})")
    p1.append(f"• 핵심 배경: {nar.get('us_backdrop', '미확인')}")

    p1.extend(
        [
            "",
            "2️⃣ 관심 종목 동향 (정규장 · 시간외 분리)",
            f"• 설정 종목: {', '.join(w['symbol'] for w in data['us'].get('watchlist') or [])} · 출처: Yahoo Finance",
        ]
    )
    wl_news_ko = nar.get("watchlist_news_ko") or {}
    for row in data["us"].get("watchlist") or []:
        sym = row["symbol"]
        reg_px = _fmt_price(row.get("regular_price"), prefix="$", decimals=2)
        reg_chg = _fmt_pct(row.get("regular_change_pct"))
        reg_day = row.get("regular_trade_date", "미확인")
        if row.get("extended_price") is not None:
            ext_px = _fmt_price(row.get("extended_price"), prefix="$", decimals=2)
            ext_chg = _fmt_pct(row.get("extended_change_pct"))
            ext_txt = f"{row['extended_session']} {ext_px} ({ext_chg}, {row['extended_time_kst']})"
        else:
            ext_txt = "시간외 미확인"
        p1.append(f"• {sym} | 정규장({reg_day}) {reg_px} ({_trend_arrow(row.get('regular_change_pct'))} {reg_chg})")
        p1.append(f"  └ 시간외: {ext_txt}")
        n_items = wl_news_ko.get(sym) or []
        if n_items:
            for ni in n_items[:2]:
                p1.append(f"  └ 뉴스: {ni['summary_ko']} ({ni.get('published_kst', '미확인')})")
                p1.append(f"     {ni['link']}")
        else:
            p1.append("  └ 주요 뉴스: 미확인")

    # ---------------- PART 2: 3. KR + 4. Fear & Greed + 5. Global News + 6. Calendar ----------------
    kr = data["kr"]
    kp, kq = kr["kospi"], kr["kosdaq"]
    dfut, nfut = kr["day_futures"], kr["night_futures"]

    p2: list[str] = [
        "🌅 민호뷰 모닝 브리핑 (2/3)",
        div,
        "",
        "3️⃣ 국내 증시 및 야간 선물",
        f"• 코스피: {_fmt_price(kp.get('price'))} ({_trend_arrow(kp.get('change_pct'))} {_fmt_pct(kp.get('change_pct'))}) [{kp['source']} · {kp['traded_at']}]",
        f"• 코스닥: {_fmt_price(kq.get('price'))} ({_trend_arrow(kq.get('change_pct'))} {_fmt_pct(kq.get('change_pct'))}) [{kq['source']} · {kq['traded_at']}]",
    ]
    if nfut.get("available"):
        nvol = f"{nfut['volume']:,.0f}계약" if nfut.get("volume") is not None else "미확인"
        p2.append(
            f"• 야간 코스피200 선물: {_fmt_price(nfut.get('price'))} "
            f"({_trend_arrow(nfut.get('change_pct'))} {_fmt_pct(nfut.get('change_pct'))} · 거래량 {nvol}) [{nfut['traded_at']}]"
        )
    else:
        p2.append(f"• 야간 코스피200 선물: 미확인 ({nfut.get('note', '실시간 무료 시세 미제공')})")
        dvol = f"{dfut['volume']:,.0f}계약" if dfut.get("volume") is not None else "미확인"
        p2.append(
            f"  └ 참고(정규장 코스피200 선물): {_fmt_price(dfut.get('price'))} "
            f"({_fmt_pct(dfut.get('change_pct'))} · 거래량 {dvol}) [{dfut['source']} · {dfut['traded_at']}]"
        )
    ewy = next((a for a in data["us"].get("macro_aux") or [] if a["symbol"] == "EWY"), None)
    if ewy and ewy.get("regular_price") is not None:
        p2.append(
            f"  └ 참고(미국장 EWY ETF): {_fmt_price(ewy['regular_price'], prefix='$')} "
            f"({_fmt_pct(ewy.get('regular_change_pct'))}) [Yahoo · {ewy.get('regular_trade_date', '미확인')}]"
        )
    p2.append(f"• 오늘({kr['today_date']}) 일정: {kr['schedule_note']}")
    if kr.get("next_open_note"):
        p2.append(f"  └ {kr['next_open_note']}")

    fg = data["fear_greed"]
    fg_score = f"{fg['score']:.1f}" if fg.get("score") is not None else "미확인"
    fg_prev = f"{fg['previous_close']:.1f}" if fg.get("previous_close") is not None else "미확인"
    fg_chg = f"{fg['change']:+.1f}p" if fg.get("change") is not None else "미확인"
    p2.extend(
        [
            "",
            "4️⃣ CNN Fear & Greed (공포·탐욕지수)",
            f"• 현재 지수: {fg_score} ({fg.get('rating_kr', '미확인')}) | 전일 {fg_prev} ({fg_chg})",
            f"• 출처/기준: {fg['source']} · {fg.get('updated_kst', '미확인')}",
        ]
    )
    if fg.get("cnn_news"):
        top_cnn = fg["cnn_news"][0]
        p2.append(f"• CNN Business 참고: {top_cnn['title']}")
        p2.append(f"  {top_cnn['link']}")

    p2.append("")
    p2.append("5️⃣ 미국·글로벌 주요 뉴스")
    aux_bits = []
    for a in data["us"].get("macro_aux") or []:
        if a["symbol"] == "EWY" or a.get("regular_price") is None:
            continue
        if a["unit"] == "$":
            v = f"${a['regular_price']:,.2f}"
        elif a["unit"] == "%":
            v = f"{a['regular_price']:.2f}%"
        else:
            v = f"{a['regular_price']:,.1f}{a['unit']}"
        aux_bits.append(f"{a['label']} {v}({_fmt_pct(a.get('regular_change_pct'))})")
    if aux_bits:
        p2.append(f"• 거시 지표(Yahoo): {' · '.join(aux_bits)}")

    g_items = nar.get("global_news_ko") or []
    if g_items:
        for i, gi in enumerate(g_items[:5], 1):
            p2.append(f"{i}. {gi['summary_ko']} [{gi['source']} · {gi.get('published_kst', '미확인')}]")
            p2.append(f"   {gi['link']}")
    else:
        p2.append("• 주요 뉴스: 미확인 (수집 일시 지연)")

    cal = data["calendar"]
    p2.extend(
        [
            "",
            "6️⃣ 주요 경제 일정 (★★★ 고중요도)",
            f"• 출처/조회: {cal['source']} · {cal.get('checked_kst', '미확인')}",
        ]
    )
    if cal.get("overnight"):
        p2.append("• 밤사이 발표 결과:")
        for ev in cal["overnight"]:
            act = ev["actual"] if ev.get("actual") is not None else "미확인"
            p2.append(
                f"  ├ [{ev['country']}] {ev['title']} ({ev['time_kst']})\n"
                f"  │  실제 {act} / 예측 {ev['forecast']} / 이전 {ev['previous']}"
            )
    else:
        p2.append("• 밤사이 발표 결과: ★★★ 주요 발표 없음")

    if cal.get("today"):
        p2.append("• 오늘 예정(KST):")
        for ev in cal["today"]:
            p2.append(
                f"  ├ [{ev['country']}] {ev['title']} ({ev['time_kst']})\n"
                f"  │  예측 {ev['forecast']} / 이전 {ev['previous']}"
            )
    else:
        p2.append("• 오늘 예정(KST): ★★★ 주요 일정 없음")
        if cal.get("upcoming"):
            p2.append("• 향후 주요 예정(★★★):")
            for ev in cal["upcoming"][:3]:
                p2.append(f"  └ [{ev['country']}] {ev['title']} ({ev['time_kst']} · 예측 {ev['forecast']} / 이전 {ev['previous']})")

    # ---------------- PART 3: 7. KR Themes + 8. Nasdaq-100 RSI & Crypto ----------------
    p3: list[str] = [
        "🌅 민호뷰 모닝 브리핑 (3/3)",
        div,
        "",
        "7️⃣ 국내 주목 테마·종목 (정보 요약 · 매수 추천 아님)",
    ]
    themes = nar.get("kr_themes") or []
    if themes:
        for i, th in enumerate(themes[:5], 1):
            p3.append(f"{i}. {th['sector']} ({th['leaders']})")
            p3.append(f"   └ {th['driver']}")
    else:
        p3.append("• 연결 테마: 미확인")

    rsi = data["nasdaq100_rsi"]
    p3.extend(
        [
            "",
            "8️⃣ 나스닥100 과매도 & 코인 동향",
            f"📌 나스닥100 ({rsi['method']} · 기준일 {rsi['as_of_date']})",
            f"• 출처/수집: {rsi['source']} · 수집 {rsi['collected']}/{rsi['total_constituents']}종목 (미수집 {rsi['missing_count']}개)",
        ]
    )
    if rsi.get("rsi_le_30"):
        items_txt = ", ".join(f"{r['ticker']}({r['rsi14']:.1f})" for r in rsi["rsi_le_30"][:10])
        p3.append(f"• RSI ≤ 30 과매도 ({len(rsi['rsi_le_30'])}개): {items_txt}")
    else:
        p3.append("• RSI ≤ 30 과매도: 해당 없음")

    if rsi.get("rsi_30_33"):
        items_txt = ", ".join(f"{r['ticker']}({r['rsi14']:.1f})" for r in rsi["rsi_30_33"][:10])
        p3.append(f"• RSI 30~33 근접 ({len(rsi['rsi_30_33'])}개): {items_txt}")
    else:
        p3.append("• RSI 30~33 근접: 해당 없음")

    if rsi.get("bottom5_fallback"):
        p3.append("• 과매도 구간 미해당 → RSI 최하위 5개:")
        for r in rsi["bottom5_fallback"]:
            p3.append(
                f"  └ {r['ticker']}: RSI {r['rsi14']:.2f} · 종가 ${_fmt_price(r['close'])} ({_fmt_pct(r['change_pct'])})"
            )

    cr = data["crypto"]
    btc, eth = cr["btc"], cr["eth"]
    btc_krw = _fmt_price(btc.get("krw"), suffix="원", decimals=0)
    btc_usd = f" / ${_fmt_price(btc.get('usd'), decimals=0)}" if btc.get("usd") is not None else ""
    eth_krw = _fmt_price(eth.get("krw"), suffix="원", decimals=0)
    eth_usd = f" / ${_fmt_price(eth.get('usd'), decimals=0)}" if eth.get("usd") is not None else ""
    br = cr["upbit_breadth"]
    p3.extend(
        [
            "",
            f"🪙 코인 동향 (24시간 등락률 기준 · 주식 일간 수익률과 별도)",
            f"• 출처/시각: {cr['source']} · {cr.get('observed_kst', '미확인')}",
            f"• BTC: {btc_krw}{btc_usd} ({_trend_arrow(btc.get('change_24h_pct'))} 24h {_fmt_pct(btc.get('change_24h_pct'))})",
            f"• ETH: {eth_krw}{eth_usd} ({_trend_arrow(eth.get('change_24h_pct'))} 24h {_fmt_pct(eth.get('change_24h_pct'))})",
        ]
    )
    if br.get("total"):
        p3.append(f"• 업비트 KRW 마켓: 상승 {br['advancers']} / 하락 {br['decliners']} / 보합 {br['unchanged']} (총 {br['total']}개)")
    if cr.get("upbit_top_volume"):
        top_txt = ", ".join(
            f"{x['name']}({x['market'].replace('KRW-','')}, 24h {_fmt_pct(x['change_24h_pct'])})"
            for x in cr["upbit_top_volume"][:4]
        )
        p3.append(f"• 업비트 24h 거래대금 상위: {top_txt}")
    c_news = nar.get("crypto_news_ko") or []
    if c_news:
        p3.append("• 코인 주요 이슈:")
        for cn in c_news[:3]:
            p3.append(f"  └ {cn['summary_ko']} ({cn.get('published_kst', '미확인')})")
            p3.append(f"     {cn['link']}")
    else:
        p3.append("• 코인 주요 이슈: 미확인")

    p3.extend(
        [
            "",
            div,
            "ℹ️ 공개·공식 데이터 기반 모닝 브리핑(실계좌·개인정보 미포함 · 투자 권유 아님)",
        ]
    )

    raw_parts = ["\n".join(p1), "\n".join(p2), "\n".join(p3)]
    final_parts: list[str] = []
    limit = min(int(max_chars), TELEGRAM_MAX_MESSAGE_CHARS)
    for part in raw_parts:
        final_parts.extend(split_telegram_message(part, max_chars=limit))
    return final_parts


# ---------------------------------------------------------------------------
# Idempotent Persistent Delivery to Approved Telegram Group Only
# ---------------------------------------------------------------------------


class MorningBriefingDispatcher:
    """Idempotent dispatcher sending the 06:00 KST briefing exclusively to the approved Telegram group."""

    def __init__(
        self,
        *,
        db_path: str | Path = DEFAULT_DB_PATH,
        token: str | None = None,
        group_chat_id: str | None = None,
        sender: Callable[[str, str, str], tuple[str, int | None, int | None, str]] = send_telegram_group_message,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = Path(db_path)
        self._token = token
        self._group_chat_id = group_chat_id
        self.sender = sender
        self.clock = clock
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as db, db:
            db.executescript(DB_SCHEMA)
        if os.name != "nt" and self.db_path.exists():
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    def _credentials(self) -> tuple[str, str]:
        tok = self._token if self._token is not None else os.getenv("TELEGRAM_TOKEN", "")
        gid = self._group_chat_id if self._group_chat_id is not None else os.getenv("TELEGRAM_GROUP_CHAT_ID", "")
        return tok.strip(), gid.strip()

    def send_briefing(
        self,
        run_date: str,
        messages: list[str],
        *,
        force: bool = False,
        pause_seconds: float = 0.6,
    ) -> dict[str, Any]:
        """Send multi-part briefing once per `run_date` (duplicate-safe across retries/restarts)."""
        token, gid = self._credentials()
        ok_cfg, cfg_reason = validate_telegram_group_config(token, gid)
        if not ok_cfg:
            return {"ok": False, "status": "config_error", "detail": cfg_reason, "sent": 0, "total": len(messages)}

        clean_msgs = [m for m in messages if m and m.strip()]
        if not clean_msgs:
            return {"ok": False, "status": "empty", "detail": "발송할 메시지 없음", "sent": 0, "total": 0}

        content_hash = hashlib.sha256("\n---\n".join(clean_msgs).encode("utf-8")).hexdigest()[:24]
        now_ts = self.clock()

        with closing(self._connect()) as db, db:
            existing = db.execute("SELECT * FROM briefing_runs WHERE run_date=?", (run_date,)).fetchone()
            if existing is not None and not force:
                if existing["status"] in {"sent", "sending"}:
                    return {
                        "ok": True,
                        "status": "duplicate_skipped",
                        "detail": f"{run_date} 이미 발송 완료/진행 중 ({existing['status']})",
                        "sent": int(existing["parts_sent"]),
                        "total": int(existing["parts_total"]),
                    }
            db.execute(
                """INSERT OR REPLACE INTO briefing_runs
                   (run_date, content_hash, status, parts_total, parts_sent, message_ids, created_at, sent_at, last_error)
                   VALUES (?, ?, 'sending', ?, 0, '[]', ?, NULL, NULL)""",
                (run_date, content_hash, len(clean_msgs), now_ts),
            )

        msg_ids: list[int] = []
        sent_count = 0
        last_err: str | None = None
        for idx, chunk in enumerate(clean_msgs):
            if idx > 0 and pause_seconds > 0:
                time.sleep(pause_seconds)
            outcome, mid, retry_after, detail = self.sender(token, gid, chunk)
            if outcome == "retry":
                wait_s = min(15.0, float(retry_after or 3.0))
                time.sleep(wait_s)
                outcome, mid, _, detail = self.sender(token, gid, chunk)
            if outcome == "sent":
                sent_count += 1
                if isinstance(mid, int):
                    msg_ids.append(mid)
            else:
                last_err = sanitize_text(detail)
                break

        final_status = "sent" if sent_count == len(clean_msgs) else ("partial" if sent_count > 0 else "failed")
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE briefing_runs
                   SET status=?, parts_sent=?, message_ids=?, sent_at=?, last_error=?
                   WHERE run_date=?""",
                (
                    final_status,
                    sent_count,
                    json.dumps(msg_ids),
                    self.clock() if sent_count > 0 else None,
                    last_err,
                    run_date,
                ),
            )

        return {
            "ok": final_status == "sent",
            "status": final_status,
            "sent": sent_count,
            "total": len(clean_msgs),
            "message_ids": msg_ids,
            "detail": last_err or "ok",
        }


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT_DIR / ".env", override=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="MinhoView independent 06:00 KST Morning Briefing")
    parser.add_argument("--dry-run", action="store_true", help="Collect live data and print formatted messages without sending.")
    parser.add_argument("--send", action="store_true", help="Collect and send once per day to the approved Telegram group.")
    parser.add_argument("--force", action="store_true", help="Allow re-sending for today even if already recorded.")
    parser.add_argument("--no-ai", action="store_true", help="Force deterministic summarizer without AI API calls.")
    parser.add_argument("--dump-json", type=str, default="", help="Optional path to save collected structured JSON.")
    args = parser.parse_args(argv)

    cfg = load_briefing_config()
    if args.no_ai:
        cfg["ai_enabled"] = False

    data = collect_briefing_data(config=cfg)
    messages = format_briefing_messages(data)

    if args.dump_json:
        p = Path(args.dump_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if args.send:
        dispatcher = MorningBriefingDispatcher()
        res = dispatcher.send_briefing(data["run_date"], messages, force=args.force)
        LOGGER.info("모닝 브리핑 발송 결과: %s", json.dumps(res, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    # Default or --dry-run: print preview safely without sending any Telegram message
    for idx, msg in enumerate(messages, 1):
        print(f"========== MESSAGE {idx}/{len(messages)} ({len(msg)} chars) ==========")
        print(msg)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
