"""Public FRED short-term interest-rate history for Korea and the United States."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from io import StringIO
from zoneinfo import ZoneInfo

import pandas as pd
import requests

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
KOREA_SERIES = "IRSTCI01KRM156N"
US_SERIES = "FEDFUNDS"
KST = ZoneInfo("Asia/Seoul")


@dataclass(frozen=True)
class RateSpread:
    history: pd.DataFrame
    korea_rate: float
    us_rate: float
    spread: float
    observation_date: str


def parse_fred_rate_csv(
    content: str, today: date | None = None
) -> RateSpread:
    try:
        data = pd.read_csv(StringIO(content), na_values=["."])
    except (pd.errors.ParserError, ValueError) as exc:
        raise ValueError("FRED CSV 형식을 읽을 수 없습니다.") from exc

    required = {"observation_date", KOREA_SERIES, US_SERIES}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("FRED CSV에 필요한 금리 계열이 없습니다.")

    data["observation_date"] = pd.to_datetime(
        data["observation_date"], errors="coerce"
    )
    for series in (KOREA_SERIES, US_SERIES):
        data[series] = pd.to_numeric(data[series], errors="coerce")
    data = data.dropna(subset=["observation_date", KOREA_SERIES, US_SERIES])
    if data.empty:
        raise ValueError("한국과 미국 금리의 공통 관측치가 없습니다.")

    current_day = today or datetime.now(KST).date()
    cutoff = pd.Timestamp(current_day) - pd.DateOffset(months=24)
    data = data.loc[data["observation_date"] >= cutoff].sort_values(
        "observation_date"
    )
    if data.empty:
        raise ValueError("최근 24개월 구간에 공통 금리 데이터가 없습니다.")

    history = data.loc[:, ["observation_date", KOREA_SERIES, US_SERIES]].copy()
    history = history.rename(
        columns={
            "observation_date": "날짜",
            KOREA_SERIES: "한국 단기금리",
            US_SERIES: "미국 연방기금 실효금리",
        }
    )
    history["한-미 스프레드"] = (
        history["한국 단기금리"] - history["미국 연방기금 실효금리"]
    )
    latest = history.iloc[-1]
    return RateSpread(
        history=history,
        korea_rate=float(latest["한국 단기금리"]),
        us_rate=float(latest["미국 연방기금 실효금리"]),
        spread=float(latest["한-미 스프레드"]),
        observation_date=latest["날짜"].strftime("%Y-%m"),
    )


def fetch_rate_spread(today: date | None = None) -> RateSpread:
    response = requests.get(
        FRED_CSV_URL,
        params={"id": f"{US_SERIES},{KOREA_SERIES}"},
        headers={"User-Agent": "MinhoPlayground/1.0"},
        timeout=(4, 12),
    )
    response.raise_for_status()
    return parse_fred_rate_csv(response.text, today=today)
