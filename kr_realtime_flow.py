"""Fast intraday & post-market Korean stock investor flow fetcher.

Uses public real-time Naver Stock mobile JSON endpoints so intraday foreign,
institutional, and retail flows update continuously during market hours
instead of staying empty until KRX end-of-day settlement.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import requests

LOGGER = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://m.stock.naver.com/",
}
INDEX_TREND_URL = "https://m.stock.naver.com/api/index/{market}/trend"
INDEX_BASIC_URL = "https://m.stock.naver.com/api/index/{market}/basic"
INDEX_INTEGRATION_URL = "https://m.stock.naver.com/api/index/{market}/integration"
STOCK_INTEGRATION_URL = "https://m.stock.naver.com/api/stock/{code}/integration"
STOCK_BASIC_URL = "https://m.stock.naver.com/api/stock/{code}/basic"


@dataclass(frozen=True)
class MarketFlowSnapshot:
    market: str
    bizdate: str
    foreign_eok: float
    institution_eok: float
    individual_eok: float
    close: float | None = None
    change_pct: float | None = None
    market_status: str = "UNKNOWN"
    traded_at: str = ""
    rising_count: int | None = None
    falling_count: int | None = None
    steady_count: int | None = None
    program_total_eok: float | None = None


@dataclass(frozen=True)
class RealtimeKRFlows:
    kospi: MarketFlowSnapshot | None
    kosdaq: MarketFlowSnapshot | None
    total_foreign_eok: float | None
    total_institution_eok: float | None
    total_individual_eok: float | None
    fetched_at: str
    total_program_eok: float | None = None
    total_rising: int | None = None
    total_falling: int | None = None
    total_steady: int | None = None


@dataclass(frozen=True)
class StockFlowRow:
    bizdate: str
    close: float
    foreign_qty: int
    institution_qty: int
    individual_qty: int
    foreign_hold_ratio: str


@dataclass(frozen=True)
class StockRealtimeFlow:
    code: str
    name: str
    price: float | None
    change_pct: float | None
    market_status: str
    traded_at: str
    rows: tuple[StockFlowRow, ...]


def _parse_number(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    if not isinstance(raw, str):
        raise ValueError(f"숫자로 변환할 수 없는 값입니다: {raw!r}")
    cleaned = raw.strip().replace(",", "").replace("+", "").replace("%", "")
    if not cleaned or cleaned in {"-", "--", "N/A"}:
        return 0.0
    return float(cleaned)


def parse_index_flow(
    market: str,
    trend_payload: dict[str, Any],
    basic_payload: dict[str, Any] | None = None,
    integration_payload: dict[str, Any] | None = None,
) -> MarketFlowSnapshot:
    if not isinstance(trend_payload, dict):
        raise ValueError(f"{market} 수급 응답 형식이 올바르지 않습니다.")
    bizdate = str(trend_payload.get("bizdate") or "").strip()
    foreign_eok = _parse_number(trend_payload.get("foreignValue", 0))
    institution_eok = _parse_number(trend_payload.get("institutionalValue", 0))
    individual_eok = _parse_number(trend_payload.get("personalValue", 0))

    close: float | None = None
    change_pct: float | None = None
    market_status = "UNKNOWN"
    traded_at = ""
    if isinstance(basic_payload, dict):
        if basic_payload.get("closePrice") is not None:
            try:
                close = _parse_number(basic_payload["closePrice"])
            except ValueError:
                close = None
        if basic_payload.get("fluctuationsRatio") is not None:
            try:
                change_pct = _parse_number(basic_payload["fluctuationsRatio"])
            except ValueError:
                change_pct = None
        market_status = str(basic_payload.get("marketStatus") or "UNKNOWN").upper()
        traded_at = str(basic_payload.get("localTradedAt") or "")

    rising_count: int | None = None
    falling_count: int | None = None
    steady_count: int | None = None
    program_total_eok: float | None = None
    if isinstance(integration_payload, dict):
        updown = integration_payload.get("upDownStockInfo")
        if isinstance(updown, dict):
            try:
                rising_count = int(round(_parse_number(updown.get("riseCount", 0)))) + int(
                    round(_parse_number(updown.get("upperCount", 0)))
                )
                falling_count = int(round(_parse_number(updown.get("fallCount", 0)))) + int(
                    round(_parse_number(updown.get("lowerCount", 0)))
                )
                steady_count = int(round(_parse_number(updown.get("steadyCount", 0))))
            except ValueError:
                rising_count = falling_count = steady_count = None
        prog = integration_payload.get("programTrendInfo")
        if isinstance(prog, dict) and prog.get("indexTotalReal") is not None:
            try:
                program_total_eok = _parse_number(prog["indexTotalReal"])
            except ValueError:
                program_total_eok = None

    return MarketFlowSnapshot(
        market=market,
        bizdate=bizdate,
        foreign_eok=foreign_eok,
        institution_eok=institution_eok,
        individual_eok=individual_eok,
        close=close,
        change_pct=change_pct,
        market_status=market_status,
        traded_at=traded_at,
        rising_count=rising_count,
        falling_count=falling_count,
        steady_count=steady_count,
        program_total_eok=program_total_eok,
    )


def parse_stock_realtime_flow(
    code: str,
    integration_payload: dict[str, Any],
    basic_payload: dict[str, Any] | None = None,
    limit: int = 7,
) -> StockRealtimeFlow:
    name = str(integration_payload.get("stockName") or code)
    price: float | None = None
    change_pct: float | None = None
    market_status = "UNKNOWN"
    traded_at = ""
    if isinstance(basic_payload, dict):
        name = str(basic_payload.get("stockName") or name)
        if basic_payload.get("closePrice") is not None:
            try:
                price = _parse_number(basic_payload["closePrice"])
            except ValueError:
                price = None
        if basic_payload.get("fluctuationsRatio") is not None:
            try:
                change_pct = _parse_number(basic_payload["fluctuationsRatio"])
            except ValueError:
                change_pct = None
        market_status = str(basic_payload.get("marketStatus") or "UNKNOWN").upper()
        traded_at = str(basic_payload.get("localTradedAt") or "")

    raw_rows = integration_payload.get("dealTrendInfos") or []
    rows: list[StockFlowRow] = []
    for item in raw_rows[:limit]:
        if not isinstance(item, dict):
            continue
        rows.append(
            StockFlowRow(
                bizdate=str(item.get("bizdate") or ""),
                close=_parse_number(item.get("closePrice", 0)),
                foreign_qty=int(round(_parse_number(item.get("foreignerPureBuyQuant", 0)))),
                institution_qty=int(round(_parse_number(item.get("organPureBuyQuant", 0)))),
                individual_qty=int(round(_parse_number(item.get("individualPureBuyQuant", 0)))),
                foreign_hold_ratio=str(item.get("foreignerHoldRatio") or "—"),
            )
        )
    return StockRealtimeFlow(
        code=code,
        name=name,
        price=price,
        change_pct=change_pct,
        market_status=market_status,
        traded_at=traded_at,
        rows=tuple(rows),
    )


def _fetch_json(url: str, session: Any = requests, timeout: float = 6.0) -> dict[str, Any]:
    response = session.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"JSON 객체 응답이 아닙니다: {url}")
    return payload


def fetch_realtime_kr_flows(session: Any = requests, timeout: float = 6.0) -> RealtimeKRFlows:
    """Fetch live intraday KOSPI + KOSDAQ investor flows, breadth, and program flows concurrently."""
    urls = {
        "kospi_trend": INDEX_TREND_URL.format(market="KOSPI"),
        "kospi_basic": INDEX_BASIC_URL.format(market="KOSPI"),
        "kospi_int": INDEX_INTEGRATION_URL.format(market="KOSPI"),
        "kosdaq_trend": INDEX_TREND_URL.format(market="KOSDAQ"),
        "kosdaq_basic": INDEX_BASIC_URL.format(market="KOSDAQ"),
        "kosdaq_int": INDEX_INTEGRATION_URL.format(market="KOSDAQ"),
    }
    results: dict[str, dict[str, Any] | None] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            key: pool.submit(_fetch_json, url, session, timeout)
            for key, url in urls.items()
        }
        for key, future in futures.items():
            try:
                results[key] = future.result()
            except Exception as exc:
                LOGGER.warning("실시간 국내 수급 조회 실패(%s): %s", key, exc)
                results[key] = None

    kospi: MarketFlowSnapshot | None = None
    if results.get("kospi_trend") is not None:
        try:
            kospi = parse_index_flow(
                "KOSPI",
                results["kospi_trend"],
                results.get("kospi_basic"),
                results.get("kospi_int"),
            )
        except Exception as exc:
            LOGGER.warning("KOSPI 수급 파싱 실패: %s", exc)

    kosdaq: MarketFlowSnapshot | None = None
    if results.get("kosdaq_trend") is not None:
        try:
            kosdaq = parse_index_flow(
                "KOSDAQ",
                results["kosdaq_trend"],
                results.get("kosdaq_basic"),
                results.get("kosdaq_int"),
            )
        except Exception as exc:
            LOGGER.warning("KOSDAQ 수급 파싱 실패: %s", exc)

    parts = [snap for snap in (kospi, kosdaq) if snap is not None]
    total_foreign = sum(s.foreign_eok for s in parts) if parts else None
    total_inst = sum(s.institution_eok for s in parts) if parts else None
    total_indiv = sum(s.individual_eok for s in parts) if parts else None
    prog_vals = [s.program_total_eok for s in parts if s.program_total_eok is not None]
    total_prog = sum(prog_vals) if prog_vals else None
    breadth_parts = [s for s in parts if s.rising_count is not None and s.falling_count is not None]
    total_rising = sum(s.rising_count or 0 for s in breadth_parts) if breadth_parts else None
    total_falling = sum(s.falling_count or 0 for s in breadth_parts) if breadth_parts else None
    total_steady = sum(s.steady_count or 0 for s in breadth_parts) if breadth_parts else None

    return RealtimeKRFlows(
        kospi=kospi,
        kosdaq=kosdaq,
        total_foreign_eok=total_foreign,
        total_institution_eok=total_inst,
        total_individual_eok=total_indiv,
        fetched_at=datetime.now(KST).strftime("%H:%M:%S"),
        total_program_eok=total_prog,
        total_rising=total_rising,
        total_falling=total_falling,
        total_steady=total_steady,
    )


def fetch_stock_realtime_flow(
    code: str,
    session: Any = requests,
    timeout: float = 6.0,
    limit: int = 7,
) -> StockRealtimeFlow:
    """Fetch live quote + recent daily investor flows for a 6-digit KRX stock code."""
    clean_code = code.strip().upper().replace("KRX:", "").replace(".KS", "").replace(".KQ", "").zfill(6)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_int = pool.submit(_fetch_json, STOCK_INTEGRATION_URL.format(code=clean_code), session, timeout)
        f_bas = pool.submit(_fetch_json, STOCK_BASIC_URL.format(code=clean_code), session, timeout)
        integration = f_int.result()
        try:
            basic = f_bas.result()
        except Exception:
            basic = None
    return parse_stock_realtime_flow(clean_code, integration, basic, limit=limit)
