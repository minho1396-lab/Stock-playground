"""Market summary calculations and data retrieval for the Streamlit dashboard."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

LOGGER = logging.getLogger(__name__)
MARKETS = ("KOSPI", "KOSDAQ")
SECTOR_COLUMNS = ("종목명", "업종명", "등락률", "시가총액")
from kiwoom_market import market as get_market
from kr_realtime_flow import fetch_realtime_kr_flows


@dataclass(frozen=True)
class MarketQuote:
    close: float
    change_pct: float
    above_sma20: bool | None = None


@dataclass(frozen=True)
class MarketBreadth:
    advancing: int
    declining: int
    unchanged: int
    advance_ratio: float | None
    markets: tuple[str, ...]


@dataclass(frozen=True)
class SectorLeader:
    name: str
    change_pct: float
    stock_count: int


@dataclass(frozen=True)
class MarketBriefing:
    quotes: dict[str, MarketQuote | None]
    flows_eok: dict[str, float | None]
    breadth: MarketBreadth | None
    sectors: tuple[SectorLeader, ...] | None
    markets: tuple[str, ...]


def _quote_from_closes(
    closes: pd.Series, include_sma20: bool = False
) -> MarketQuote:
    values = pd.to_numeric(closes, errors="coerce").dropna().sort_index()
    required = 21 if include_sma20 else 2
    if len(values) < required:
        raise ValueError(f"가격 데이터가 {required}개 미만입니다.")

    previous_close = float(values.iloc[-2])
    latest_close = float(values.iloc[-1])
    if previous_close <= 0.0:
        raise ValueError("전일 종가가 0 이하입니다.")
    change_pct = (latest_close / previous_close - 1.0) * 100.0
    above_sma20 = None
    if include_sma20:
        above_sma20 = latest_close > float(values.iloc[-20:].mean())
    return MarketQuote(latest_close, change_pct, above_sma20)


def _clean_classifications(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("업종 분류 데이터가 비어 있습니다.")
    missing = [column for column in SECTOR_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"업종 데이터 열이 없습니다: {', '.join(missing)}")

    cleaned = frame.loc[:, SECTOR_COLUMNS].copy()
    cleaned["등락률"] = pd.to_numeric(cleaned["등락률"], errors="coerce")
    cleaned["시가총액"] = pd.to_numeric(cleaned["시가총액"], errors="coerce")
    cleaned = cleaned.dropna(subset=["업종명", "등락률", "시가총액"])
    return cleaned[cleaned["시가총액"] > 0]


def _summarize_breadth(
    frames: list[pd.DataFrame], markets: tuple[str, ...]
) -> MarketBreadth:
    changes = pd.concat([frame["등락률"] for frame in frames], ignore_index=True)
    if changes.empty:
        raise ValueError("등락률 데이터가 비어 있습니다.")
    advancing = int((changes > 0).sum())
    declining = int((changes < 0).sum())
    unchanged = int((changes == 0).sum())
    active = advancing + declining
    ratio = advancing / active if active else None
    return MarketBreadth(advancing, declining, unchanged, ratio, markets)


def _top_sector_performance(
    frames: list[pd.DataFrame], limit: int = 5
) -> tuple[SectorLeader, ...]:
    if not frames:
        raise ValueError("업종 데이터가 없습니다.")
    data = pd.concat(frames, ignore_index=True)
    data["가중등락액"] = data["등락률"] * data["시가총액"]
    grouped = (
        data.groupby("업종명", as_index=False)
        .agg(
            가중등락액=("가중등락액", "sum"),
            시가총액=("시가총액", "sum"),
            종목수=("종목명", "count"),
        )
    )
    grouped = grouped[grouped["시가총액"] > 0]
    grouped["등락률"] = grouped["가중등락액"] / grouped["시가총액"]
    grouped = grouped.sort_values("등락률", ascending=False).head(limit)
    return tuple(
        SectorLeader(
            name=str(row["업종명"]),
            change_pct=float(row["등락률"]),
            stock_count=int(row["종목수"]),
        )
        for _, row in grouped.iterrows()
    )


def _log_data_failure(label: str, exc: Exception) -> None:
    LOGGER.warning("%s 데이터 조회 실패: %s", label, exc, exc_info=True)


def fetch_market_briefing(end_date: str) -> MarketBriefing:
    """Fetch independent daily market indicators concurrently, retaining partial results."""
    try:
        stock = get_market()
    except RuntimeError:
        stock = None

    def _fetch_yf_quote(name: str, symbol: str, *, include_sma20: bool = False) -> MarketQuote | None:
        try:
            import yfinance as yf

            history = yf.Ticker(symbol).history(
                period="3mo" if include_sma20 else "1mo",
                interval="1d",
                auto_adjust=False,
            )
            if "Close" not in history:
                raise ValueError("종가 데이터 열이 없습니다.")
            return _quote_from_closes(history["Close"], include_sma20=include_sma20)
        except Exception as exc:
            _log_data_failure(name, exc)
            return None

    def _fetch_krx_index(name,code):
        if stock is None:
            return None
        try:
            frame = stock.index(code,end_date)
            return _quote_from_closes(frame["close"],include_sma20=True)
        except Exception as exc:
            _log_data_failure(name,exc)
            return None

    def _fetch_flow():
        flows = dict.fromkeys(("외국인","기관","개인"))
        try:
            live = fetch_realtime_kr_flows()
            if all(v and v.bizdate.replace("-","")==end_date for v in (live.kospi,live.kosdaq)):
                flows.update({"외국인":live.total_foreign_eok,"기관":live.total_institution_eok,
                              "개인":live.total_individual_eok})
        except Exception as exc:
            _log_data_failure("시장 종합 수급",exc)
        return flows

    def _fetch_classification(group):
        if stock is None:
            return None
        try:
            table = stock.market_table(end_date,saved_only=True)
            return _clean_classifications(table[table["시장"]==group])
        except Exception as exc:
            LOGGER.info("키움 업종 자료 대기 %s (%s)",group,type(exc).__name__)
            return None

    with ThreadPoolExecutor(max_workers=9) as pool:
        quote_futures = {
            "kospi": pool.submit(_fetch_krx_index, "코스피", "001"),
            "kosdaq": pool.submit(_fetch_krx_index, "코스닥", "101"),
            "usdkrw": pool.submit(_fetch_yf_quote, "원/달러 환율", "KRW=X"),
            "nasdaq": pool.submit(_fetch_yf_quote, "나스닥", "^IXIC"),
        }
        flow = pool.submit(_fetch_flow)
        class_futures = [
            (market, pool.submit(_fetch_classification, market))
            for market in MARKETS
        ]

        quotes = {key: fut.result() for key, fut in quote_futures.items()}
        flows_eok = flow.result()
        classification_frames: list[pd.DataFrame] = []
        successful_markets: list[str] = []
        for market, fut in class_futures:
            frame = fut.result()
            if frame is not None:
                classification_frames.append(frame)
                successful_markets.append(market)

    markets = tuple(successful_markets)
    breadth: MarketBreadth | None = None
    sectors: tuple[SectorLeader, ...] | None = None
    if classification_frames:
        try:
            breadth = _summarize_breadth(classification_frames, markets)
        except Exception as exc:
            _log_data_failure("시장 등락 비율", exc)
        try:
            sectors = _top_sector_performance(classification_frames)
        except Exception as exc:
            _log_data_failure("주도 업종", exc)

    return MarketBriefing(quotes, flows_eok, breadth, sectors, markets)
