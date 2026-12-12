"""Best-effort parser for high-impact events on Investing.com's calendar page."""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup, Tag

CALENDAR_URL = "https://www.investing.com/economic-calendar/"
KST = ZoneInfo("Asia/Seoul")
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}


class EconomicCalendarError(ValueError):
    """Raised when the calendar page cannot provide usable event rows."""


def _calendar_table(soup: BeautifulSoup) -> Tag | None:
    required_headers = {
        "time",
        "cur.",
        "event",
        "imp.",
        "actual",
        "forecast",
        "previous",
    }
    for table in soup.find_all("table"):
        headers = {
            header.get_text(" ", strip=True).lower()
            for header in table.find_all("th")
        }
        if required_headers.issubset(headers):
            return table
    return None


def _importance_is_high(cell: Tag) -> bool:
    visible = cell.get_text(" ", strip=True)
    if visible.count("★") >= 3:
        return True

    indicator_nodes = cell.select(
        '[class*="Bullish"], [class*="bullish"], [class*="star"], '
        '[data-test*="star"], [data-importance], [data-impact]'
    )
    if len(indicator_nodes) >= 3:
        return True

    nodes = [cell, *cell.find_all(True)]
    for node in nodes:
        for attribute in ("data-importance", "data-impact", "aria-label", "title"):
            value = node.get(attribute)
            if not isinstance(value, str):
                continue
            lowered = value.lower()
            if "high" in lowered or "very high" in lowered:
                return True
            if re.fullmatch(r"\s*3\s*(?:star|stars|/3)?\s*", lowered):
                return True
    return False


def _parse_datetime_value(value: str, visible_time: str) -> datetime | None:
    raw = value.strip()
    if not raw:
        return None

    if re.fullmatch(r"\d{10,13}", raw):
        timestamp = float(raw)
        if len(raw) == 13:
            timestamp /= 1000
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).astimezone(KST)

    normalized = raw.replace("/", "-")
    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError:
        parsed = None

    if parsed is None:
        for pattern in (
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d",
        ):
            try:
                parsed = datetime.strptime(normalized, pattern)
                break
            except ValueError:
                continue
    if parsed is None:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=KST)
        if parsed.time() == time.min:
            match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", visible_time)
            if match:
                parsed = parsed.replace(
                    hour=int(match.group(1)),
                    minute=int(match.group(2)),
                )
    return parsed.astimezone(KST)


def _event_datetime(row: Tag, time_cell: Tag) -> datetime | None:
    candidates: list[str] = []
    for node in (row, *row.find_all(True), time_cell, *time_cell.find_all(True)):
        for attribute in (
            "data-event-datetime",
            "data-timestamp",
            "data-event-timestamp",
            "datetime",
            "data-date",
        ):
            value = node.get(attribute)
            if isinstance(value, str) and value.strip():
                candidates.append(value)
    visible_time = time_cell.get_text(" ", strip=True)
    for candidate in candidates:
        parsed = _parse_datetime_value(candidate, visible_time)
        if parsed is not None:
            return parsed
    return None


def parse_investing_calendar(
    html: str, today: date | None = None
) -> list[dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    table = _calendar_table(soup)
    if table is None:
        raise EconomicCalendarError("캘린더 표 형식을 찾을 수 없습니다.")

    rows = table.select("tbody tr")
    if not rows:
        rows = soup.select("tr.js-event-item")
    if not rows:
        return []

    current_day = today or datetime.now(KST).date()
    week_end = current_day + timedelta(days=6 - current_day.weekday())
    events: list[dict[str, str]] = []
    for row in rows:
        cells = row.find_all("td")
        if len(cells) < 7 or not _importance_is_high(cells[3]):
            continue
        event_time = _event_datetime(row, cells[0])
        if event_time is None or not current_day <= event_time.date() <= week_end:
            continue

        currency_cell = cells[1]
        country_node = currency_cell.select_one("[title]")
        country = (
            country_node.get("title", "").strip()
            if country_node is not None
            else ""
        )
        currency = currency_cell.get_text(" ", strip=True)
        if country and currency and country.lower() not in currency.lower():
            country = f"{country} ({currency})"
        elif not country:
            country = currency or "—"

        event_name = cells[2].get_text(" ", strip=True)
        if not event_name:
            continue
        events.append(
            {
                "발표 시각(KST)": event_time.strftime("%Y-%m-%d %H:%M"),
                "국가": country,
                "지표명": event_name,
                "실제(Actual)": cells[4].get_text(" ", strip=True) or "—",
                "예측(Forecast)": cells[5].get_text(" ", strip=True) or "—",
                "이전(Previous)": cells[6].get_text(" ", strip=True) or "—",
            }
        )

    return sorted(events, key=lambda event: event["발표 시각(KST)"])


def fetch_high_impact_events(today: date | None = None) -> list[dict[str, str]]:
    response = requests.get(
        CALENDAR_URL,
        params={"timeFilter": "thisWeek", "timeZone": "8"},
        headers=_HEADERS,
        timeout=(4, 10),
    )
    response.raise_for_status()
    events = parse_investing_calendar(response.text, today=today)
    if not events:
        raise EconomicCalendarError(
            "Investing.com 응답에 이번 주 고중요도 일정 행이 없습니다."
        )
    return events
