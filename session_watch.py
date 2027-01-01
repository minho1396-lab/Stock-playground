"""Pure session checks shared by paper runners AND UI. All wall times are exchange local."""
from datetime import datetime
import math
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")
NY_TZ = ZoneInfo("America/New_York")

# Official 2026-2027 holiday & early-close calendars (supplementary to weekday & quote gates)
KRX_HOLIDAYS = {
    "20261225", "20261231",
    "20270101", "20270206", "20270207", "20270208", "20270209",
    "20270301", "20270505", "20270513", "20270606", "20270815",
    "20270914", "20270915", "20270916", "20271003", "20271004",
    "20271009", "20271225", "20271231",
}
KRX_LATE_OPEN_DAYS = {
    "20270104": 1000,  # KRX first trading day of 2027 opens 10:00 KST
}
US_HOLIDAYS = {
    "20261225",
    "20270101", "20270118", "20270215", "20270326", "20270531",
    "20270618", "20270705", "20270906", "20271125", "20271224",
}
US_EARLY_CLOSE_DAYS = {
    "20261127": 1300, "20261224": 1300,
    "20270702": 1300, "20271126": 1300,
}


def market_session_status(market: str, wall: datetime | None = None, *, entry: bool = False) -> dict:
    """Single source of truth for market open/holiday/early-close/timezone status (bots + UI)."""
    now = wall or datetime.now(KST)
    if market == "UPBIT":
        local = now.astimezone(KST) if now.tzinfo is not None else now.replace(tzinfo=KST)
        return {
            "market": "UPBIT",
            "is_open": True,
            "early_close": False,
            "status_label": "24시간 운영",
            "reason": "연중무휴",
            "local_time": local.strftime("%Y-%m-%d %H:%M KST"),
            "kst_time": local.strftime("%Y-%m-%d %H:%M KST"),
        }
    tz = NY_TZ if market == "US" else KST
    local = now.astimezone(tz) if now.tzinfo is not None else now.replace(tzinfo=tz)
    kst = local.astimezone(KST)
    day = local.strftime("%Y%m%d")
    clock = local.hour * 100 + local.minute
    tz_tag = local.tzname() or ("ET" if market == "US" else "KST")
    base = {
        "market": market,
        "early_close": False,
        "local_time": f"{local:%Y-%m-%d %H:%M} {tz_tag}",
        "kst_time": f"{kst:%Y-%m-%d %H:%M} KST",
    }
    if local.weekday() >= 5:
        return {**base, "is_open": False, "status_label": "주말 휴장", "reason": "주말"}
    if market == "KRX":
        if day in KRX_HOLIDAYS:
            return {**base, "is_open": False, "status_label": "휴장일", "reason": f"KRX 휴장({day})"}
        start = KRX_LATE_OPEN_DAYS.get(day, 900)
        end = 1520 if entry else 1530
        is_open = start <= clock < end
        return {
            **base,
            "is_open": is_open,
            "status_label": "정규장 운영 중" if is_open else "장외 시간",
            "reason": f"{start // 100:02d}:{start % 100:02d}~{end // 100:02d}:{end % 100:02d} KST",
        }
    if market == "US":
        if day in US_HOLIDAYS:
            return {**base, "is_open": False, "status_label": "휴장일", "reason": f"US 휴장({day})"}
        early_end = US_EARLY_CLOSE_DAYS.get(day)
        end = early_end if early_end is not None else 1600
        is_open = 930 <= clock < end
        early_flag = early_end is not None
        lbl = ("조기마감 정규장" if is_open else "조기마감 장외") if early_flag else ("정규장 운영 중" if is_open else "장외 시간")
        return {
            **base,
            "is_open": is_open,
            "early_close": early_flag,
            "status_label": lbl,
            "reason": f"09:30~{end // 100:02d}:{end % 100:02d} {tz_tag}",
        }
    return {**base, "is_open": False, "status_label": "미확인", "reason": "알 수 없는 시장"}


def regular(market, wall, entry=False):
    return bool(market_session_status(market, wall, entry=entry)["is_open"])


def quote_marks(positions,bars):
    return {t:("수신 대기" if t not in bars else
                f'{bars[t]["close"]:,.2f} · {datetime.fromtimestamp(bars[t]["timestamp"],ZoneInfo("Asia/Seoul")):%H:%M:%S} KST')
            for t in positions}


def intraday_frame(frame,quote,day):
    """Temporary OHLCV for screening. Never store an incomplete bar in research."""
    import pandas as pd
    if frame.empty or pd.Timestamp(frame.index[-1]).date()>=day:
        raise ValueError("기준일 일봉 중복")
    values = {k:float(quote[k]) for k in ("open","high","low","close","volume")}
    if not all(math.isfinite(v) and v>0 for v in values.values()):
        raise ValueError("장중 시세 누락")
    if not values["low"]<=min(values["open"],values["close"])<=max(values["open"],values["close"])<=values["high"]:
        raise ValueError("장중 가격 범위 이상")
    return pd.concat([frame,pd.DataFrame([values],index=[pd.Timestamp(day)])])


def can_review(previous,price,now):
    if not previous:
        return True
    return (previous["count"]<2 and now-previous["at"]>=5400 and
            abs(price/previous["price"]-1)>=.01)
