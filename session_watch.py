"""Pure session checks for the paper runners. All wall times are exchange local."""
from datetime import datetime
import math
from zoneinfo import ZoneInfo

# Explicit exceptions supplementary to the weekday and exchange quote gates.
def regular(market,wall,entry=False):
    if market=="UPBIT":
        return True
    clock = wall.hour*100+wall.minute
    if wall.tzinfo is not None:
        wall=wall.astimezone(ZoneInfo("America/New_York" if market=="US" else "Asia/Seoul"))
        clock=wall.hour*100+wall.minute
    if wall.weekday()>=5:
        return False
    day = wall.strftime("%Y%m%d")
    if market=="KRX":
        if day in {"20261231","20270101"}:
            return False
        start = 1000 if day=="20270104" else 900
        return start<=clock<(1520 if entry else 1530)
    if market=="US":
        return day not in {"20261225","20270101"} and 930<=clock<1600
    return False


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
