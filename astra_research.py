"""Bounded research tasks. Only data, never executable instructions, comes from the model."""
from __future__ import annotations

import math
from typing import Any
import pandas as pd

TASKS = {
    "trend": ("추세 지속성", "중기 추세와 단기 반등의 충돌 확인"),
    "risk": ("손익비와 변동성", "목표 도달 여지와 손절 위험 검토"),
    "liquidity": ("유동성", "거래량과 수급이 가격 움직임을 뒷받침하는지 검토"),
}


def number(value: Any) -> float | None:
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def snapshot(frame: pd.DataFrame, focus: str) -> dict:
    if frame is None or frame.empty:
        return {}
    df = frame.rename(columns={"시가":"open","고가":"high","저가":"low","종가":"close","거래량":"volume"})
    if not {"open","high","low","close","volume"}.issubset(df):
        return {"invalid": "가격·거래량 열 누락"}
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        return {"invalid": "봉 순서 또는 중복 오류"}
    last = df.iloc[-1]
    o, h, l, c, v = (number(last[col]) for col in ("open","high","low","close","volume"))
    if None in (o,h,l,c,v) or not (0 < l <= min(o,c) <= max(o,c) <= h and v > 0):
        return {"invalid": "최근 봉 가격 범위·거래량 오류"}
    out = {"bar_time": str(df.index[-1]), "ohlcv": [o,h,l,c,v]}
    if len(df) >= 21:
        if focus == "trend":
            out["ma20"] = number(df.close.tail(20).mean())
            out["return_20_pct"] = round(100*(c / max(float(df.close.iloc[-21]), 1e-9)-1), 2)
        elif focus == "liquidity":
            out["volume_mean_20_prior"] = number(df.volume.iloc[-21:-1].mean())
            out["turnover_proxy"] = round(c*v)
        else:
            out["range_20"] = [number(df.low.tail(20).min()), number(df.high.tail(20).max())]
            out["volatility_daily_pct"] = number(df.close.tail(21).pct_change().std()*100)
    return out


def screen_packet(row, market: str, focus: str) -> tuple[dict, str, float]:
    """Use equivalent fields from KRX, public KR and US scanners. Never substitute RSI2 for RSI14."""
    def first(*cols):
        return next((number(row.get(k)) for k in cols if number(row.get(k)) is not None), None)
    price = first("현재가", "현재가($)")
    stop = first("추천손절", "추천손절(-2ATR)", "추천손절($)")
    target = first("3일목표가", "1차익절(+3ATR)", "목표가($)")
    if None in (price, stop, target) or not 0 < stop < price < target:
        return {}, "손절·현재가·목표가 누락 또는 순서 오류", 0
    rr = (target-price)/(price-stop)
    data = {"currency": "USD" if market == "US" else "KRW", "price":price, "stop":stop,
            "target":target, "reward_risk":round(rr, 3), "risk_pct":round(100*(price-stop)/price, 2),
            "target_pct":round(100*(target-price)/price, 2), "focus": focus}
    for key in ("기준봉","등락률(%)","3일 점수","TV 점수","셋업 유형","RSI14","RSI(2)","RVOL","RVOL 환산",
                "거래량","거래대금 추정","일목추세","+DI","-DI","ADX14","3일 기대폭(%)","3일 외인(억)",
                "3일 기관(억)","외인(억)","기관(억)","SEPA","추천 사유"):
        value = row.get(key)
        if value is not None and pd.notna(value) and str(value) not in ("—", "", "nan"):
            if isinstance(value, str):
                data[key] = value[:220]
            elif number(value) is not None:
                data[key] = number(value)
    if any(not 0 <= data[k] <= 100 for k in ("RSI14","RSI(2)","ADX14") if k in data):
        return {}, "지표 범위 오류", 0
    if any(data[k] <= 0 for k in ("거래량","RVOL") if k in data):
        return {}, "거래량 확인 필요", 0
    if rr < 1.15:
        return data, "손익비 1.15 미만", 0
    # Used only to order candidates within the existing eligibility rules.
    strength = first("3일 점수","TV 점수") or 0
    bonus = {"trend": 4 * (data.get("일목추세") == "통과") + 3 * (data.get("+DI",0)>data.get("-DI",0)),
             "risk": 3 * min(rr, 3) - min(data["risk_pct"], 10)/2,
             "liquidity": 4 * min(data.get("RVOL", 0), 2)}
    return data, "", strength + bonus[focus]


def fill_points(events, market, symbol, chart_index, timeframe="일봉"):
    """Project actual ledger fills onto displayed candles only. The intraday axis is KST."""
    index = pd.DatetimeIndex(chart_index)[-90:]
    if index.empty:
        return []
    def normalize(value):
        code = str(value).upper()
        return code.split(".")[0].zfill(6) if market=="KRX" else code
    result = []
    duration = {"15분":15, "1시간":60, "4시간":240}
    for event in events:
        if normalize(event.get("ticker","")) != normalize(symbol):
            continue
        price, qty = number(event.get("fill_price")), number(event.get("quantity"))
        side = event.get("side")
        if not price or not qty or price<=0 or qty<=0 or not side:
            continue
        time = pd.to_datetime(event.get("timestamp"),errors="coerce")
        if pd.isna(time):
            continue
        local = time.tz_localize("Asia/Seoul") if time.tz is None else time.tz_convert("Asia/Seoul")
        kst = local.tz_localize(None)
        if timeframe in duration or market == "UPBIT":
            width = pd.Timedelta(minutes=duration.get(timeframe,10080 if timeframe=="주봉" else 1440))
            pos = index.searchsorted(kst,side="right")-1
            if pos<0 or kst-index[pos] >= width:
                continue
        else:
            exch = local.tz_convert("America/New_York") if market=="US" else local
            day = pd.to_datetime(str(event.get("trade_date") or exch.strftime("%Y%m%d")),format="%Y%m%d",errors="coerce")
            if pd.isna(day):
                continue
            width = "W-SUN" if timeframe=="주봉" else "D"
            hits = index.to_period(width) == day.to_period(width)
            if not hits.any():
                continue
            pos = int(hits.argmax())
        result.append({"bar":index[pos], "side":str(side), "buy":side in ("매수","BUY"),
                       "qty":qty,"price":price,"time":kst.strftime("%Y-%m-%d %H:%M:%S"),
                       "reason":str(event.get("reason",""))})
    return result


def reprice_buy(quote, original_price, stop, target, allocation, fee_rate, precision):
    """Do not chase a changed setup or increase notional beyond the original cash slot."""
    price = number(quote)
    if not price or not 0 < stop < price < target:
        return None
    if abs(price/original_price-1) > 0.003 or (target-price)/(price-stop) < 1.15:
        return None
    scale = 10**precision
    quantity = math.floor(allocation / (price * (1+fee_rate)) * scale)/scale
    cost = quantity * price
    if quantity<=0 or cost*(1+fee_rate)>allocation + 1e-8:
        return None
    return price, quantity, cost, cost*fee_rate
