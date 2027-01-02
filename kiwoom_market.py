"""Kiwoom REST market data only. No account routes, no orders or persisted tokens."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import zlib
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from broker_adapters import KiwoomBrokerAdapter

KST = ZoneInfo("Asia/Seoul")
NY = ZoneInfo("America/New_York")
LOG = logging.getLogger(__name__)
ROUTES = {
    "ka10099": "dostk/stkinfo", "ka10095": "dostk/stkinfo",
    "ka10064": "dostk/chart", "ka10059": "dostk/stkinfo", "ka10081": "dostk/chart", "ka20006": "dostk/chart",
    "usa10099": "us/stkinfo", "usa20590": "us/mrkcond",
    "usa20101": "us/mrkcond", "usa20150": "us/mrkcond",
}
CACHE = Path(__file__).resolve().parent / "data" / "quotes" / "market.sqlite3"


class QuoteError(RuntimeError):
    pass


def number(value, signed=False):
    try:
        n = float(str(value).strip().replace(",", ""))
    except ValueError:
        raise QuoteError("시세 숫자 누락") from None
    if not math.isfinite(n):
        raise QuoteError("잘못된 시세 숫자")
    return n if signed else abs(n)


def bar_frame(rows, volume, scale=1):
    out = []
    for row in rows:
        day = datetime.strptime(row["dt"], "%Y%m%d")
        o, h, l, c = [number(row[k])/scale for k in ("open_pric","high_pric","low_pric","cur_prc")]
        v = number(row[volume])
        if 0 < l <= h and o > 0 and c > 0 and v > 0:
            # Kiwoom US usa20590 may report regular-session high/low slightly inside the official MOC closing print.
            # Normalize tiny closing-auction prints (<= 1.5% beyond intraday H/L) while rejecting corrupted bars.
            hi_cand = max(o, c)
            lo_cand = min(o, c)
            if hi_cand > h and (hi_cand - h) / h <= 0.015:
                h = hi_cand
            if lo_cand < l and (l - lo_cand) / l <= 0.015:
                l = lo_cand
        if not (0 < l <= min(o,c) <= max(o,c) <= h and v > 0):
            continue
        out.append((day,o,h,l,c,v))
    if not out:
        raise QuoteError("유효한 일봉 없음")
    df = pd.DataFrame(out,columns=["date","open","high","low","close","volume"])
    return df.drop_duplicates("date").set_index("date").sort_index()


def fresh_time(day, clock, now, start, end, max_age):
    stamp = datetime.strptime(day+clock,"%Y%m%d%H%M%S").replace(tzinfo=now.tzinfo)
    if (now.weekday() >= 5 or now.date()!=stamp.date() or not start <= clock < end
            or not start <= now.strftime("%H%M%S") < end
            or not 0 <= now.timestamp()-stamp.timestamp() <= max_age):
        raise QuoteError("정규장 최신 체결 대기")
    return stamp.timestamp()


class Market:
    def __init__(self, path=CACHE):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._session = requests.Session()
        self._auth = KiwoomBrokerAdapter(session=self._session)
        if not self._auth.is_configured:
            raise QuoteError("키움 시세용 앱 키 설정 필요")
        self.prefix = "mock:" if self._auth.is_paper else "real:"
        self.path.parent.mkdir(exist_ok=True,parents=True)
        try:
            with closing(self._db()) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute("CREATE TABLE IF NOT EXISTS quotes (k TEXT PRIMARY KEY, stamp REAL, val BLOB)")
                db.execute("DELETE FROM quotes WHERE stamp<?",(time.time()-86400*14,))
        except sqlite3.Error as exc:
            raise QuoteError(f"키움 시세 캐시 초기화 실패({type(exc).__name__})") from None

    def _db(self):
        conn = sqlite3.connect(self.path,timeout=15,isolation_level=None)
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def cached(self,key,ttl):
        try:
            with closing(self._db()) as db:
                row = db.execute("SELECT stamp,val FROM quotes WHERE k=?",(self.prefix+key,)).fetchone()
        except sqlite3.Error as exc:
            LOG.warning("Kiwoom cache read skipped (%s)", type(exc).__name__)
            return None
        if row and 0 <= time.time()-row[0] < ttl:
            return json.loads(zlib.decompress(row[1]))
        return None

    def save(self,key,value):
        raw = zlib.compress(json.dumps(value,ensure_ascii=False,allow_nan=False).encode())
        try:
            with closing(self._db()) as db:
                db.execute("INSERT OR REPLACE INTO quotes VALUES(?,?,?)",(self.prefix+key,time.time(),raw))
        except sqlite3.Error as exc:
            LOG.warning("Kiwoom cache write skipped (%s)", type(exc).__name__)
        return value

    def _pace(self):
        # Reserve the next slot inside a sub-millisecond transaction, then sleep OUTSIDE SQLite lock.
        gap = 1.08 if self._auth.is_paper else .37
        wait = 0.0
        try:
            with closing(self._db()) as db:
                db.execute("BEGIN IMMEDIATE")
                now = time.time()
                row = db.execute("SELECT stamp FROM quotes WHERE k='pace'").fetchone()
                prev = float(row[0]) if (row and row[0] is not None) else 0.0
                next_slot = max(now, prev + gap)
                # Cap runaway slot drift if clock jumped
                if next_slot - now > gap * 4:
                    next_slot = now + gap
                db.execute("INSERT OR REPLACE INTO quotes VALUES('pace',?,NULL)",(next_slot,))
                db.commit()
                wait = max(0.0, next_slot - now)
        except sqlite3.Error as exc:
            raise QuoteError(f"키움 시세 페이서 잠금 지연({type(exc).__name__})") from None
        if wait > 0:
            time.sleep(wait)

    def _invalidate_auth_token(self) -> None:
        self._auth._access_token = None
        self._auth._token_expires_at = 0.0

    @staticmethod
    def _is_auth_expired_response(data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        code = str(data.get("return_code") or "").strip()
        msg = str(data.get("return_msg") or data.get("message") or "").lower()
        return code in {"401", "8005"} or any(k in msg for k in ("token", "토큰", "인증", "unauthorized", "expired"))

    def request(self,tr,body,cursor=""):
        url = self._auth.base_url+"/api/"+ROUTES[tr]
        with self._lock:
            for attempt in range(2):
                try:
                    headers = self._auth._headers(tr)
                    if cursor:
                        headers.update({"cont-yn":"Y","next-key":cursor})
                    self._pace()
                    r = self._session.post(url,headers=headers,json=body,timeout=(3,9),allow_redirects=False)
                    if r.status_code == 401 and not attempt:
                        LOG.warning("키움 %s HTTP 401 — OAuth 토큰 폐기 후 1회 재인증", tr)
                        self._invalidate_auth_token()
                        continue
                    if r.status_code in (429,502,503,504) and not attempt:
                        time.sleep(1.2)
                        continue
                    if r.status_code != 200:
                        raise QuoteError(f"키움 {tr} HTTP {r.status_code}")
                    data = r.json()
                except QuoteError:
                    raise
                except (requests.Timeout, requests.ConnectionError):
                    if not attempt:
                        time.sleep(0.6)
                        continue
                    raise QuoteError(f"키움 {tr} 인증 또는 연결 실패") from None
                except (requests.RequestException,RuntimeError,ValueError,sqlite3.Error):
                    raise QuoteError(f"키움 {tr} 인증 또는 연결 실패") from None
                if str(data.get("return_code")) != "0":
                    if not attempt and self._is_auth_expired_response(data):
                        LOG.warning("키움 %s 토큰 만료 응답 — OAuth 토큰 재발급 후 1회 재시도", tr)
                        self._invalidate_auth_token()
                        continue
                    raise QuoteError(f"키움 {tr} 응답 오류")
                return data,r.headers.get("next-key","") if r.headers.get("cont-yn")=="Y" else ""

    def series(self,tr,body,field,limit=1):
        cursor = ""
        rows = []
        for _ in range(limit):
            data,nxt = self.request(tr,body,cursor)
            batch = data.get(field)
            if not isinstance(batch,list) or (not batch and not rows):
                raise QuoteError(f"키움 {tr} 빈 응답")
            rows.extend(batch)
            if not batch or not nxt or cursor==nxt:
                break
            cursor = nxt
        return rows

    def exchange(self,ticker):
        code = ticker.upper()
        if not re.fullmatch(r"[A-Z0-9.\-]{1,16}",code):
            raise QuoteError("미국 종목코드 확인 필요")
        today = datetime.now(NY).date()
        with self._lock:
            if getattr(self,"_map_day",None)!=today:
                key = "exchanges:"+str(today)
                mapping = self.cached(key,86400)
                if not mapping:
                    rows = self.series("usa10099",{"stex_tp":"%"},"list",10)
                    mapping = {r["stk_cd"]:r["stex_tp"] for r in rows if r["stex_tp"] in {"ND","NY","NA"}}
                    self.save(key,mapping)
                self._exchanges,self._map_day = mapping,today
        if code not in self._exchanges:
            raise QuoteError(f"미국 거래소 코드 미확인 {code}")
        return dict(stk_cd=code,stex_tp=self._exchanges[code])

    def us_daily(self,ticker,period="6mo"):
        now = datetime.now(NY)
        end = (now - timedelta(days=int(now.strftime("%H%M")<"1615"))).strftime("%Y%m%d")
        count = {"1mo":24,"3mo":66,"6mo":130,"1y":255,"2y":510,"5y":1260}.get(period,260)
        key = f"us:{ticker}"
        prior = self.cached(key,86400*12) or {}
        rows = prior.get("rows",[])
        if prior.get("end")!=end or len(rows)<count and not prior.get("complete"):
            body = dict(self.exchange(ticker),base_dt=end)
            cursor = ""
            dates = {r["dt"] for r in rows}
            new = []
            for _ in range(count//20+4):
                d,nxt = self.request("usa20590",body,cursor)
                batch = d.get("result_list") or []
                if not batch and not new:
                    raise QuoteError(f"{ticker} 키움 일봉 없음")
                new.extend(r for r in batch if r['dt']<=end)
                if len(new)>=count or not nxt or not batch:
                    break
                if len(rows)>=count and any(r["dt"] in dates for r in new):
                    break
                if nxt==cursor:
                    raise QuoteError("미국 일봉 연속조회 오류")
                cursor = nxt
            if not new:
                raise QuoteError("미국 확정 일봉 없음")
            if any(r["dt"] in dates for r in new):
                new.extend(rows)
            merged = {row["dt"]:row for row in reversed(new)}
            rows = [merged[k] for k in sorted(merged,reverse=True)[:1300]]
            frame = bar_frame(rows,"acc_trde_qty")
            if frame.index[-1].strftime("%Y%m%d")!=rows[0]["dt"]:
                raise QuoteError(f"{ticker} 미국 최근 봉 검증 실패")
            self.save(key,dict(end=end,rows=rows,complete=not nxt))
        return bar_frame(rows[:count],"acc_trde_qty")

    def us_snapshot(self,ticker):
        body = self.exchange(ticker)
        d,_ = self.request("usa20101",body)
        if d.get("stk_cd")!=ticker or d.get("stex_tp")!=body["stex_tp"] or number(d["cur_prc"])<=0:
            raise QuoteError("미국 가격 확인 실패")
        return d

    def us_intraday(self,ticker):
        book = self.us_snapshot(ticker)
        ts = fresh_time(book["dt"],book["bid_tm"].replace(":","")[:4]+"00",datetime.now(NY),"093000","160000",180)
        return dict(open=number(book["open_pric"]),high=number(book["high_pric"]),
                    low=number(book["low_pric"]),close=number(book["cur_prc"]),
                    volume=number(book["trde_qty"]),timestamp=ts)

    def us_quote(self,ticker):
        book = self.us_snapshot(ticker)
        trades = self.series("usa20150",self.exchange(ticker),"result_list")
        now = datetime.now(NY)
        if not trades:
            raise QuoteError("미국 체결 대기")
        last = trades[0]
        ts = fresh_time(book["dt"],last["cntr_tm"],now,"093000","160000",180)
        # Trade feed supplies time only. Require a same-day, recent, dated quote too.
        clock = book["bid_tm"].replace(":","")[:4]+"00"
        fresh_time(book["dt"],clock,now,"093000","160000",180)
        px = number(last["cur_prc"])
        if not px or not number(book["trde_qty"]) or abs(px/number(book["cur_prc"])-1)>.01:
            raise QuoteError("미국 체결가 재확인 필요")
        depth = sum(number(t["trde_qty"]) for t in trades
                    if t["cntr_tm"][:4]==last["cntr_tm"][:4])*.02
        return dict(open=px,high=px,low=px,close=px,timestamp=ts,depth=depth,source="KIWOOM")


    def kr_snapshots(self,codes):
        if not codes or len(codes)>95 or any(not re.fullmatch("[0-9A-Z]{6}",c) for c in codes):
            raise QuoteError("한국 종목코드 확인 필요")
        rows = self.series("ka10095",{"stk_cd":"|".join(codes)},"atn_stk_infr")
        return {r["stk_cd"]:r for r in rows if r["stk_cd"] in codes}

    def provisional_flow(self,code,now):
        # TR ka10064 contains time but no date. Keep it out of the finalized daily-flow fields.
        rows = self.series("ka10064",dict(mrkt_tp="000",amt_qty_tp="1",trde_tp="0",stk_cd=code),
                           "opmr_invsr_trde_chart")
        valid = []
        for row in rows:
            try:
                stamp = fresh_time(now.strftime("%Y%m%d"),row["tm"],now,"090000","153000",300)
                valid.append((stamp,number(row["frgnr_invsr"],True),number(row["orgn"],True)))
            except (KeyError,ValueError,QuoteError):
                continue
        if valid:
            stamp,f,i = max(valid,key=lambda r:r[0])
            return dict(as_of=datetime.fromtimestamp(stamp,KST).strftime("%H:%M:%S"),
                        foreign=f,institution=i,status="잠정 · 날짜 미제공")
        return None

    def kr_quote(self,code):
        r = self.kr_snapshots([code])[code]
        ts = fresh_time(r["dt"],r["cntr_tm"],datetime.now(KST),"090000","153000",90)
        price,vol = number(r["cur_prc"]),number(r["trde_qty"])
        if not price or not vol:
            raise QuoteError("한국 거래 미확인")
        return dict(close=price,volume=vol,depth=vol*.0005,timestamp=ts,source="KIWOOM")

    def index(self,code="001",end=None):
        now = datetime.now(KST)
        end = end or now.strftime("%Y%m%d")
        rows = self.cached("index:"+code+end,120)
        if not rows:
            rows = self.series("ka20006",dict(inds_cd=code,base_dt=end),"inds_dt_pole_qry")
            self.save("index:"+code+end,rows)
        return bar_frame(rows,"trde_qty",100).loc[:end]

    def get_nearest_business_day_in_a_week(self):
        now = datetime.now(KST)
        end = (now-timedelta(days=int(now.hour<16))).strftime("%Y%m%d")
        return self.index(end=end).index[-1].strftime("%Y%m%d")

    def kr_daily(self,code,day,live=False):
        if not re.fullmatch("[0-9A-Z]{6}",code):
            raise QuoteError("한국 종목코드 확인 필요")
        key = ("preview:" if live else "bars:")+day+code
        rows = self.cached(key,45 if live else 86400*6)
        if not rows:
            rows = self.series("ka10081",dict(stk_cd=code,base_dt=day,upd_stkpc_tp="1"),"stk_dt_pole_chart_qry")
            if not live and rows[0]["dt"]!=day:
                raise QuoteError(f"{code} 키움 기준일 일봉 누락")
            self.save(key,rows)
        df = bar_frame(rows,"trde_qty").loc[:day]
        if df.empty or (not live and df.index[-1].strftime("%Y%m%d")!=day):
            raise QuoteError(f"{code} 일봉 기준일 불일치")
        return df

    def kr_flow(self,code,day,dates):
        key = "flow:"+day+code
        by_day = self.cached(key,86400*6)
        if not by_day:
            rows = self.series("ka10059",dict(stk_cd=code,dt=day,amt_qty_tp="1",
                               trde_tp="0",unit_tp="1"),"stk_invsr_orgn")
            # Amount mode is in millions of KRW. Preserve negative net purchases.
            by_day = {r["dt"]:[number(r[k],True)*1_000_000 for k in ("frgnr_invsr","orgn")]
                      for r in rows if all(r.get(k) not in ("",None)
                                          for k in ("frgnr_invsr","orgn"))}
            if day in by_day:
                self.save(key,by_day)
        if not dates or not all(d in by_day for d in dates):
            raise QuoteError(f"{code} 수급 집계일 누락")
        return tuple(sum(by_day[d][i] for d in dates) for i in (0,1))

    def market_table(self,day,saved_only=False):
        key = "table:"+day
        rows = self.cached(key,86400*7)
        if rows:
            return pd.DataFrame(rows).set_index("code")
        if saved_only:
            raise QuoteError("키움 시장 마감 자료 대기")
        rows = []
        for m in ("0","10"):
            universe = self.series("ka10099",dict(mrkt_tp=m),"list",10)
            names = {r["code"]:r for r in universe if r["marketCode"]==m and re.fullmatch(r"[0-9A-Z]{6}",r["code"])}
            codes = sorted(names)
            if not codes:
                raise QuoteError("키움 시장 종목 목록 누락")
            n = len(rows)
            for i in range(0,len(codes),95):
                quotes = self.kr_snapshots(codes[i:i+95])
                for code,r in quotes.items():
                    if r.get("dt")!=day:
                        continue
                    u = names[code]
                    rows.append({"code":code,"종목명":u["name"],"업종명":u["upName"] or "기타",
                                 "시장":"KOSPI" if m=="0" else "KOSDAQ",
                                 "시가총액":number(r.get("mac") or 0)*100_000_000,
                                 "거래대금":number(r.get("trde_prica") or 0)*1_000_000,
                                 "등락률":number(r.get("flu_rt") or 0,True)})
                if i==0 and len(rows)==n:
                    raise QuoteError(f"{day} 키움 마감 스냅샷 없음. 최근 확정일을 선택하세요.")
            LOG.info("Kiwoom %s %s snapshot %d/%d",day,m,len(rows)-n,len(codes))
            if len(rows)-n < len(codes)*.95:
                raise QuoteError("키움 시장 자료 불완전")
        self.save(key,rows)
        return pd.DataFrame(rows).set_index("code")

    def screened(self,day,cfg):
        table = self.market_table(day)
        liquid = table[(table["시가총액"]>=cfg.min_market_cap)&(table["거래대금"]>=cfg.min_trade_value)]
        dates = self.index(end=day).tail(cfg.supply_days).index.strftime("%Y%m%d").tolist()
        if len(dates)!=cfg.supply_days or dates[-1]!=day:
            raise QuoteError("키움 수급 기준일 불일치")
        both = {}
        missing = []
        for code in liquid.index:
            try:
                f,i = self.kr_flow(code,day,dates)
                if f>0 and i>0:
                    both[code]=(liquid.at[code,"종목명"],f,i)
            except QuoteError as exc:
                if "수급 집계일 누락" not in str(exc):
                    raise
                missing.append(code)
        LOG.info("Kiwoom %s universe=%d liquid=%d double_net_buy=%d missing=%s",
                 day,len(table),len(liquid),len(both),missing[:20])
        if liquid.shape[0] and len(missing)==len(liquid):
            raise QuoteError("수급 자료 누락으로 스캔 중지")
        return dict(sorted(both.items(),key=lambda item:-sum(item[1][1:])))


_instance = None
_guard = threading.Lock()


def market():
    global _instance
    with _guard:
        if _instance is None:
            _instance = Market()
        return _instance

