"""Independent paper-only controls. Never imports a brokerage or sends an order."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import logging
import math
import os
import sqlite3
import time

DATA = Path(__file__).resolve().parent / "data"
LAB = DATA / "swing_lab"
HORIZONS = {"KRX": (3, 5, 10), "US": (3, 5, 10), "UPBIT": (3, 5, 10)}
WEIGHT = {"KRX": .40, "US": .50, "UPBIT": .10}
FILES = {"KRX":"minhobot_paper.json","US":"us_paper.json","UPBIT":"upbit_paper.json"}
# Buy fee, sell fee + tax, estimated one-way execution friction for paper fills.
COST = {"KRX": (.00015,.00195,.0007), "US": (.0007,.0007,.0005), "UPBIT": (.0005,.0005,.001)}
STYLES = {"breakout":"돌파", "pullback":"눌림목", "range":"평균회귀", "weak":"축소",
          "crash":"진입 중지", "unknown":"데이터 대기"}
LOG = logging.getLogger(__name__)


def session_day(market, now=None):
    tz = ZoneInfo("America/New_York" if market == "US" else "Asia/Seoul")
    wall = now.astimezone(tz) if now else datetime.now(tz)
    if market == "UPBIT":
        wall -= timedelta(hours=9)
    return wall.date()


def paper_only():
    if any(os.getenv(key,"false").strip().lower() != "false" for key in ("LIVE_TRADING","TRADING_KILL_SWITCH")):
        raise RuntimeError("모의투자 전용 작업 중지")


def regime(frame):
    if frame is None or len(frame) < 50:
        return "unknown"
    x = frame["close"].astype(float).tail(50)
    if not all(math.isfinite(v) and v>0 for v in x):
        return "unknown"
    p = x.iloc[-1]
    if p/x.iloc[-2] < .96 or p/x.iloc[-6] < .92:
        return "crash"
    if p < x.mean()*.98 and p < x.tail(20).mean():
        return "weak"
    if p > x.tail(20).mean() > x.mean():
        return "breakout" if p/x.iloc[-21] > 1.05 else "pullback"
    return "range"


def preference(frame, state):
    if frame is None or len(frame)<21:
        return -1
    x = frame["close"].tail(21)
    p = x.iloc[-1]
    avg = x.tail(20).mean()
    if state == "breakout":
        return float(p/x.iloc[:-1].max())
    if state == "pullback":
        return float(-abs(p/avg-1))
    if state == "range":
        return float((p>x.iloc[-2]) + avg/p)
    return float(p/x.iloc[-21])


def rank(candidates, frames, state, col="ticker"):
    if candidates.empty or state in {"crash","unknown"}:
        return candidates.head(0)
    df = candidates.copy()
    df["_style"] = [preference(frames.get(str(t).zfill(6) if col=="티커" else t),state) for t in df[col]]
    # Keep the original scanner's eligibility tests. Size non-preferred setups down.
    def size(ticker):
        frame=frames.get(str(ticker).zfill(6) if col=="티커" else ticker)
        if frame is None or len(frame)<21:
            return 0.
        x=frame["close"].tail(21)
        price=float(x.iloc[-1])
        avg=float(x.tail(20).mean())
        bounce=price>x.iloc[-2]
        if state=="breakout":
            return 1. if price>=x.iloc[:-1].max()*.99 else .5
        if state=="pullback":
            return 1. if bounce and abs(price/avg-1)<.035 else .5
        if state=="range":
            return 1. if bounce and price<=avg else .35
        return 1. if bounce else 0.
    df["_risk_scale"] = df[col].map(size)
    return df[df["_risk_scale"]>0].sort_values(["_risk_scale","_style"],ascending=False,kind="stable")


def equity(account):
    return float(account["cash"]) + sum(p["current_price"]*p["shares"] for p in account["holdings"].values())


def drawdown(account):
    peak = float(account["initial_capital"])
    worst = 0.
    for row in account["history"] + [{"equity":equity(account)}]:
        val = float(row["equity"])
        peak = max(peak,val)
        if peak>0:
            worst = max(worst,1-val/peak)
    return peak,max(worst,account.get("max_drawdown",0))


def mark(account):
    peak,worst = drawdown(account)
    account["equity_peak"] = max(account.get("equity_peak",0),peak)
    account["max_drawdown"] = max(worst,1-equity(account)/account["equity_peak"])


def allowance(account, market, day, ticker, price, stop, slot, state, group=""):
    """Weights use independent normalized sleeves, never combine USD with KRW."""
    paper_only()
    if state not in STYLES or state in {"crash","unknown"} or not 0 < stop < price:
        return 0
    rows = account.get("trade_logs",[])
    if any(r["ticker"]==ticker and r.get("trade_date")==day for r in rows):
        return 0
    positions = list(account["holdings"].values())
    if group and sum((p.get("risk_group") or group_for(market,p.get("ticker",""),{}))==group for p in positions) >= 2:
        return 0
    nav = equity(account)
    peak = max(account.get("equity_peak",0),drawdown(account)[0])
    prior = next((r["equity"] for r in reversed(account["history"]) if r["date"]<day),account["initial_capital"])
    if account.get("risk_halt_day")==day:
        return 0
    if not math.isfinite(nav) or nav <= max(.98*prior,.9*peak):
        account["risk_halt_day"] = day
        return 0
    # 10% cash reserve, <= 1% risk per entry, <= 4% risk to stops in one market.
    buy,sell,slip = COST[market]
    risk = 1-stop/price+buy+sell+2*slip+.003
    used = sum(max(0,p["current_price"]-p["stop_price"]*(1-sell-slip))*p["shares"] for p in positions)
    scale = {"weak":.25, "range":.65}.get(state,1.)
    maximum = min(.20*nav,.01*nav/risk,(.04*nav-used)/risk)
    return max(0,min(slot,account["cash"]-.10*nav,scale*maximum))


def quote_fill(market, quote, side, slot=0):
    """No filling against zero volume. A thin quote may fill only a part of the requested buy."""
    if not quote or not 0 <= time.time()-quote.get("timestamp",0) <= (180 if market=="US" else 90):
        return None,0
    price = float(quote["close"])
    if not math.isfinite(price) or price <= 0:
        return None,0
    slip = COST[market][2]
    if side=="SELL":
        return price*(1-slip),0
    depth = quote.get("depth",0)
    if not math.isfinite(depth) or depth<=0 or quote.get("spread",0)>.003:
        return None,0
    return price*(1+slip),min(slot,price*depth)


def readiness(market, account):
    from strategy_feedback import completed_legs
    closed = {}
    for t in completed_legs(account):
        key = t.get("learning_id")
        entry = t.get("gpt_shadow") or {}
        if (not key or entry.get("status")!="ok" or not entry.get("approved")
                or (market=="UPBIT" and t.get("strategy")!="swing")):
            continue
        if t.get("realized_pnl") is None:
            continue
        closed[key] = closed.get(key,0)+float(t["realized_pnl"])
    n = len(closed)
    gains = sum(max(0,v) for v in closed.values())
    losses = sum(max(0,-v) for v in closed.values())
    pf = gains/losses if losses else None
    win = 100*sum(v>0 for v in closed.values())/n if n else None
    mean = (gains-losses)/n if n else None
    _,dd = drawdown(account)
    buys = [(t.get("trade_date"),t["ticker"]) for t in account.get("trade_logs",[]) if t["side"] in {"매수","BUY"} and (market!="UPBIT" or "스캘" not in str(t.get("reason","")))]
    dup = len(buys)-len(set(buys))
    hist = account["history"]
    days = 0
    if buys and hist:
        try:
            days = (datetime.strptime(hist[-1]["date"],"%Y%m%d")-datetime.strptime(buys[0][0],"%Y%m%d")).days
        except (TypeError,ValueError):
            pass
    ready = bool(n>=100 and days>=90 and win>=55 and pf and pf>=1.3 and mean>0 and dd<=.10 and not dup)
    return dict(n=n,win=win,pf=pf,mean=mean,dd=100*dd,days=days,dup=dup,paper_criteria=ready,sync="미검증")


_INITIALIZED_DBS: set[str] = set()


@contextmanager
def db():
    LAB.mkdir(mode=0o700,parents=True,exist_ok=True)
    db_file = LAB/"paper.sqlite3"
    conn = sqlite3.connect(db_file,timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        key = str(db_file.resolve())
        if key not in _INITIALIZED_DBS:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                conn.executescript("""
                CREATE TABLE IF NOT EXISTS votes(
                  id INTEGER PRIMARY KEY, market TEXT, day TEXT, ticker TEXT, action TEXT,
                  stamp TEXT, state TEXT, result TEXT, score INTEGER, price REAL, stop REAL, target REAL,
                  models TEXT, reason TEXT, UNIQUE(market,stamp,ticker,action));
                CREATE INDEX IF NOT EXISTS vote_days ON votes(market,day);
                CREATE TABLE IF NOT EXISTS outcomes(
                  vote INTEGER, horizon INTEGER, net REAL, label TEXT, available_at TEXT,
                  PRIMARY KEY(vote,horizon));
                CREATE TABLE IF NOT EXISTS reviews(
                  market TEXT, day TEXT, status TEXT, note TEXT, PRIMARY KEY(market,day));
                """)
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(outcomes)").fetchall()}
                if "available_at" not in cols:
                    conn.execute("ALTER TABLE outcomes ADD COLUMN available_at TEXT")
            _INITIALIZED_DBS.add(key)
        with conn:
            yield conn
    finally:
        conn.close()


def archive(market, account, day=None, *, import_old=False):
    """Persist recent account decisions idempotently, outside of the execution critical path."""
    try:
        with db() as c:
            for row in account.get("ai_decisions",[]):
                ts = row.get("timestamp")
                if not ts:
                    continue
                if not row.get("lab_day"):
                    if not import_old:
                        continue
                    wall = datetime.fromisoformat(ts)
                    row = dict(row,lab_day=session_day(market,wall).strftime("%Y%m%d"),regime="legacy")
                    if market=="UPBIT":
                        row["action"]="LEGACY"
                v = row.get("gpt_shadow") or {}
                status = v.get("status","unavailable")
                result = "unavailable"
                if status=="ok":
                    result = "approve" if row.get("approved") else ("no_fill" if "미체결" in row["reason"] else "reject")
                c.execute("""INSERT OR IGNORE INTO votes(market,day,ticker,action,stamp,state,result,score,
                         price,stop,target,models,reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                          (market,row["lab_day"],row["ticker"],row["action"],ts,row.get("regime","unknown"),
                           result,row.get("score"),row.get("entry_price"),row.get("stop_price"),row.get("target_price"),
                           json.dumps(v.get("trial",{})),str(row.get("reason",""))[:350]))
    except Exception:
        LOG.exception("모의 판정 보관 지연")
        if import_old:
            raise


def annotate(account,day,state,price):
    row = account["ai_decisions"][-1]
    row.update(lab_day=day,regime=state)
    row.setdefault("entry_price",price)
    account["ai_decisions"] = account["ai_decisions"][-100:]

def group_for(market,ticker,row):
    if market=="UPBIT":
        return "major" if ticker in ("KRW-BTC","KRW-ETH") else "alt"
    if market=="KRX":
        from kr_fast_scanner import KR_LEADER_UNIVERSE
        return next((r[3] for r in KR_LEADER_UNIVERSE if r[0]==ticker),str(row.get("섹터","기타")))
    for basket in ("NVDA AMD AVGO MU QCOM", "MSFT CRM ADBE ORCL PLTR CRWD PANW",
                   "BAC JPM V MA","LLY JNJ UNH","AMZN HD COST WMT","META GOOGL NFLX"):
        if ticker in basket.split():
            return basket.split()[0]
    return ticker

def archive_scan(market,ticker,metrics,result):
    if result.get("cached"):
        return
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    row = dict(timestamp=now.isoformat(),lab_day=session_day(market,now).strftime("%Y%m%d"),
               action="SCAN",ticker=ticker,regime="screen",gpt_shadow=result,
               approved=result.get("approved") is True and (result.get("score") or 0)>=65,
               score=result.get("score"),reason=result.get("reason",""),entry_price=metrics.get("price"),
               stop_price=metrics.get("stop"),target_price=metrics.get("target"))
    archive(market,{"ai_decisions":[row]})


def completed_context(market, as_of=None):
    """Report sufficiently populated, maturity-verified hypothetical cells separately from filled P&L.

    Rows lacking available_at (legacy/unverified) or maturing on/after as_of are excluded
    (treated as '미확인') so future outcomes can never leak into Astra prompts.
    """
    if not (LAB/"paper.sqlite3").is_file():
        return {}
    cutoff = str(as_of or session_day(market).strftime("%Y%m%d"))
    with db() as c:
        rows = c.execute("""SELECT state,result,COUNT(*) AS n,round(avg(net),2) AS avg_net_pct FROM votes v
            JOIN outcomes o ON v.id=o.vote WHERE v.market=? AND action='BUY' AND net IS NOT NULL
            AND o.available_at IS NOT NULL AND o.available_at < ?
            AND horizon=? AND state!='legacy' GROUP BY state,result HAVING COUNT(*)>=10 ORDER BY n DESC LIMIT 6""",
            (market,cutoff,HORIZONS[market][1])).fetchall()
        missing_n = c.execute("""SELECT COUNT(*) FROM votes v JOIN outcomes o ON v.id=o.vote
            WHERE v.market=? AND action='BUY' AND horizon=? AND (o.available_at IS NULL OR o.available_at='')""",
            (market,HORIZONS[market][1])).fetchone()[0]
    out = {}
    if rows:
        out["hypothetical_next_open_only"] = [dict(r) for r in rows]
    elif missing_n:
        out["hypothetical_next_open_status"] = "미확인"
    return out


def experience(market, day, ticker, state, price, stop, target):
    """Find mature comparable cases strictly requiring outcome maturity available_at < day."""
    if not (LAB/"paper.sqlite3").is_file() or not 0 < stop < price < target:
        return {}
    risk = (price-stop)/price
    reward_risk = (target-price)/(price-stop)
    with db() as c:
        rows = c.execute("""SELECT v.day,v.ticker,v.result,v.score,v.price,v.stop,v.target,o.net,o.available_at
            FROM votes v JOIN outcomes o ON o.vote=v.id
            WHERE v.market=? AND v.day<? AND o.available_at IS NOT NULL AND o.available_at < ?
            AND v.action='BUY' AND v.state=?
            AND v.result IN ('approve','reject') AND o.horizon=5 AND o.net IS NOT NULL
            AND v.price>v.stop AND v.target>v.price
            ORDER BY v.day DESC,v.id DESC LIMIT 500""",(market,day,day,state)).fetchall()
    groups = {}
    seen = set()
    for row in rows:
        key = (row["day"],row["ticker"])
        if key in seen:
            continue
        seen.add(key)
        case_risk = (row["price"]-row["stop"])/row["price"]
        case_rr = (row["target"]-row["price"])/(row["price"]-row["stop"])
        distance = abs(case_risk-risk)/.025+abs(case_rr-reward_risk)/.65
        if distance>1.5:
            continue
        group = ("approved" if row["result"]=="approve" else "rejected") + ("_gain" if row["net"]>0 else "_loss")
        groups.setdefault(group,[]).append((distance,round(row["net"],2)))
    if len(groups)<4 or sum(map(len,groups.values()))<20 or min(map(len,groups.values()))<2:
        return {}
    return {"sessions":5,"kind":"simulated_next_open_net_pct",
            "groups":{k:{"n":len(rows),"examples":[n for _,n in sorted(rows)[:2]]} for k,rows in groups.items()}}
