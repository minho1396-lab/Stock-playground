"""Offline verification of the transition from paper positions to an independent book.
No credentials, trading adapters, network, or live order routing.
"""
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path

MARKETS = {"KRX": "KRW", "US": "USD", "UPBIT": "KRW"}
TERMINAL = {"FILLED", "CANCELLED", "REJECTED"}
TRANSITIONS = {
    "RESERVED": {"UNKNOWN", "OPEN", "PARTIAL", *TERMINAL},
    "UNKNOWN": {"OPEN", "PARTIAL", *TERMINAL},
    "OPEN": {"UNKNOWN", "PARTIAL", "CANCELLED", "FILLED", "REJECTED"},
    "PARTIAL": {"UNKNOWN", "PARTIAL", "CANCELLED", "FILLED"},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def amount(raw):
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        raise ValueError("invalid amount") from None
    require(value.is_finite() and value >= 0, "invalid amount")
    return value


def check_symbol(market, symbol):
    masks = {"KRX": r"[0-9A-Z]{6}", "US": r"[A-Z][A-Z0-9.\-]{0,14}", "UPBIT": r"KRW-[A-Z0-9]{1,16}"}
    require(market in masks and re.fullmatch(masks[market],symbol), "market / symbol mismatch")


def reconcile(snapshot, expected, now):
    """Trusted future read-only connector must normalize completed and pending orders first."""
    market = expected["market"]
    require(market in MARKETS and snapshot["market"] == market, "wrong market")
    require(snapshot["currency"] == MARKETS[market], "wrong currency")
    require(snapshot["account_ref"] and snapshot["account_ref"] == expected["account_ref"], "wrong account")
    require(snapshot["complete"] is True and 0 <= now-snapshot["timestamp"] <= 30, "stale/incomplete")
    require(snapshot["open_orders"] == [] and snapshot["pending_settlement"] == [], "unresolved orders")
    require(amount(snapshot["available"]) == amount(expected["available"]), "cash mismatch")
    rows = snapshot["positions"]
    require(len(rows)==len({r["symbol"] for r in rows}), "ambiguous holdings")
    actual = {}
    for r in rows:
        check_symbol(market,r["symbol"])
        qty = amount(r["held"])
        require(amount(r["sellable"])<=qty, "unexpected sellable quantity")
        require(market=="UPBIT" or qty==int(qty),"fractional stock")
        actual[r["symbol"]] = (qty,amount(r["sellable"]))
    require(actual=={t:(amount(v["held"]),amount(v["sellable"])) for t,v in expected["positions"].items()},
            "position mismatch")
    return actual


class PaperOrders:
    """SQLite state for simulated intents. Unknown receipt always needs reconciliation."""
    def __init__(self, path):
        self.path=Path(path)
        self.path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS intents(
                id TEXT PRIMARY KEY, market TEXT, ticker TEXT, side TEXT, qty TEXT,
                state TEXT, broker_id TEXT, filled TEXT, value TEXT, fees TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS one_active ON intents(market,ticker)
                WHERE state NOT IN ('FILLED','CANCELLED','REJECTED');
            CREATE UNIQUE INDEX IF NOT EXISTS one_receipt ON intents(market,broker_id);
            CREATE TABLE IF NOT EXISTS events(id TEXT, event TEXT, payload TEXT, PRIMARY KEY(id,event));
            """)
        if os.name=="posix":
            self.path.chmod(0o600)

    def connect(self):
        db=sqlite3.connect(self.path,timeout=5,isolation_level="IMMEDIATE")
        db.row_factory=sqlite3.Row
        return db

    def reserve(self,market,ticker,side,qty,signal,cap,price,*,approved,now,stamp,
                sellable=0,available=0,fee_rate=0,session_open=False):
        require(approved is True and session_open is True,"review/session blocked")
        require(0<=now-stamp<=10 and side in {"BUY","SELL"} and signal,"invalid intent")
        check_symbol(market,ticker)
        size,px=amount(qty),amount(price)
        require(size>0 and px>0 and (market=="UPBIT" or size==int(size)),"quantity/price")
        cost=size*px*(1+amount(fee_rate))
        if side=="BUY":
            require(cost<=min(amount(cap),amount(available)), "insufficient funds or cap")
        else:
            require(size<=amount(sellable),"oversell")
        if market=="UPBIT":
            require(size*px>=5000 and size.as_tuple().exponent>=-8,"coin minimum/precision")
        uid=hashlib.sha256(json.dumps([market,ticker,side,signal]).encode()).hexdigest()
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if side=="BUY":
                busy=db.execute("SELECT 1 FROM intents WHERE side='BUY' AND market=? AND state NOT IN ('FILLED','CANCELLED','REJECTED')",
                                (market,)).fetchone()
                require(not busy,"pending cash reservation")
            db.execute("INSERT INTO intents VALUES(?,?,?,?,?,'RESERVED',NULL,'0','0','0')",
                       (uid,market,ticker,side,str(size)))
        return uid

    def event(self,uid,event,state,filled,value,fees,receipt=None):
        """Cumulative quantities in asset units and cash values in native currency."""
        q,v,f=map(amount,(filled,value,fees))
        require(event and (receipt is None or re.fullmatch(r"[A-Za-z0-9_-]{1,80}",receipt)),"invalid event")
        payload=json.dumps([state,str(q),str(v),str(f),receipt])
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT payload FROM events WHERE id=? AND event=?",(uid,event)).fetchone()
            if old:
                require(old[0]==payload,"conflicting event")
                return False
            row=db.execute("SELECT * FROM intents WHERE id=?",(uid,)).fetchone()
            require(row and state in TRANSITIONS.get(row["state"],set()),"invalid transition")
            size=amount(row["qty"])
            require(row["broker_id"] in (None,receipt) or receipt is None,"receipt mismatch")
            require(receipt or row["broker_id"] or state in {"UNKNOWN","REJECTED"},"missing receipt")
            require(amount(row["filled"])<=q<=size and v>=amount(row["value"]) and f>=amount(row["fees"]),"invalid cumulative fill")
            require((q==size)==(state=="FILLED") and (q>0)==(v>0),"fill mismatch")
            require(state!="PARTIAL" or 0<q<size,"invalid partial")
            require(state not in {"OPEN","REJECTED"} or q==0,"invalid unfilled state")
            require(row["market"]=="UPBIT" or q==int(q),"fractional stock fill")
            db.execute("INSERT INTO events VALUES(?,?,?)",(uid,event,payload))
            db.execute("UPDATE intents SET state=?,broker_id=coalesce(broker_id,?),filled=?,value=?,fees=? WHERE id=?",
                       (state,receipt,str(q),str(v),str(f),uid))
            return True

    def pending(self):
        with closing(self.connect()) as db:
            return [dict(r) for r in db.execute("SELECT * FROM intents WHERE state NOT IN ('FILLED','CANCELLED','REJECTED')")]


def readiness(accounts):
    """Report local prerequisites only. No account ID, secret, or activation capability."""
    rows=[]
    for key,label in (("KRX","한국주식"),("US","미국주식"),("UPBIT","업비트")):
        prefix="UPBIT" if key=="UPBIT" else "KIWOOM"
        configured=(os.getenv("UPBIT_ACCESS_KEY") and os.getenv("UPBIT_SECRET_KEY")) if key=="UPBIT" else (
            os.getenv("KIWOOM_APP_KEY") and (os.getenv("KIWOOM_APP_SECRET") or os.getenv("KIWOOM_SECRET_KEY")))
        account=accounts.get(key)
        rows.append({"시장":label,"시세":prefix,"모의 보유":len(account["holdings"]) if account and isinstance(account.get("holdings"),dict) else "조회 실패",
                     "키 설정": "있음" if configured else "미설정","잔고·미체결 대조":"미검증","주문 경로":"모의 전용"})
    return rows

