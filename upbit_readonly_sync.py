"""Upbit private account mirror. Reads only, never calls execution code."""
import hashlib
import json
import os
import sqlite3
import time
import uuid
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import jwt
import requests
from dotenv import dotenv_values

DIRECTORY = Path.home()/".local"/"state"/"minho-upbit-sync"
ALLOWED = {"accounts", "orders/open", "orders/closed"}
KEYS = ("UPBIT_ACCESS_KEY","UPBIT_SECRET_KEY")


def read(keys, path, **params):
    if path not in ALLOWED:
        raise ValueError("unsupported query")
    payload = {"access_key": keys[0], "nonce": str(uuid.uuid4())}
    if params:
        payload.update(query_hash=hashlib.sha512(urlencode(params).encode()).hexdigest(),
                       query_hash_alg="SHA512")
    token = jwt.encode(payload,keys[1],algorithm="HS512")
    response = requests.get("https://api.upbit.com/v1/"+path,params=params,
                            headers={"Authorization":"Bearer "+token},
                            timeout=(3,8),allow_redirects=False)
    if response.status_code!=200 or response.headers.get("next-key"):
        raise RuntimeError("read failed")
    rows=response.json()
    if not isinstance(rows,list) or (path!="accounts" and len(rows)>=100):
        raise ValueError("incomplete snapshot")
    return rows


def magnitude(value):
    n=Decimal(str(value))
    if not n.is_finite() or n<0:
        raise ValueError("invalid amount")
    return n


def sync(db,keys,fetch=read):
    def balances():
        rows=fetch(keys,"accounts")
        result={r["currency"]:(str(magnitude(r["balance"])),str(magnitude(r["locked"]))) for r in rows}
        if len(result)!=len(rows) or "KRW" not in result:
            raise ValueError("incomplete assets")
        return result

    start=time.time()
    before=balances()
    orders={}
    for path,state in [("orders/open","wait"),("orders/open","watch"),("orders/closed",None)]:
        rows=fetch(keys,path,limit=100,**({"state":state} if state else {}))
        for r in rows:
            key=r["uuid"]
            if (not key or key in orders or r["state"] not in ({state} if state else {"done","cancel"})
                    or r["side"] not in {"bid","ask"}):
                raise ValueError("inconsistent orders")
            orders[key]=dict(market=r["market"],state=r["state"],side=r["side"],
                             executed=str(magnitude(r["executed_volume"])),
                             fee=str(magnitude(r["paid_fee"])),created=r["created_at"])
    after=balances()
    if before!=after or time.time()-start>30:
        raise RuntimeError("snapshot changed during scan")
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS snapshot(id INTEGER PRIMARY KEY,checked REAL,assets TEXT,pending INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS exchange_orders(uid TEXT PRIMARY KEY,details TEXT)")
        db.execute("INSERT OR REPLACE INTO snapshot VALUES(1,?,?,?)",
                   (time.time(),json.dumps(after),sum(o["state"] in {"wait","watch"} for o in orders.values())))
        db.executemany("INSERT OR REPLACE INTO exchange_orders VALUES(?,?)",
                       [(key,json.dumps(value)) for key,value in orders.items()])


def main():
    os.umask(0o077)
    DIRECTORY.mkdir(mode=0o700,parents=True,exist_ok=True)
    config=dotenv_values(Path.home()/"Stock-playground"/".env")
    keys=tuple(config[k].strip() for k in KEYS)
    if not all(keys):
        raise RuntimeError("missing credentials")
    db=sqlite3.connect(DIRECTORY/"readonly.sqlite3")
    try:
        sync(db,keys)
    finally:
        db.close()


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("Upbit sync failed:",type(exc).__name__)
        raise SystemExit(1) from None

