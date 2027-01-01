"""Snapshot the paper receipts and public Upbit data. Stdlib only, with no exchange credentials."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from pathlib import Path
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler
from urllib.parse import urlencode
import json
import math
import os
import re
import time

KST = timezone(timedelta(hours=9))
MARKETS = ("KRX","US","UPBIT")
PUBLIC = "https://api.upbit.com/v1/"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def public(resource,**params):
    if resource not in ("ticker","candles/days"):
        raise ValueError("quotation endpoints only")
    opener=build_opener(ProxyHandler({}),NoRedirect())
    with opener.open(PUBLIC+resource+"?"+urlencode(params),timeout=5) as resp:
        return json.loads(resp.read(500000)),resp.headers.get("Remaining-Req","")[:55]


def safe_write(path,value):
    blob=json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True).encode()
    temp=path.with_suffix(".partial")
    with open(temp,"wb") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp,path)


def block(ts):
    return (ts-timedelta(hours=9)).date()


def coin_probe(symbols, fetch=public, clock=lambda:datetime.now(KST)):
    symbols=["KRW-BTC"]+sorted({s for s in symbols if re.fullmatch("KRW-[A-Z0-9]{1,15}",s)}-{"KRW-BTC"})[:5]
    response,limit=fetch("ticker",markets=",".join(symbols))
    now=clock()
    rows={v["market"]:v for v in response}
    result=dict(checked=now.isoformat(),quota=limit,quotes=[],daily={})
    for symbol in symbols:
        record=rows.get(symbol)
        if not record:
            result["quotes"].append(dict(ticker=symbol,status="missing"))
            continue
        try:
            at=datetime.fromtimestamp(record["trade_timestamp"]/1000,KST)
            price=float(record["trade_price"])
            age=(now-at).total_seconds()
            state="invalid" if not math.isfinite(price) or price<=0 or age< -5 else "fresh" if age<90 else "stale"
            result["quotes"].append(dict(ticker=symbol,status=state,at=at.isoformat(),age=round(age,1),
                                         price=price if state!="invalid" else None,volume=record.get("acc_trade_volume_24h")))
        except (KeyError,ValueError,TypeError,OverflowError,OSError):
            result["quotes"].append(dict(ticker=symbol,status="invalid"))
    # An independent reference candle; never overwrite the paper signal or balance.
    candles,quota=fetch("candles/days",market="KRW-BTC",count=3)
    days=[datetime.fromisoformat(c["candle_date_time_kst"]).replace(tzinfo=KST)
          for c in candles if c["market"]=="KRW-BTC"]
    verified=[d for d in days if d+timedelta(days=1)<=now and d.hour==9 and d.minute==0]
    last=max(verified) if verified else None
    result["daily"]=dict(session=block(now).isoformat(),last_closed=last.isoformat() if last else None,
                         current=bool(last and last.date()==block(now)-timedelta(days=1)),quota=quota)
    return result


def project(market,account,observed):
    book=account.get("session") or {}
    steps=[]
    if market=="KRX":
        a=book.get("selection") or {}
        stages=[("universe",a.get("total")),("bars",a.get("with_bars")),("eligible",a.get("eligible"))]
    elif market=="US":
        stages=[("universe",book.get("total")),("bars",book.get("frames")),("technical",book.get("technical"))]
    else:
        stages=[("bars",book.get("frames")),("quoted",book.get("candidates"))]
    for stage,n in stages:
        state="UNKNOWN" if type(n)!=int or n<0 else "OBSERVED"
        steps.append(dict(stage=stage,n=n if state=="OBSERVED" else None,state=state))
    result=[]
    for d in account.get("ai_decisions",[]):
        if d.get("action")!="BUY":
            continue
        symbol=d.get("ticker")
        ts=d.get("timestamp")
        if not symbol or not ts:
            continue
        model=d.get("gpt_shadow") or {}
        gem=d.get("gemini_advisory") or {}
        local_q=d.get("local_quant")
        inp_snap=d.get("input_snapshot")
        has_complete_trace = bool(
            d.get("decision_id")
            and isinstance(local_q, dict)
            and isinstance(inp_snap, dict)
        )
        code=model.get("status")
        state=("UNKNOWN" if not code or code in ("limit","invalid","unavailable","uncalled") else
               "ERROR" if code!="ok" else "PASS" if d.get("approved") is True else
               "HOLD" if d.get("approved") is False else "UNKNOWN")
        eid=d.get("decision_id") or sha256(json.dumps([market,symbol,ts,"BUY",d.get("model")]).encode()).hexdigest()
        # Preserve only real recorded fields. Legacy records without point-in-time traces stay None/False.
        stages=[dict(stage=level,state="UNKNOWN",code="NO_POINT_IN_TIME_RECORD",at=None)
                for level in ("universe","data","technical","risk")]
        if has_complete_trace:
            lq_status = local_q.get("status")
            lq_state = (
                "PASS" if (lq_status == "ok" and local_q.get("approved") is True)
                else "HOLD" if (lq_status == "ok" and local_q.get("approved") is False)
                else "UNKNOWN"
            )
            stages.append(dict(stage="local", state=lq_state, code=str(lq_status or "UNKNOWN"), at=ts))
        else:
            stages.append(dict(stage="local", state="UNKNOWN", code="NO_POINT_IN_TIME_RECORD", at=None))
        stages.append(dict(stage="astra",state=("PASS" if model.get("approved") is True else "HOLD") if code=="ok" and type(model.get("approved")) is bool else "UNKNOWN",code=code or "UNKNOWN",at=ts))
        stages.append(dict(stage="final",state=state,code="TRACEABLE_RECORD" if has_complete_trace else "LEDGER_ONLY",at=ts))

        # Populate completeness fields ONLY from real new traceable records (never estimate legacy records)
        gemini_used = (gem.get("status") == "ok") if has_complete_trace and isinstance(gem, dict) and gem.get("status") else None
        local_features = local_q if has_complete_trace else None
        strategy_version = d.get("strategy_version") if has_complete_trace else None
        prompt_version = d.get("prompt_version") if has_complete_trace else None
        eligible_training = bool(
            has_complete_trace
            and local_q.get("status") == "ok"
            and code == "ok"
            and isinstance(inp_snap.get("price"), (int, float))
            and isinstance(inp_snap.get("stop_price"), (int, float))
            and isinstance(inp_snap.get("target_price"), (int, float))
        )
        result.append(dict(id=eid,market=market,ticker=symbol,at=ts,first_seen=observed,
            stage="recorded_review",state=state,code=code or "UNKNOWN",stages=stages,
            snapshot={k:d.get(k) for k in ("decision_price","entry_price","stop_price","target_price","planned_rr","regime","score","reason","model")},
            astra={k:model.get(k) for k in ("status","model","reply","reason","approved","score","estimated_cost_usd","latency_ms")},
            gemini={k:gem.get(k) for k in ("status","model","note","reason")},
            gemini_used=gemini_used,local_features=local_features,strategy_version=strategy_version,
            prompt_version=prompt_version,eligible_training=eligible_training))
    return dict(market=market,checked=book.get("checked"),last_scan=book.get("last_scan"),steps=steps,
                note=str(book.get("scan_note") or book.get("scan_state") or "")[:180],
                judgments=result,coverage=dict(Counter(r["state"] for r in result)))


def observe(inputs,root,fetch=public,clock=lambda:datetime.now(KST)):
    now=clock()
    stamp=now.isoformat()
    result=dict(at=stamp,markets={})
    symbols={"KRW-BTC"}
    vault=root/"archive"
    vault.mkdir(parents=True,mode=0o700,exist_ok=True)
    for market in MARKETS:
        try:
            a=json.loads((inputs/market).read_text(encoding="utf-8"))
            item=project(market,a,stamp)
            checks=(a.get("session") or {}).get("buy_checks") or {}
            if market=="UPBIT":
                symbols={"KRW-BTC",*checks}
            folder=vault/market
            folder.mkdir(exist_ok=True,mode=0o700)
            events=item.pop("judgments")
            item["receipt_digest"]=sha256(json.dumps([e["id"] for e in events]).encode()).hexdigest()
            for event in events:
                path=folder/(event["id"]+".json")
                if not path.exists():
                    safe_write(path,event)
                else:
                    original=json.loads(path.read_bytes())
                    if dict(event,first_seen=original["first_seen"])!=original:
                        item["conflicts"]=item.get("conflicts",0)+1
            item["archived"]=sum(1 for _ in folder.glob("*.json"))
            result["markets"][market]=item
        except Exception as exc:
            result["markets"][market]=dict(error=type(exc).__name__)
    try:
        result["upbit"]=coin_probe(symbols,fetch,clock)
    except Exception as exc:
        result["upbit"]=dict(error=type(exc).__name__,checked=stamp)
    daily=vault/now.strftime("%Y%m%d")
    daily.mkdir(exist_ok=True,mode=0o700)
    # Capture successive observations, even when no judgment is recorded.
    safe_write(daily/(now.strftime("%H%M%S%f")+".json"),result)
    # Publish a sanitized aggregate only, without symbols from decisions, cash or raw responses.
    summary=dict(at=stamp,upbit=result["upbit"],markets={k:{f:r[f] for f in
         ("checked","last_scan","archived","coverage","steps","error","conflicts","receipt_digest") if f in r} for k,r in result["markets"].items()})
    safe_write(root/"latest.json",summary)
    if __name__=="__main__" and os.environ.get("RUNTIME_DIRECTORY"):
        public_dir=Path(os.environ["RUNTIME_DIRECTORY"])
        safe_write(public_dir/"latest.json",summary)
        (public_dir/"latest.json").chmod(0o644)
    return result


if __name__=="__main__":
    observe(Path(os.environ["CREDENTIALS_DIRECTORY"]),Path(os.environ["STATE_DIRECTORY"]))
