"""Immutable, offline paper decision receipts and next-close swing counterfactuals."""
import json
import re
from bisect import bisect_right
from collections import Counter
from datetime import timedelta
from hashlib import sha256
from math import floor
from zoneinfo import ZoneInfo

from . import astra_memory as memory
from .offline_feedback import number, timestamp, name, check
from .kr_intraday_replay import replay

HORIZONS = {"KRX": (1, 3, 5, 10), "US": (1, 3, 5, 10, 20), "UPBIT": (1, 3, 5, 10)}
TIMEZONE = {"KRX":"Asia/Seoul", "US":"America/New_York", "UPBIT":"Asia/Seoul"}
STATES = ("PASS", "HOLD", "ERROR", "UNKNOWN")
STAGES = ("universe", "data", "technical", "risk", "local", "astra", "final")
FEATURES = ("momentum", "volume_ratio", "flow", "volatility")
ARMS = ("local", "gemini", "astra", "team")


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def grid(data):
    market = data["market"]
    times = [timestamp(t) for t in data["closes"]]
    check(market in HORIZONS and len(times)>1 and times==sorted(set(times)))
    local = [d.astimezone(ZoneInfo(TIMEZONE[market])) for d in times]
    check(len({d.date() for d in local}) == len(times))
    if market == "UPBIT":
        check(all((d.hour,d.minute,d.second,d.microsecond)==(9,0,0,0) for d in local))
        check(all(b-a==timedelta(days=1) for a,b in zip(times,times[1:])))
    else:
        check(all(d.weekday()<5 for d in local))
    name(data["calendar_version"])
    return times


def receipt(event, market, strategy, asof):
    at = timestamp(event["at"])
    check(event["market"]==market and event["strategy"]==strategy and at<=asof)
    name(event["ticker"])
    name(event["regime"])
    name(event["snapshot_id"])
    name(event["version"])
    features = event["features"]
    check(set(features)<=set(FEATURES))
    observed = timestamp(event["features_at"])
    # Evidence was observable before the recorded decision. Raw future labels are not input fields.
    check(set(event) <= {"market","ticker","at","features_at","snapshot_id","strategy","regime",
                         "version","features","stages","votes","input_cutoff","probability","kr_replay","ranking"})
    check(set(event["votes"]) <= set(ARMS))
    check(observed<=at)
    for item in features.values():
        check(timestamp(item["at"]) <= timestamp(item["known_at"]) <= observed)
        name(item["source"])
        number(item["value"])
    if "kr_replay" in event:
        check(market=="KRX")
        source = event["kr_replay"]
        # Never materialize the subsequent trade tick into the decision receipt.
        past = [dict(r,next_tick=None) for r in source["events"] if timestamp(r["signal_at"])<=at]
        events = replay(dict(source,events=past,asof=event["at"]))["events"]
        check(any(r["signal_id"]==event["snapshot_id"] and r["ticker"]==event["ticker"]
                  and timestamp(r["signal_at"])==at and "snapshot" in r
                  and all(timestamp(v["known_at"])<=observed for v in r["snapshot"].values()) for r in events))
    if "kr_replay" in event:
        event = dict(event, kr_replay=dict(source, events=past, asof=event["at"]))
    stages = event["stages"]
    check(0<len(stages)<=len(STAGES))
    last = observed
    for i, step in enumerate(stages):
        check(step["stage"]==STAGES[i] and step["state"] in STATES)
        check(last<=timestamp(step["at"])<=at and re.fullmatch("[A-Z0-9_]{1,64}",step["code"]))
        check(i==len(stages)-1 or step["state"]=="PASS")
        last=timestamp(step["at"])
    terminal=stages[-1]
    check(terminal["state"]!="PASS" or terminal["stage"]=="final")
    votes={}
    for role in ARMS:
        r=event["votes"].get(role)
        if r is None:
            votes[role]=None
            continue
        name(r["model"])
        name(r["prompt"])
        name(r["reply"])
        check(set(r)<={"approved","used","cost_usd","model","prompt","reply","standalone","at"})
        check(type(r["approved"]) is bool and type(r["used"]) is bool)
        check(number(r["cost_usd"])>=0 and observed<=timestamp(r["at"])<=asof)
        if r["used"]:
            check(timestamp(r["at"])<=at)
        votes[role]=r["approved"] if timestamp(r["at"])<=at else None
    cutoff=timestamp(event.get("input_cutoff",event["at"]))
    check(observed<=cutoff<=at)
    gemini=event["votes"].get("gemini")
    if gemini and gemini["used"]:
        check(timestamp(gemini["at"])<=cutoff and event["votes"].get("team") is not None)
        check(cutoff<=timestamp(event["votes"]["team"]["at"])<=at)
    if gemini and timestamp(gemini["at"])>cutoff:
        votes["gemini"]=None
    score=event.get("probability")
    if score is not None:
        check(0<=number(score)<=1 and votes["local"] is not None)
    # An arm must carry its own independent vote. A free-text risk note is never a binary vote.
    for arm in ("local","astra","gemini"):
        if votes[arm] is not None and event["votes"][arm].get("standalone") is not True:
            if arm!="local":
                votes[arm]=None
    if votes["team"] is not None and not (gemini and gemini["used"] and votes["local"] is not None):
        votes["team"]=None
    uid=digest([market,strategy,event["ticker"],at.isoformat(),event["version"]])
    return dict(id=uid,at=at,ticker=event["ticker"],market=market,strategy=strategy,
                version=event["version"],regime=event["regime"],snapshot=event["snapshot_id"],
                decision=terminal["state"],stage=terminal["stage"],code=terminal["code"],
                x=[features[f]["value"] for f in FEATURES if f in features],
                score=score,votes=votes,record=event)


def label(row, bars, closes, h, asof, policy):
    """Next session close, same treatment for approvals and holds; no forward fills."""
    i=bisect_right(closes,row["at"])
    if not i:
        return {"status":"calendar_missing"}
    if i>=len(closes) or closes[i]>asof:
        return {"status":"pending_entry"}
    entry=bars.get((row["ticker"],closes[i]))
    if not entry or timestamp(entry["known_at"])>asof:
        return {"status":"missing_entry"}
    if entry.get("tradable") is False:
        return {"status":"no_entry"}
    if i+h>=len(closes):
        return {"status":"pending" if closes[-1]>=asof else "calendar_missing"}
    if closes[i+h]>asof:
        return {"status":"pending"}
    path=[]
    for j in range(i,i+h+1):
        q=bars.get((row["ticker"],closes[j]))
        if not q or timestamp(q["known_at"])>asof:
            return {"status":"missing"}
        if q.get("quality")!="ok" or q.get("action") not in ("none","adjusted"):
            return {"status":"corporate_or_quality"}
        if j in (i,i+h) and q.get("tradable") is not True:
            return {"status":"no_entry" if j==i else "no_exit"}
        path.append(q)
    buy,sell,slip=policy["rates"]
    unit = 1e-8 if row["market"]=="UPBIT" else 1
    allocation=policy["capital"]
    lots=floor(allocation / (entry["raw"]*(1+slip)*(1+buy)*unit))
    if lots<=0:
        return {"status":"capital"}
    spent=lots*unit*entry["raw"]*(1+slip)*(1+buy)
    mark=[spent*q["adjusted"]/entry["adjusted"] for q in path]
    if any(q["turnover"]*policy["participation"] < m for q,m in ((path[0],spent),(path[-1],mark[-1]))):
        return {"status":"liquidity"}
    gross=mark[-1]-spent
    mark[-1]*=(1-sell)*(1-slip)/((1+buy)*(1+slip))
    benchmark=spent*(path[-1]["benchmark"]/entry["benchmark"]-1)
    return dict(status="mature",available=max(timestamp(q["known_at"]) for q in path),
                start=i,end=i+h,spent=spent,net=(mark[-1]-spent)/spent,
                bench=benchmark,curve=[m-spent for m in mark],cost=gross-(mark[-1]-spent))


def load(data):
    check(data["kind"] in ("synthetic","market_replay"))
    market,strategy=data["market"],name(data["strategy"])
    asof=timestamp(data["asof"])
    times=grid(data)
    policy=data["policy"]
    check(len(policy["rates"])==3 and all(0<=number(v)<.1 for v in policy["rates"]))
    check(number(policy["capital"])>0 and 0<number(policy["participation"])<=.10)
    name(policy["benchmark"])
    bars={}
    for b in data["bars"]:
        when=timestamp(b["at"])
        check(b["market"]==market and timestamp(b["known_at"])>=when)
        key=name(b["ticker"]),when
        check(key not in bars)
        check(all(number(b[k])>0 for k in ("raw","adjusted","benchmark")) and number(b["turnover"])>=0)
        bars[key]=b
    rows, seen, ids=[],set(),set()
    from .shadow_rank import validate
    for event in data["events"]:
        r=receipt(event,market,strategy,asof)
        validate(r)
        check(r["id"] not in seen and r["snapshot"] not in ids)
        seen.add(r["id"])
        ids.add(r["snapshot"])
        rows.append(r)
    rows.sort(key=lambda r:(r["at"], r["ticker"]))
    check(len({(r["at"],r["ticker"]) for r in rows})==len(rows))
    return rows,times,bars,asof


def history(rows,times,bars,asof,policy,h):
    labeled=[]
    for r in rows:
        if r["decision"] in ("ERROR","UNKNOWN"):
            outcome={"status":"unverified"}
        else:
            outcome=label(r,bars,times,h,asof,policy)
        labeled.append(dict(r,**outcome,h=h))
    return labeled


def experience(pool, query):
    """Numeric review only. No free text or outcomes of the query itself."""
    market=query["market"]
    if market not in HORIZONS:
        return dict(n=0,counts={},eligible=False,sources=[],uncertainty="unsupported")
    ttl=memory.AGE["KR" if market=="KRX" else market]
    buckets=Counter()
    matches=[]
    for r in pool:
        if r["status"]!="mature" or r["available"]>=query["at"] or r["id"]==query["id"]:
            continue
        if any((r.get("record",{}).get("votes",{}).get(role) or {}).get(f) !=
               (query.get("record",{}).get("votes",{}).get(role) or {}).get(f)
               for role in ("astra","local") for f in ("model","prompt")):
            continue
        if any(r[k]!=query[k] for k in ("market","strategy","version","regime","h")):
            continue
        age=(query["at"]-r["at"]).total_seconds()/86400
        if not 0<age<=ttl or r["score"] is None or query["score"] is None or abs(r["score"]-query["score"])>.10:
            continue
        if r["votes"]["astra"] is None:
            continue
        bucket=("approve" if r["votes"]["astra"] else "hold")+("_win" if r["net"]>0 else "_loss" if r["net"]<0 else "_flat")
        buckets[bucket]+=1
        matches.append((bucket,r,2**(-2*age/ttl)))
    enough=len(matches)>=20 and all(buckets[a+"_"+b]>=2 for a in ("approve","hold") for b in ("win","loss"))
    out=dict(n=len(matches),counts=dict(buckets),eligible=enough,sources=[],uncertainty="overlap_possible")
    if enough:
        weights=sum(w for _,_,w in matches)
        out["mean"]=sum(r["net"]*w for _,r,w in matches)/weights
        out["lesson"]=[b for b in ("approve_loss","hold_win") if buckets[b]]
        for bucket in sorted(buckets):
            group=[(r,w) for b,r,w in matches if b==bucket]
            for r,w in sorted(group,key=lambda v:(-v[1],v[0]["id"]))[:2]:
                out["sources"].append(dict(id=r["id"],result=r["net"],known=r["available"].isoformat(),
                                           weight=round(w,4),bucket=bucket))
    return out
