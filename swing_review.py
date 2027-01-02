"""End-of-session paper attribution. No credentials or order code in the replay."""
import asyncio
from collections import defaultdict
from datetime import timedelta
import json
import logging
import re
import time

import numpy as np
import pandas as pd

import learning_arena as arena
import swing_lab as lab


def replay(vote, frame, h):
    """Common next-session counterfactual returning (net, label, available_at).

    Decision-day extremes are never used, and future next-open gaps are NOT dropped
    as NULL (which would bias win-rate denominators); adverse next opens that cannot
    be entered under stop/target rules are recorded as 0.0% non-fill with available_at.
    """
    bars = frame[frame.index > pd.Timestamp(vote["day"])].iloc[:h]
    if len(bars)<h:
        return None
    if (bars.index[-1]-pd.Timestamp(vote["day"])).days > 2*h+6:
        return None
    market = vote["market"]
    lev_profile = None
    if market == "US" and vote["action"] != "SELL":
        try:
            from us_universe import get_instrument_meta, get_risk_profile
            meta = get_instrument_meta(vote["ticker"])
            if meta.asset_type in {"inverse_etf", "leveraged_etf"}:
                lev_profile = get_risk_profile(vote["ticker"])
                bars = bars.iloc[:min(h, lev_profile.max_hold_days)]
        except Exception:
            lev_profile = None
    available_at = bars.index[-1].strftime("%Y%m%d")
    if bars.volume.iloc[0]<=0:
        return 0.0,"익일 거래없음 미체결",available_at
    if vote["action"]=="SELL":
        if not vote["price"]:
            return None
        change = 100*(float(bars.close.iloc[-1])/vote["price"]-1)
        label = ("매도 뒤 상승" if change>0 else "매도 뒤 하락") if vote["result"]=="approve" else ("보유 뒤 상승" if change>0 else "보유 뒤 하락")
        return change,label,available_at
    entry = float(bars.open.iloc[0])
    stop,target = vote["stop"],vote["target"]
    if not stop or not target or entry <= 0:
        return None
    min_rr = lev_profile.min_rr if lev_profile is not None else 1.15
    if not 0<stop<entry<target or target-entry<min_rr*(entry-stop):
        # Preserve in paired denominator as explicit 0.0% non-fill instead of dropping
        return 0.0,"시가 진입 보류",available_at
    px = bars.close.iloc[-1]
    for bar in bars.itertuples():
        if bar.low<=stop:
            px=min(stop,bar.open)
            break
        if bar.high>=target:
            px=max(target,bar.open)
            break
    net = float(arena.net_return(market,entry,px))
    if lev_profile is not None:
        extra_slip_pct = 200.0 * max(0.0, lev_profile.est_slippage - lab.COST["US"][2])
        net -= extra_slip_pct
    label = ("승인 이익" if net>0 else "승인 손실") if vote["result"]=="approve" else ("놓친 상승" if net>0 else "회피 손실")
    return net,label,available_at


def follow(market):
    with lab.db() as db:
        votes = list(db.execute("""SELECT * FROM votes WHERE market=? AND result IN ('approve','reject')
            AND action IN ('BUY','SELL','SCAN') AND day < ? AND (SELECT COUNT(*) FROM outcomes WHERE vote=votes.id AND horizon IN (3,5,10))<3 ORDER BY day""",
            (market,lab.session_day(market).strftime("%Y%m%d"))))
    groups = defaultdict(list)
    for v in votes:
        groups[v["ticker"]].append(v)
    for ticker,items in groups.items():
        if not re.fullmatch(r"[A-Z0-9.-]{1,18}",ticker):
            continue
        try:
            names = [ticker+".KS",ticker+".KQ"] if market=="KRX" else [ticker]
            oldest_ts = pd.Timestamp(items[0]["day"])
            need_full = (lab.session_day(market)-oldest_ts.date()).days>135
            frame = None
            for t in names:
                cand = arena.history(market,t,short=not need_full)
                if cand is not None and not cand.empty and cand.index[0] > oldest_ts and not need_full:
                    full_cand = arena.history(market,t,short=False)
                    if full_cand is not None and not full_cand.empty:
                        cand = full_cand
                if cand is not None and not cand.empty:
                    frame = cand
                    break
            if frame is None:
                continue
            with lab.db() as db:
                for v in items:
                    if frame.index[0]>pd.Timestamp(v["day"]):
                        continue
                    for h in lab.HORIZONS[market]:
                        result = replay(v,frame,h)
                        if result:
                            net_val, label_val, avail_val = result
                            db.execute(
                                "INSERT OR IGNORE INTO outcomes(vote,horizon,net,label,available_at) VALUES(?,?,?,?,?)",
                                (v["id"],h,net_val,label_val,avail_val),
                            )
        except Exception as exc:
            logging.warning("Replay deferred %s %s",ticker,type(exc).__name__)


def select(item, data, *, allow_auto_promote: bool = True):
    """Evaluate on completed, paired prospective observations only."""
    def paired(key,other=None):
        name = item[key]["version"]
        peer = (item.get(other) or {}).get("version")
        rows = [(day,net,flags[name],flags.get(peer,True)) for day,net,flags in data
                if name in flags and (not peer or peer in flags)]
        if len(rows)<60 or len(set(r[0] for r in rows))<15:
            return None
        rows = rows[-120:]
        def side(idx):
            return arena.metrics(np.array([r[1] for r in rows if r[idx]]))
        return side(2),side(3)
    def passes(m):
        return m["n"]>=20 and m["mean"]>0 and (m["pf"] or 0)>=1.3 and m["win"]>=55
    if item.get("champion"):
        pair = paired("champion")
        if pair and pair[0]["n"]>=20 and (pair[0]["mean"]<=0 or pair[0]["mean"]<pair[1]["mean"]):
            fallback = paired("reserve","champion") if item.get("reserve") else None
            item["withdrawn"] = item.pop("champion")["version"]
            if allow_auto_promote and fallback and passes(fallback[0]) and fallback[0]["mean"]>fallback[1]["mean"]:
                item["champion"] = item.pop("reserve")
            return
    if item.get("trial"):
        pair = paired("trial","champion")
        if pair:
            trial,base = pair
            item["last_comparison"] = dict(trial=trial,base=base)
            if passes(trial) and trial["mean"]>base["mean"] and trial["win"]>=base["win"]:
                if not allow_auto_promote:
                    item["promotion_blocked"] = "reverification_required"
                    return
                if item.get("champion"):
                    item["reserve"] = item.pop("champion")
                item["champion"] = item.pop("trial")
            elif trial["n"]>=20 or len(data)>=120:
                item["rejected"] = item.pop("trial")["version"]


def compare(market):
    index = arena.current(market)
    if not index:
        return
    with lab.db() as db:
        for h,item in index.items():
            if int(h) not in lab.HORIZONS[market] or item.get("latest",{}).get("ruleset")!=arena.RULESET_VERSION:
                continue
            rows = db.execute("""SELECT day,ticker,net,models FROM votes v JOIN outcomes o ON o.vote=v.id
                WHERE v.market=? AND o.horizon=? AND action='BUY' AND net IS NOT NULL
                AND o.available_at IS NOT NULL ORDER BY day,id""",(market,int(h)))
            samples = {(r["day"],r["ticker"]):(r["day"],r["net"],json.loads(r["models"]).get(h,{})) for r in rows}
            select(item,list(samples.values()),allow_auto_promote=arena.AUTO_PROMOTE_ENABLED)
    arena.save(lab.LAB/market/"index.json",index)


def summaries(market):
    with lab.db() as db:
        return [dict(r) for r in db.execute("""SELECT state,action,horizon,label,count(*) AS n,round(avg(net),2) AS avg_pct
          FROM votes v JOIN outcomes o ON v.id=o.vote WHERE v.market=? GROUP BY state,action,horizon,label
          ORDER BY n DESC""",(market,))]


def review(market):
    lab.paper_only()
    follow(market)
    compare(market)
    date = lab.session_day(market)
    if market=="UPBIT":
        date -= timedelta(days=1)
    day = date.strftime("%Y%m%d")
    now_ts = time.time()
    with lab.db() as db:
        counts = [dict(r) for r in db.execute("""SELECT action,result,count(*) AS n FROM votes WHERE market=?
                  AND day=? GROUP BY action,result""",(market,day))]
        if not counts:
            return
        existing = db.execute("SELECT status, updated_at FROM reviews WHERE market=? AND day=?", (market, day)).fetchone()
        if existing is not None:
            st = existing["status"]
            prev_ts = float(existing["updated_at"] or 0.0)
            # Skip if already succeeded, or if another review is actively in-flight (< 30 min old)
            if st == "ok" or (st == "pending" and prev_ts > 0 and (now_ts - prev_ts) < 1800):
                return
            db.execute("UPDATE reviews SET status='pending', note='', updated_at=? WHERE market=? AND day=?", (now_ts, market, day))
        else:
            db.execute("INSERT OR IGNORE INTO reviews(market,day,status,note,updated_at) VALUES(?,?,?,?,?)", (market, day, "pending", "", now_ts))
    from ai_decider import _evaluate_openai_shadow
    evidence = dict(market=market,day=day,today=counts,historical_simulations=summaries(market)[:12])
    source = ("KR" if market=="KRX" else market)+"_PAPER_REVIEW"
    try:
        result = asyncio.run(_evaluate_openai_shadow(json.dumps(evidence,ensure_ascii=False),caller_source=source,
            scope=market+":REVIEW",enabled_override=True,instructions_override=
            "Paper review only. Return REJECT, score 0. Summarize the day's counts and one check in Korean. "
            "These are hypothetical scenarios. Do not claim realized performance or change policy. "
            "Select next_focus as the research hypothesis to test: trend means positive 20-day momentum, "
            "risk means ATR at most 4 percent of price, liquidity means above-average daily volume.")) or {}
    except Exception as exc:
        result = {"status": "error", "reason": f"복기 실행 오류({type(exc).__name__})"}
    with lab.db() as db:
        db.execute("UPDATE reviews SET status=?,note=?,updated_at=? WHERE market=? AND day=?",
                   (result.get("status","unavailable"),result.get("reason",""),time.time(),market,day))

    if result.get("status")=="ok":
        from strategy_experiment import enqueue
        enqueue(market,day,result.get("next_focus"))
