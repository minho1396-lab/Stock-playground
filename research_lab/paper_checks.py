"""Unprivileged offline test. No external services, market data or account files."""
import json
import statistics
from datetime import datetime,timedelta,timezone
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import offline_feedback as fb
import kr_intraday_replay as replay
import kr_snapshot_collector as collector

ROOT=Path(__file__).resolve().parent


def compare(log):
    """Matched candidates, same timestamps, same costs. No API fee currency conversion."""
    rows={r["snapshot_id"]:r for r in log["decisions"]}
    if len(rows)!=len(log["decisions"]):
        raise ValueError("duplicate snapshot")
    report=fb.report(log["decisions"],log["prices"],dict(log["calendar"]),log["split"],
                     log["asof"],log["fee_bps"],log["slip_bps"])
    pairs=[]
    for label in report["labels"]:
        if label["fold"]!="holdout":
            continue
        row=rows[label["snapshot_id"]]
        if row["market"]!=label["market"] or row["ticker"]!=label["ticker"]:
            raise ValueError("identity mismatch")
        pairs.append(dict(row,net=label["net"]))
    if not pairs:
        return {"status":"insufficient","excluded":report["excluded"]}
    if len({(r["market"],r["horizon"],r["quant"]["model"],r["gemini"]["model"],
             r["astra"]["model"],r["gemini"]["prompt"],r["astra"]["prompt"]) for r in pairs})!=1:
        raise ValueError("mixed evaluation")
    summary=fb.metrics(pairs)
    for stage in ("quant","gemini","astra"):
        use=[r for r in pairs if all(r[k]["approved"] for k in fb.STAGES[:fb.STAGES.index(stage)])]
        for flag,key in ((True,"approved_net"),(False,"held_virtual_net")):
            group=[r["net"] for r in use if r[stage]["approved"]==flag]
            summary[stage][key]=statistics.mean(group) if group else None
            summary[stage][key+"_n"]=len(group)
    return dict(status="offline",excluded=report["excluded"],summary=summary)


def synthetic(market):
    origin=datetime(2026,3,2,tzinfo=timezone.utc)
    # Artificial, disjoint weekdays for unit tests, never used as an exchange calendar.
    days=[origin+timedelta(days=i) for i in range(38) if (origin+timedelta(days=i)).weekday()<5]
    calendar={} if market=="UPBIT" else {market:[(d,d+timedelta(hours=6)) for d in days]}
    votes=[]
    prices=[]
    for i,(entry,exit_) in enumerate([(True,True),(False,True),(True,False),(False,False)]):
        t=days[2]+timedelta(minutes=2)
        vote=dict(at=t.isoformat(),model="fixture",approved=True)
        row=dict(kind="shadow_v1",ticker=f"{i+1:06d}",market=market,horizon=fb.HORIZONS[market],
                 at=t.isoformat(),features_at=t.isoformat(),quality="ok",snapshot_id=f"test-{i}",
                 ml_score=.5,ml_version="fixture",quant=vote,
                 gemini=dict(vote,prompt="test",usd=.01,approved=entry),
                 astra=dict(vote,prompt="test",usd=.02,approved=exit_))
        votes.append(row)
        for when,px in zip(fb.snapshot(row,calendar),(100,[110,102,95,99][i])):
            prices.append(dict(kind="mark_v1",market=market,ticker=row["ticker"],at=when.isoformat(),
                               known_at=when.isoformat(),quality="ok",price=px))
    return dict(decisions=votes,prices=prices,calendar=calendar,split=days[1],
                asof=days[-1],fee_bps=3,slip_bps=4)


def main():
    for m in fb.HORIZONS:
        output=compare(synthetic(m))
        assert [output["summary"][k]["selected"] for k in fb.STAGES]==[4,2,1]
        print("SYNTHETIC ONLY",m,fb.HORIZONS[m],json.dumps(output["summary"],allow_nan=False))
    data=json.loads((ROOT/"kr_sample_plan.json").read_text())
    with (ROOT/"kr_sample_points.jsonl").open() as src:
        points=[json.loads(line) for line in src]
    import sqlite3
    db=sqlite3.connect(":memory:")
    collector.ingest(db,points)
    result=replay.replay(collector.export(db,data))
    db.close()
    assert result["events"][0]["status"]=="virtual_buy"
    print("KR virtual fill",result["events"][0]["unit_cost_krw"])


if __name__=="__main__":
    main()
