"""Paired chronological shadow evaluation. No model registry writes."""
from collections import Counter
from bisect import bisect_right
from statistics import mean
import random
import numpy as np

from learning_arena import fit, probability
from .swing_split import purge
from .shadow_rank import analyze
from .swing_replay import (ARMS, FEATURES, STAGES, HORIZONS, digest, experience,
                           history, load, check, timestamp, name, number)

VERSION = "ridge-platt-paper-v1"
RULES = dict(min_train=500,min_blocks=30,bootstrap=1000,min_coverage=.9,
             min_fills=30,max_drawdown=.15,seed=7101,max_gap=.10,
             allocation="one_position_no_overlap",proxy="team_and_nonnegative_context")
LOCAL = ("local","trial")
POLICIES = ("team","memory")
BOOKS = ("local","gemini","astra","team","trial","memory")


def interval(values):
    if len(values)<RULES["min_blocks"]:
        return None
    rng=random.Random(RULES["seed"])
    draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(RULES["bootstrap"]))
    return [draws[24],draws[974]]


def scorebook(rows, arm, capital):
    # Keep a single slot in native currency. Gains are not reinvested.
    curve, pnl, active, costs, excess, blocked = [], [], -1, 0., 0., 0
    cash, peak, dd = capital,capital,0.
    for r in sorted(rows,key=lambda v:(v["start"],v["at"],v["ticker"])):
        if not r["signals"][arm]:
            continue
        if r["start"]<=active or r["spent"]>cash:
            blocked+=1
            continue
        for change in r["curve"]:
            equity=cash+change
            peak=max(peak,equity)
            dd=max(dd,1-equity/peak)
        net=r["curve"][-1]
        cash+=net
        active=r["end"]
        costs+=r["cost"]
        excess+=net-r["bench"]
        pnl.append(net)
        curve.append(r["id"])
    wins,losses=[v for v in pnl if v>0],[v for v in pnl if v<0]
    avg=lambda a:mean(a) if a else None
    return dict(opportunities=len(rows),fills=len(pnl),blocked=blocked,return_pct=(cash/capital-1)*100,
                drawdown_pct=dd*100,avg_win=avg(wins),avg_loss=avg(losses),
                payoff=avg(wins)/-avg(losses) if wins and losses else None,
                cost=costs,expectancy=avg(pnl),excess_pct=excess/capital*100,
                ci95=interval(pnl),ids=curve)


def model_for(train):
    clean=[r for r in train if len(r["x"])==len(FEATURES) and r["votes"]["local"] is not None]
    if len(clean)<RULES["min_train"] or len({r["at"].date() for r in clean})<30:
        return None
    panel=np.array([[r["at"].timestamp(),r["available"].timestamp(),*r["x"],r["net"]] for r in clean],dtype=float)
    # Require both classes in the fit, calibration and inner validation periods.
    dates=np.unique(panel[:,0])
    first,last=dates[int(.6*len(dates))],dates[int(.8*len(dates))]
    masks=[panel[:,1]<first,(panel[:,0]>=first)&(panel[:,1]<last),panel[:,0]>=last]
    if any(min((panel[m,-1]>0).sum(),(panel[m,-1]<=0).sum())<10 for m in masks):
        return None
    try:
        model=fit(panel)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return dict(model=model,version=VERSION,training_digest=digest(panel.tolist()),
                most_recent_label=max(r["available"] for r in clean).isoformat(),features=FEATURES)


def paired(row, train, trial):
    # Numeric proxy for testing retrieval in isolation. It never calls Astra.
    context=experience(train,row)
    signals=dict(row["votes"])
    signals["trial"]=None
    prediction=None
    if trial and len(row["x"])==len(FEATURES):
        prediction=float(probability(trial["model"],np.array(row["x"])))
        signals["trial"]=prediction>=trial["model"]["threshold"]
    signals["memory"]=signals["team"]
    if context["eligible"] and signals["team"] is not None:
        signals["memory"]=signals["team"] and context["mean"]>=0
    return dict(row,signals=signals,context=context,prediction=prediction)


def compare(rows, arms, capital):
    match=[r for r in rows if all(r["signals"][arm] is not None for arm in arms)]
    cards={arm:scorebook(match,arm,capital) for arm in arms}
    first,second=arms[0],arms[-1]
    # Paired differences on the same opportunities, including cash as zero.
    ids={k:set(v["ids"]) for k,v in cards.items()}
    diffs=[r["curve"][-1]*(int(r["id"] in ids[second])-int(r["id"] in ids[first])) for r in match]
    # Aggregate overlapping windows into disjoint time blocks.
    blocks=[]
    stop=-1
    for r,d in zip(match,diffs):
        if r["start"]>stop:
            blocks.append(0.)
        stop=max(stop,r["end"])
        blocks[-1]+=d
    return dict(available=len(rows),paired=len(match),coverage=len(match)/len(rows) if rows else 0,
                cards=cards,blocks=len(blocks),delta_ci=interval(blocks))


def validation(rows, times, cuts, h, policy):
    ready=[r for r in rows if r["status"]=="mature"]
    splits=[]
    for num,(start,stop) in enumerate(zip(cuts,cuts[1:])):
        train=purge(ready,start,times,h)
        test=[r for r in purge(ready,stop,times,h) if r["at"]>=start]
        check(not {r["id"] for r in train}&{r["id"] for r in test})
        trial=model_for(train)
        samples=[paired(r,train,trial) for r in test]
        artifacts=[dict(id=r["id"],prediction=r["prediction"],memory=r["context"]) for r in samples]
        views={}
        for key,arms in (("local",LOCAL),("memory",POLICIES),("roles",ARMS)):
            evaluate=lambda a:compare(a,arms,policy["capital"])
            stats=evaluate(samples)
            regimes={reg:evaluate([r for r in samples if r["regime"]==reg]) for reg in sorted({r["regime"] for r in samples})}
            stats["regimes"]=regimes
            if key=="local":
                for arm,field in (("local","score"),("trial","prediction")):
                    errors=[(r[field]-int(r["net"]>0))**2 for r in samples
                            if r["prediction"] is not None and r["score"] is not None and r["signals"]["local"] is not None]
                    stats[arm+"_brier"]=mean(errors) if errors else None
            views[key]=stats
        splits.append(dict(period="holdout" if num==2 else "validation"+str(num+1),
                           start=start.isoformat(),stop=stop.isoformat(),train=len(train),
                           validation=len(samples),model=trial,contexts=artifacts,views=views))
    proposals={}
    for key,arms in (("local",LOCAL),("memory",POLICIES)):
        def passed(fold):
            report=fold["views"][key]
            base,alt=[report["cards"][a] for a in arms]
            ok=(report["coverage"]>=RULES["min_coverage"] and report["delta_ci"] and report["delta_ci"][0]>0
                and min(base["fills"],alt["fills"])>=RULES["min_fills"]
                and alt["return_pct"]>max(0,base["return_pct"])
                and alt["drawdown_pct"]<=min(base["drawdown_pct"],RULES["max_drawdown"]*100))
            if key=="local":
                ok=ok and report["trial_brier"] is not None and report["trial_brier"]<=report["local_brier"]
            else:
                ok=ok and sum(c["memory"]["eligible"] for c in fold["contexts"])>=20
            return bool(ok)
        proposals[key]="manual_review" if all(map(passed,splits)) else "retain"
    return dict(folds=splits,proposal=proposals)


def evaluate(data):
    rows,times,bars,asof=load(data)
    market=data["market"]
    check(len({r["version"] for r in rows})<=1)
    cuts=list(map(timestamp,data["boundaries"]))
    check(len(cuts)==4 and cuts==sorted(set(cuts)) and cuts[-1]<=asof)
    check(all(c in times for c in cuts))
    counts=Counter()
    reasons=Counter()
    for r in rows:
        for step in r["record"]["stages"]:
            counts[step["stage"]+"/"+step["state"]]+=1
        reasons[r["stage"]+"/"+r["code"]]+=1
    output=dict(schema="swing-study-1",kind=data["kind"],market=market,strategy=data["strategy"],
                asof=data["asof"],rules=RULES,sha=digest(data),policy=data["policy"],
                by_stage=dict(counts),reasons=dict(reasons),horizons={},decisions={},coverage={})
    for arm in ARMS:
        calls=[r["record"]["votes"][arm] for r in rows if r["record"]["votes"].get(arm)]
        output["coverage"][arm]=dict(recorded=len(calls),timely=sum(r["votes"][arm] is not None for r in rows),
            used=sum(c["used"] for c in calls),usd=sum(c["cost_usd"] for c in calls),absent=len(rows)-len(calls))
    for r in rows:
        output["decisions"][r["id"]]=dict(receipt=r["record"],labels={})
    output["invalid_or_missing_inputs"]=sum(len(r["x"])!=len(FEATURES) for r in rows)
    for h in HORIZONS[market]:
        series=history(rows,times,bars,asof,data["policy"],h)
        groups={}
        for action in ("PASS","HOLD"):
            cases=[r for r in series if r["decision"]==action and r["status"]=="mature"]
            groups[action]=dict(n=len(cases),mean=mean(r["net"] for r in cases) if cases else None,
                                losses=sum(r["net"]<0 for r in cases))
        for r in series:
            output["decisions"][r["id"]]["labels"][str(h)]={
                k:(r[k].isoformat() if k=="available" else r[k]) for k in ("status","available","net","cost","bench","start","end") if k in r}
        eligible=[r for r in series if r["status"]=="mature"]
        card=scorebook([dict(r,signals={"actual":r["decision"]=="PASS"}) for r in eligible],"actual",data["policy"]["capital"])
        result=dict(counts=dict(Counter(r["status"] for r in series)),cohorts=groups,virtual=card)
        # Holdout ranking uses only frozen features; compare with all rows at risk.
        result["shadow"]=analyze([r for r in series if cuts[2]<=r["at"]<cuts[3]],
                                 data["policy"]["capital"],scorebook)
        if bisect_right(times,cuts[0])>h:
            result.update(validation(series,times,cuts,h,data["policy"]))
        else:
            result.update(folds=[],proposal={"local":"retain","memory":"retain"})
        result["double_cost"]={}
        if all(x<.05 for x in data["policy"]["rates"]):
            stress=dict(data["policy"],rates=[2*v for v in data["policy"]["rates"]])
            twice=history(rows,times,bars,asof,stress,h)
            result["double_cost"]=analyze([r for r in twice if cuts[2]<=r["at"]<cuts[3]],
                                          stress["capital"],scorebook)["comparison"]
        # Keep the same frozen signals under stress. Changing fees must not change decisions.
        if result["folds"] and all(x<.05 for x in data["policy"]["rates"]):
            index={r["id"]:r for r in twice if r["status"]=="mature"}
            for fold in result["folds"]:
                stress_rows=[]
                for a in fold["contexts"]:
                    if a["id"] not in index:
                        continue
                    r=index[a["id"]]
                    votes=dict(r["votes"])
                    votes["trial"]=None if a["prediction"] is None else a["prediction"]>=fold["model"]["model"]["threshold"]
                    votes["memory"]=votes["team"]
                    if a["memory"]["eligible"] and votes["team"] is not None:
                        votes["memory"]=votes["team"] and a["memory"]["mean"]>=0
                    stress_rows.append(dict(r,signals=votes))
                fold["stress"]={}
                for k,arms in (("local",LOCAL),("memory",POLICIES)):
                    view=compare(stress_rows,arms,stress["capital"])
                    fold["stress"][k]=dict(paired=view["paired"],base=view["cards"][arms[0]]["return_pct"],
                                            candidate=view["cards"][arms[1]]["return_pct"])
                    if (view["paired"]!=fold["views"][k]["paired"] or not view["paired"]
                        or fold["stress"][k]["candidate"]<=max(0,fold["stress"][k]["base"])):
                        result["proposal"][k]="retain"
        # Any material gap or adverse stress keeps both incumbents.
        if (any(v["status"] not in ("mature","pending","pending_entry","no_entry","unverified") for v in series)
            or not result["double_cost"].get("paired") or data["kind"]=="synthetic"):
            result["proposal"]={"local":"retain","memory":"retain"}
        output["horizons"][str(h)]=result
    output["study_version"]=VERSION
    output["attempted_arms"]=len(set(BOOKS)|{"rule","local_gemini","local_astra","high_vol_pause"})+20
    output["factor_trials"]=sorted({k for section in output["horizons"].values()
                                           for k in section["shadow"]["factors"].get("all",{})})
    output["calendar_version"]=data["calendar_version"]
    return output
