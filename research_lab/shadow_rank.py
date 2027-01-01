"""Cross-sectional experiments on the entire eligible set, before labels are inspected."""
from collections import defaultdict
from statistics import mean
from random import Random

import numpy as np
from .offline_feedback import timestamp, check, number

BASE=("relative_strength","trend","turnover","volatility","value_traded","momentum")
REGIMES=("rise","fall","range","high_vol")
GATES=("liquidity","risk","quality")


def validate(row):
    info=row["record"].get("ranking")
    if info is None:
        return
    check(set(info)=={"gates","factors","index_return","index_vol","vol_p80","observed","known_at","reference_at"})
    check(timestamp(info["observed"])<=timestamp(info["known_at"])<=row["at"])
    check(timestamp(info["reference_at"])<timestamp(info["observed"]))
    check(set(info["gates"])==set(GATES) and all(type(x) is bool for x in info["gates"].values()))
    check(set(info["factors"])<=set(BASE)|{"flow","size"})
    for x in info["factors"].values():
        number(x)
    check(number(info["index_vol"])>=0 and number(info["vol_p80"])>0)
    change=number(info["index_return"])
    expected=("high_vol" if info["index_vol"]>=info["vol_p80"] else
              "rise" if change>.02 else "fall" if change<-.02 else "range")
    check(row["regime"]==expected)


def ranks(values):
    """Average rank on ties, using the existing numerical stack."""
    import pandas as pd
    return pd.Series(values).rank(method="average",pct=True).to_numpy()


def candidates(rows):
    groups=defaultdict(list)
    for r in rows:
        info=r["record"].get("ranking")
        if not info or not all(info["gates"].values()) or r["decision"] in ("ERROR","UNKNOWN"):
            continue
        if not set(BASE)<=set(info["factors"]):
            continue
        groups[r["at"]].append(r)
    return groups


def analyze(rows,capital,book):
    days=candidates(rows)
    by_phase=defaultdict(lambda:defaultdict(list))
    eligible, paired, choices=0,0,[]
    past=set()
    turnover=[]
    output={}
    seeds=tuple(range(11,31))
    for when,batch in sorted(days.items()):
        if len(batch)<5:
            continue
        check(len({r["regime"] for r in batch})==1)
        fields=list(BASE)
        for optional in ("flow","size"):
            if all(optional in r["record"]["ranking"]["factors"] for r in batch):
                fields.append(optional)
        xs={f:ranks([r["record"]["ranking"]["factors"][f] for r in batch]) for f in fields}
        blend=mean_axis([xs[f] for f in fields if f not in ("momentum","size","volatility")]+[1-xs["volatility"]])
        factors=dict(xs,rank=blend,reversal=1-xs["momentum"],momentum_turnover=xs["momentum"]*xs["turnover"])
        if "size" in xs and batch[0]["market"]=="UPBIT":
            factors["small_momentum"]=(1-xs["size"])*xs["momentum"]
        index=sorted(range(len(batch)),key=lambda i:(-blend[i],batch[i]["ticker"]))
        picks=[batch[i] for i in index]
        top={r["ticker"] for r in picks[:max(1,len(batch)//5)]}
        if past:
            turnover.append(1-len(top&past)/max(len(top),len(past)))
        past=top
        choices.append(dict(at=when.isoformat(),ids=[r["id"] for r in picks],scores=blend[index].tolist()))
        eligible+=len(batch)
        # Never re-rank survivors after non-fills, missing labels or API failures.
        if not all(r["status"]=="mature" for r in batch):
            continue
        paired+=len(batch)
        y=np.array([r["net"] for r in batch])
        for factor,x in factors.items():
            if np.ptp(x)==0 or np.ptp(y)==0:
                continue
            ic=float(np.corrcoef(ranks(x),ranks(y))[0,1])
            # Rank tie groups stay together.
            buckets=np.minimum(4, (ranks(x)*5-1e-8).astype(int))
            for regime in ("all",batch[0]["regime"]):
                by_phase[regime][factor].append((ic,[float(y[buckets==b].mean()) if any(buckets==b) else None for b in range(5)]))
    for phase,factors in by_phase.items():
        output[phase]={}
        for key,values in factors.items():
            bins=[]
            for b in range(5):
                vals=[q[b] for _,q in values if q[b] is not None]
                bins.append(mean(vals) if vals else None)
            output[phase][key]=dict(sessions=len(values),ic=mean(v[0] for v in values),net_by_quintile=bins)
    return dict(candidates=choices,eligible=eligible,paired=paired,turnover=mean(turnover) if turnover else None,
                factors=output,comparison=matched(days,capital,book,seeds))


def mean_axis(xs):
    return np.mean(xs,axis=0)


def matched(days,capital,book,seeds):
    from .swing_replay import digest
    slots=[]
    possible=0
    for when,batch in sorted(days.items()):
        if len(batch)<2:
            continue
        possible+=len(batch)
        if any(r["status"]!="mature" for r in batch):
            continue
        # Common set, same clock and eligibility. Unobserved counterfactual votes cannot be imputed.
        for r in batch:
            if any(v is None for v in r["votes"].values()):
                break
        else:
            matched_rows=[]
            for r in batch:
                v=r["votes"]
                signals=dict(A=r["decision"]=="PASS", B=v["local"], C=v["team"],
                             local_gemini=v["local"] and v["gemini"],local_astra=v["local"] and v["astra"],
                             high_vol_pause=v["local"] and r["regime"]!="high_vol")
                matched_rows.append(dict(r,signals=signals))
            for seed in seeds:
                indices=[i for i,r in enumerate(batch) if r["decision"]=="PASS"]
                rng=Random(int(digest([seed,when.isoformat()]),16))
                drawn=set(rng.sample(range(len(batch)),k=len(indices)))
                for i,r in enumerate(matched_rows):
                    r["signals"][seed]=i in drawn
            slots.extend(matched_rows)
    cards={k:book(slots,k,capital) for k in ("A","B","C","local_gemini","local_astra","high_vol_pause",*seeds)}
    random_returns=[cards.pop(seed)["return_pct"] for seed in seeds]
    return dict(total=possible,paired=len(slots),cards=cards,random_seeds=seeds,
                random_pct=random_returns if slots else None,random_mean=mean(random_returns) if slots else None)
def point_factors(frame, observed_at, benchmark_return, shares_outstanding, *, flow=None):
    """Explicit adapter for a frozen, timezone-aware quant engine panel. No fetches."""
    from quant_ml_engine import extract_qlib_alpha_features
    check(frame.index.tz is not None and frame.index.is_monotonic_increasing and frame.index.is_unique)
    frozen=frame.loc[frame.index<=timestamp(observed_at)]
    check(len(frozen)>=61 and "known_at" in frozen)
    check(all(dt.to_pydatetime()<=timestamp(k)<=timestamp(observed_at)
              for dt,k in zip(frozen.index,frozen["known_at"])))
    check(number(shares_outstanding)>0)
    feat=extract_qlib_alpha_features(frozen.drop(columns=["known_at"])).iloc[-1]
    last=frozen.iloc[-1]
    result=dict(relative_strength=float(feat["roc_20"])-number(benchmark_return),
                trend=float(feat["ema20_60_gap"]),turnover=float(last["volume"])/shares_outstanding,
                volatility=float(feat["std_20"]),value_traded=float(last["close"]*last["volume"]),
                momentum=float(feat["roc_5"]))
    if flow:
        check(timestamp(flow["at"])<=timestamp(flow["known_at"])<=timestamp(observed_at))
        result["flow"]=number(flow["value"])
    for v in result.values():
        number(v)
    return result
