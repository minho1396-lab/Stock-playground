"""Compact paper research. Chronological splits, versioned shadow trials and prospective selection."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import logging
import os
import re
import time
import numpy as np
import pandas as pd
import requests
import swing_lab as lab

TARGET = {"KRX":250,"US":400,"UPBIT":40}
RULESET_VERSION = 3
AUTO_PROMOTE_ENABLED = False  # Block automatic promotion to champion until PIT re-verification passes
SHADOW_TRIAL_RECORDING_ENABLED = True  # Record shadow trial predictions for prospective comparison without live use
LOG = logging.getLogger(__name__)


def save(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload,allow_nan=False))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp,path)


def symbols(market):
    from quant_ml_engine import TRAINING_UNIVERSES
    names = [t for t,_ in TRAINING_UNIVERSES[market]]
    try:
        if market=="KRX":
            from kr_fast_scanner import KR_LEADER_UNIVERSE
            names.extend(x[1] for x in KR_LEADER_UNIVERSE)
            for exchange,page,suffix in [("KOSPI",1,"KS"),("KOSDAQ",1,"KQ"),("KOSPI",2,"KS")]:
                res = requests.get("https://m.stock.naver.com/api/stocks/marketValue/"+exchange,
                                   params=dict(pageSize=100,page=page),timeout=7)
                names.extend(r["itemCode"]+"."+suffix for r in res.json()["stocks"]
                             if r["itemCode"].endswith("0") and r["itemCode"].isdigit())
        elif market=="US":
            from us_paper_trader import US_UNIVERSE
            names.extend(t for t,_ in US_UNIVERSE)
            res = requests.get("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",timeout=8)
            res.raise_for_status()
            rows = sorted(csv.DictReader(res.text.splitlines()),key=lambda r:r["Symbol"])
            # Deterministic sample across the full alphabet, not the first 400 rows.
            names.extend(r["Symbol"].replace(".","-") for i,r in enumerate(rows) if i%5)
            names.extend(r["Symbol"].replace(".","-") for r in rows)
        else:
            from upbit_paper_trader import UpbitPublicAPI
            names.extend(r["ticker"] for r in UpbitPublicAPI().get_top_markets(limit=50))
    except Exception as exc:
        LOG.warning("%s additional universe unavailable (%s)",market,type(exc).__name__)
    return [n for n in dict.fromkeys(names) if re.fullmatch(r"[A-Z0-9.-]{1,18}",n) and ".." not in n][:TARGET[market]]


def history(market,ticker,short=False):
    from quant_ml_engine import _fetch_yahoo_chart_requests
    if market=="UPBIT":
        import pyupbit
        df = pyupbit.get_ohlcv(ticker,interval="day",count=180 if short else 1800,period=.2)
    else:
        df = _fetch_yahoo_chart_requests(ticker,period="6mo" if short else "5y",timeout=6.)
    if df is None or df.empty:
        return None
    x = df[["open","high","low","close","volume"]].astype(float).sort_index()
    x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
    x = x[~x.index.duplicated(keep="last")]
    # Only completed sessions. After-close reviews may use today's completed stock bar.
    cutoff = pd.Timestamp(lab.session_day(market))
    from zoneinfo import ZoneInfo
    wall = datetime.now(ZoneInfo("America/New_York" if market=="US" else "Asia/Seoul"))
    complete = (market=="US" and wall.hour>=17) or (market=="KRX" and wall.hour>=16)
    x = x[x.index<=cutoff] if complete else x[x.index<cutoff]
    if not np.isfinite(x.values).all() or (x.iloc[:,:4]<=0).any().any():
        return None
    return x


def refresh(market,limit=None):
    folder = lab.LAB/market/"history"
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    names = symbols(market)
    save(folder.parent/"universe.json",{"asof":str(lab.session_day(market)),"symbols":names})
    # Retain older snapshots, including symbols that left today's universe.
    missing = sorted(names,key=lambda t:(folder/(t+".csv")).stat().st_mtime if (folder/(t+".csv")).exists() else 0)
    good = 0
    for ticker in missing[:limit]:
        try:
            df = history(market,ticker)
            if df is None or len(df)<140:
                continue
            path = folder/(ticker+".csv")
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp)
            os.replace(tmp,path)
            good += 1
        except Exception as exc:
            LOG.warning("%s history skipped (%s)",ticker,type(exc).__name__)
        finally:
            time.sleep(.15)
    print(market,"requested",len(missing[:limit]),"refreshed",good,flush=True)


def inputs(frame,market):
    p = frame["close"]
    vol = frame["volume"]
    avg = p.rolling(20).mean()
    slow = p.rolling(50).mean()
    atr = (pd.concat([frame["high"],p.shift()],axis=1).max(axis=1)-
           pd.concat([frame["low"],p.shift()],axis=1).min(axis=1)).rolling(14).mean()
    ratios = [p.pct_change(k) for k in (1,3,10,20)]
    ratios.extend([p/avg-1,avg/slow-1,atr/p,p/p.rolling(20).max()-1,
                   vol/vol.rolling(20).mean().replace(0,np.nan)-1,p.pct_change().rolling(20).std()])
    features = pd.concat(ratios,axis=1).replace([np.inf,-np.inf],np.nan).clip(-3,3)
    stop,target = p-2*atr,p+3*atr
    return features,stop,target


def net_return(market,entry,exit_price):
    buy,sell,slip = lab.COST[market]
    return 100*(exit_price*(1-sell)*(1-slip)/(entry*(1+buy)*(1+slip))-1)


def samples(frame,market,h):
    """Build causal (decision_day, available_day, features, net_return) rows.

    Aligned 1:1 with swing_review.replay():
      - Decision-time eligibility uses ONLY bar t known values (close[t], stop[t],
        target[t], volume[t], planned R:R >= 1.15).
      - Execution-time entry is next-session open (open[t+1]).
      - If next-session volume <= 0, entry <= 0, open gaps outside (stop, target),
        or next-open R:R < 1.15, record explicit non-fill (net = 0.0) in the panel
        rather than hiding/dropping adverse opens or fabricating fills.
    """
    x,stop,target = inputs(frame,market)
    close_t = frame["close"]
    entry = frame.open.shift(-1)
    next_vol = frame.volume.shift(-1)
    px = frame.close.shift(-h)
    # Work backwards so the first barrier wins. Same candle collisions prefer the stop.
    for step in range(h,0,-1):
        op = frame.open.shift(-step)
        px = px.where(frame.high.shift(-step)<target,np.maximum(target,op))
        px = px.where(frame.low.shift(-step)>stop,np.minimum(stop,op))
    net = net_return(market,entry,px)
    # Identical next-open fill eligibility to swing_review.replay(): non-fills recorded as 0.0
    fillable = (
        (next_vol > 0)
        & (entry > 0)
        & (entry > stop)
        & (target > entry)
        & ((target - entry) >= 1.15 * (entry - stop))
    )
    net = net.where(fillable, 0.0)
    # Causal eligibility ONLY: uses bar t known values + existence of evaluation horizon
    good = (
        x.notna().all(axis=1)
        & (stop > 0)
        & (close_t > stop)
        & (target > close_t)
        & ((target - close_t) >= 1.15 * (close_t - stop))
        & (frame.volume > 0)
        & (frame.index.to_series().shift(-h).notna())
        & (frame.index.to_series().diff().dt.days.rolling(50).max() <= 10)
        & np.isfinite(net)
    )
    day = frame.index.to_numpy(dtype="datetime64[D]").astype("int32")
    return np.column_stack([day,np.roll(day,-h),x,net])[good].astype("float32")


def probability(model, x):
    z = np.clip((np.asarray(x)-model["mu"])/model["sd"],-5,5)
    raw = z@model["beta"]
    a,b = model["cal"]
    return 1/(1+np.exp(-np.clip(a*raw+b,-25,25)))


def metrics(net):
    gains = net[net>0].sum()
    loss = -net[net<0].sum()
    return dict(n=len(net),win=round(100*float((net>0).mean()),2) if len(net) else 0,
                mean=round(float(net.mean()),4) if len(net) else 0,
                pf=round(float(gains/loss),3) if loss else None)


def auc(y,p):
    pos = int(y.sum())
    neg = len(y)-pos
    if not pos or not neg:
        return .5
    ranks = pd.Series(p).rank().to_numpy()
    return round(float((ranks[y].sum()-pos*(pos+1)/2)/(pos*neg)),4)


def fit(panel):
    dates = np.unique(panel[:,0])
    first,last = dates[int(.60*len(dates))],dates[int(.80*len(dates))]
    train = panel[:,1]<first
    cal = (panel[:,0]>=first)&(panel[:,1]<last)
    test = panel[:,0]>=last
    if min(train.sum(),cal.sum(),test.sum())<100:
        raise ValueError("Not enough non-overlapping periods")
    x = panel[:,2:-1]
    y = panel[:,-1]>0
    mu = x[train].mean(0,dtype=float)
    sd = np.maximum(x[train].std(0,dtype=float),1e-5)
    z = np.clip((x[train]-mu)/sd,-5,5)
    beta = np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(z)*.01,z.T@y[train])
    # Platt calibration on a later, disjoint window. Fixed top-30% selection from that window.
    val = np.clip((x[cal]-mu)/sd,-5,5)@beta
    design = np.column_stack([val,np.ones(len(val))])
    coef = np.zeros(2)
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(design@coef,-25,25)))
        coef += np.linalg.solve((design.T*(p*(1-p)))@design+np.eye(2)*.01,design.T@(y[cal]-p))
    model = dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist(),cal=coef.tolist())
    threshold = float(np.quantile(probability(model,x[cal]),.70))
    probs = probability(model,x[test])
    net = panel[test,-1]
    a,b = metrics(net),metrics(net[probs>=threshold])
    score = auc(y[test],probs)
    splits = [auc(y[test][m],probs[m]) for m in np.array_split(np.arange(len(probs)),3)]
    ok = bool(score>=.52 and min(splits)>=.50 and b["n"]>=100 and (b["pf"] or 0)>=1.15
              and b["mean"]>max(0,a["mean"]) and b["win"]>=a["win"])
    model.update(threshold=threshold,baseline=a,filtered=b,auc=score,fold_auc=splits,passed=ok,
                 periods=[int(first),int(last)],n=[int(i.sum()) for i in (train,cal,test)])
    return model


def current(market):
    path = lab.LAB/market/"index.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def train(market):
    root = lab.LAB/market
    index = {h:item for h,item in current(market).items() if int(h) in lab.HORIZONS[market] and item.get("latest",{}).get("ruleset")==RULESET_VERSION}
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    for h in lab.HORIZONS[market]:
        parts = []
        for path in sorted((root/"history").glob("*.csv")):
            frame = pd.read_csv(path,index_col=0,parse_dates=True)
            if len(frame)<140:
                continue
            matrix = samples(frame,market,h)
            if len(matrix):
                parts.append(matrix)
        if not parts:
            raise ValueError("No valid training series")
        panel = np.concatenate(parts)
        n = len(parts)
        del parts
        panel = panel[panel[:,0].argsort(kind="stable")]
        model = fit(panel)
        del panel
        model.update(
            version=version,
            market=market,
            h=h,
            symbols=n,
            ruleset=RULESET_VERSION,
            survivorship_bias_warning="current_constituents_not_pit",
            auto_promote_allowed=AUTO_PROMOTE_ENABLED,
        )
        model["passed"] &= n>=int(TARGET[market]*.7)
        save(root/str(h)/(version+".json"),model)
        item = index.setdefault(str(h),{})
        item["latest"] = model
        # Keep shadow trial prediction recording active for prospective comparison,
        # while strictly blocking automatic promotion to champion when AUTO_PROMOTE_ENABLED is False.
        if SHADOW_TRIAL_RECORDING_ENABLED and model["passed"] and not item.get("trial"):
            item["trial"] = dict(model, shadow_only=not AUTO_PROMOTE_ENABLED)
        if model["passed"] and not AUTO_PROMOTE_ENABLED:
            item["promotion_blocked"] = "reverification_required"
        print(market,h,n,model["auc"],model["passed"],flush=True)
    save(root/"index.json",index)


def predictions(market,frame):
    """Only re-verified champions reach Astra. Trial scores are saved for identical future opportunities."""
    if frame is None or len(frame)<50:
        return {},{}
    index = current(market)
    if not index:
        return {},{}
    row = inputs(frame,market)[0].iloc[-1].to_numpy()
    if not np.isfinite(row).all():
        return {},{}
    advice,record = {},{}
    for h,item in index.items():
        if int(h) not in lab.HORIZONS[market] or item.get("latest",{}).get("ruleset")!=RULESET_VERSION:
            continue
        for key in ("champion","trial","reserve"):
            model = item.get(key)
            if not model or not model["passed"]:
                continue
            p = float(probability(model,row))
            record.setdefault(h,{})[model["version"]] = p>=model["threshold"]
            if key=="champion" and AUTO_PROMOTE_ENABLED:
                advice[h] = round(p*100,1)
    return advice,record


def run(market,limit=None):
    lab.paper_only()
    refresh(market,limit)
    train(market)
