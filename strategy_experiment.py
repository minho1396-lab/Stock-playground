"""Evaluate a predefined Astra hypothesis on the cached, cost-adjusted swing dataset."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import learning_arena as arena
import swing_lab as lab

HYPOTHESES = {
    "trend": (3, 0., "positive"),
    "risk": (6, .04, "maximum"),
    "liquidity": (8, 0., "positive"),
}


def enqueue(market, day, hypothesis):
    if hypothesis not in HYPOTHESES:
        return
    folder = lab.LAB/market/"experiments"
    pending = folder/"pending.json"
    arena.save(pending,dict(day=day,hypothesis=hypothesis))


def experiment(market):
    lab.paper_only()
    folder = lab.LAB/market
    pending = folder/"experiments"/"pending.json"
    if not pending.is_file():
        return
    proposal = json.loads(pending.read_text("utf-8"))
    hypothesis = proposal["hypothesis"]
    column, threshold, comparison = HYPOTHESES[hypothesis]
    paths = sorted((folder/"history").glob("*.csv"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    version = digest.hexdigest()
    result_path = pending.parent/f"{hypothesis}-{version}.json"
    if result_path.exists() or len(paths)<10:
        return
    all_results = {}
    for h in lab.HORIZONS[market]:
        aggregate = {}
        for path in paths:
            frame = pd.read_csv(path,index_col=0,parse_dates=True)
            panel = arena.samples(frame,market,h)
            for row in panel:
                value = row[2+column]
                use = value<=threshold if comparison=="maximum" else value>threshold
                bucket = aggregate.setdefault(int(row[0]),[0,0,0.,0.,0])
                bucket[0] += 1
                bucket[1] += int(use)
                bucket[2] += float(row[-1])
                bucket[3] += float(row[-1]) if use else 0.
                bucket[4] = max(bucket[4],int(row[1]))
        days = sorted(aggregate)
        if len(days)<120:
            continue
        report = {}
        for name,lo,hi in [("validation_1",.4,.55),("validation_2",.55,.70),
                           ("validation_3",.70,.85),("holdout",.85,1.)]:
            end = days[int(hi*len(days))] if hi<1 else float("inf")
            rows = [aggregate[d] for d in days[int(lo*len(days)):int(hi*len(days))]
                    if aggregate[d][4]<end]
            if not rows:
                continue
            table = np.asarray(rows)
            report[name] = dict(days=len(rows),opportunities=int(table[:,0].sum()),selected=int(table[:,1].sum()),
                                baseline_pct=round(float((table[:,2]/table[:,0]).mean()),4),
                                selected_pct=round(float((table[:,3]/table[:,0]).mean()),4))
        all_results[str(h)] = report
    result=dict(proposal,source=version,market=market,horizons=all_results,
                note="Simulation of cached historical bars. Unselected opportunities earn zero. No automatic promotion.")
    arena.save(result_path,result)
    arena.save(pending.parent/"latest.json",result)
