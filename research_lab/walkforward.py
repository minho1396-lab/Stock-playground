"""Standalone offline experiment. Input is a single frozen strategy dataset."""
import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .offline_feedback import check, name, number, timestamp
    from .astra_memory import ref
    from .swing_split import purge
else:
    from offline_feedback import check, name, number, timestamp
    from astra_memory import ref
    from swing_split import purge

H = {"KR": (3, 5), "US": (10, 20, 40), "UPBIT": (5, 15, 30)}
MODELS = ("quant", "logistic", "rf", "hgb", "lgbm", "platt", "rank", "meta")


def grid(data):
    times = list(map(timestamp, data["closes"]))
    check(times == sorted(set(times)) and len(times) > 20)
    if data["market"] == "UPBIT":
        check(all(t.second == t.microsecond == 0 for t in times))
        check(all((b-a).total_seconds() == 60 for a, b in zip(times, times[1:])))
    else:
        check(len({t.date() for t in times}) == len(times))
    return times


def dataset(data):
    check(data["kind"] == "research_v2")
    m, strategy = data["market"], name(data["strategy"])
    times = grid(data)
    fee, slip = number(data["fee_bps"]), number(data["slip_bps"])
    check(min(fee, slip) >= 0 and fee + slip < 10000)
    rate = (fee + slip) / 10000
    marks = {}
    seen_marks = set()
    for q in data["prices"]:
        check(q["kind"] == "mark_v1" and q["market"] == m)
        key = name(q["ticker"]), timestamp(q["at"])
        check(key not in seen_marks)
        seen_marks.add(key)
        if q["quality"] == "ok":
            known = timestamp(q["known_at"])
            check(known >= key[1] and number(q["price"]) > 0)
            marks[key] = q["price"], known
    cutoff = timestamp(data["asof"])
    seen, sources, rows = set(), set(), []
    excluded = Counter()
    for r in data["decisions"]:
        check(r["kind"] == "shadow_v1" and r["market"] == m and r["strategy"] == strategy)
        at, symbol, uid = timestamp(r["at"]), name(r["ticker"]), name(r["snapshot_id"])
        check(uid not in sources and (at, symbol) not in seen)
        sources.add(uid)
        seen.add((at, symbol))
        check(timestamp(r["features_at"]) <= timestamp(r["quant"]["at"]) <= at)
        check(type(r["quant"]["approved"]) is bool and r["quant"]["model"] == data["quant_version"])
        i = bisect_right(times, at)
        if r["quality"] != "ok" or i < 21 or i + max(H[m]) >= len(times):
            excluded["quality_or_grid"] += 1
            continue
        try:
            prior = [marks[symbol, t] for t in times[i-21:i]]
            bench = [marks[data["benchmark"], t] for t in times[i-21:i]]
            future = {j: marks[symbol, times[i+j]] for j in (0, *H[m])}
        except KeyError:
            excluded["missing"] += 1
            continue
        if max(t for _, t in prior + bench) > timestamp(r["features_at"]):
            excluded["late_features"] += 1
            continue
        available = max(t for _, t in future.values())
        if available > cutoff:
            excluded["immature"] += 1
            continue
        def stats(points):
            p = np.array([v for v, _ in points], dtype=float)
            return [float(p[-1]/p[-6]-1), float(p[-1]/p[0]-1), float(np.diff(np.log(p)).std())]
        b = stats(bench)
        vol, trend = (0.003, 0.005) if m == "UPBIT" else (0.025, 0.03)
        regime = ("volatile" if b[2] >= vol else "up" if b[1] >= trend else
                  "down" if b[1] <= -trend else "sideways")
        labels = {h: dict(end=times[i+h].isoformat(),
                          known=max(future[0][1], future[h][1]).isoformat(),
                          net=number(future[h][0]/future[0][0]*(1-rate)/(1+rate)-1))
                  for h in H[m]}
        rows.append(dict(at=at, available=available, symbol=symbol, uid=uid, entry=times[i],
                         x=stats(prior)+b, regime=regime, base=r["quant"]["approved"], labels=labels))
    return sorted(rows, key=lambda r: (r["at"], r["symbol"])), times, dict(excluded)


def groups(rows):
    return list(Counter(r["at"] for r in rows).values())


def estimate(model, train, test, h, times, gap):
    if model == "quant":
        return np.array([float(r["base"]) for r in test])
    if model == "meta":
        train = [r for r in train if r["base"]]
    if model == "platt":
        dates = sorted(set(r["at"] for r in train))
        boundary = dates[len(dates)*3//4]
        calibration = [r for r in train if r["at"] >= boundary]
        train = purge(train, boundary, times, gap)
    x = np.array([r["x"] for r in train])
    z = np.array([r["x"] for r in test])
    net = np.array([r["labels"][h]["net"] for r in train])
    y = (net > 0).astype(int)
    if len(y) < 20 or len(set(y)) < 2:
        raise ValueError("insufficient training labels")
    params = dict(n_estimators=24, num_leaves=5, n_jobs=1, random_state=42, verbosity=-1)
    if model == "rank":
        sizes = groups(train)
        if min(sizes + groups(test)) < 2:
            raise ValueError("ranking requires simultaneous candidates")
        relevance = []
        for part in np.split(net, np.cumsum(sizes)[:-1]):
            relevance.extend(np.minimum(4, np.searchsorted(np.sort(part), part)*5//len(part)))
        ranker = LGBMRanker(**params).fit(x, relevance, group=sizes)
        raw = ranker.booster_.predict(z, num_threads=1)
        return np.concatenate([(g > np.median(g)).astype(float)
                               for g in np.split(raw, np.cumsum(groups(test))[:-1])])
    classifier = {
        "rf": RandomForestClassifier(n_estimators=32, max_depth=4, random_state=42, n_jobs=1),
        "hgb": HistGradientBoostingClassifier(max_iter=25, max_leaf_nodes=5,
                                               early_stopping=False, random_state=42),
        "lgbm": LGBMClassifier(**params),
    }.get(model, make_pipeline(StandardScaler(), LogisticRegression(C=0.08, max_iter=500)))
    classifier.fit(x, y)
    if model == "platt":
        cal_y = [int(r["labels"][h]["net"] > 0) for r in calibration]
        if len(set(cal_y)) < 2:
            raise ValueError("insufficient calibration labels")
        logits = classifier.decision_function([r["x"] for r in calibration])
        cal = LogisticRegression().fit(logits[:, None], cal_y)
        return cal.predict_proba(classifier.decision_function(z)[:, None])[:, 1]
    if model == "lgbm":
        return classifier.booster_.predict(z, num_threads=1)
    p = classifier.predict_proba(z)[:, 1]
    if model == "meta":
        p *= np.array([r["base"] for r in test])
    return p


def metrics(rows, h, scores, threshold, probabilistic):
    ret = np.array([r["labels"][h]["net"] for r in rows])
    mask = scores >= threshold
    pnl = ret * mask
    curve = np.r_[0, pnl.cumsum()]
    return dict(n=len(rows), selected=int(mask.sum()), mean=float(pnl.mean()),
                drawdown_units=float((np.maximum.accumulate(curve)-curve).max()),
                brier=float(np.mean((scores-(ret > 0))**2)) if probabilistic else None)


def label_export(data):
    """Audit file only. Never pass these future outcomes as model inputs."""
    rows, _, excluded = dataset(data)
    return dict(kind="virtual_labels_v2", market=data["market"], strategy=data["strategy"],
                fee_bps=data["fee_bps"], slip_bps=data["slip_bps"], excluded=excluded,
                unit="minutes" if data["market"] == "UPBIT" else "sessions",
                labels=[dict(source=ref(r["uid"]), ticker=ref(r["symbol"]), at=r["at"].isoformat(),
                             entry=r["entry"].isoformat(), regime=r["regime"], horizons=r["labels"])
                        for r in rows])


def by_regime(rows, h, scores, threshold, probabilistic):
    result = {}
    for key in ("all", "up", "sideways", "down", "volatile"):
        mask = np.array([key == "all" or r["regime"] == key for r in rows])
        subset = [r for r, ok in zip(rows, mask) if ok]
        result[key] = metrics(subset, h, scores[mask], threshold, probabilistic) if subset else None
    return result


def evaluate(data):
    rows, times, excluded = dataset(data)
    market = data["market"]
    gap = max(H[market])
    cuts = list(map(timestamp, data["boundaries"]))
    check(len(cuts) == 4 and cuts == sorted(set(cuts)) and cuts[-1] < timestamp(data["asof"]))
    folds = []
    for start, stop in zip(cuts, cuts[1:]):
        train = purge(rows, start, times, gap)
        valid = [r for r in purge(rows, stop, times, gap) if r["at"] >= start]
        check(train and valid)
        folds.append((train, valid))
    comparisons = []
    for h in H[market]:
        for model in MODELS:
            predictions = [estimate(model, tr, va, h, times, gap) for tr, va in folds]
            for threshold in ((0.5,) if model in ("quant", "rank") else (0.5, 0.6)):
                stats = [by_regime(va, h, p, threshold, model not in ("quant", "rank", "meta"))
                         for (_, va), p in zip(folds, predictions)]
                comparisons.append(dict(h=h, model=model, threshold=threshold, folds=stats,
                                        objective=sum(s["all"]["mean"] for s in stats)/len(stats)))
    winner = max(comparisons, key=lambda c: c["objective"])
    train = purge(rows, cuts[-1], times, gap)
    test = [r for r in rows if r["at"] >= cuts[-1]]
    check(test)
    h, model = winner["h"], winner["model"]
    p = estimate(model, train, test, h, times, gap)
    final = by_regime(test, h, p, winner["threshold"], model not in ("quant", "rank", "meta"))
    # The original quant rule is fixed before validation and uses the same
    # evaluation horizon and candidates as the selected model.
    baseline_scores = estimate("quant", train, test, h, times, gap)
    baseline = by_regime(test, h, baseline_scores, 0.5, False)
    delta = {regime: final[regime]["mean"] - stats["mean"] if stats else None
             for regime, stats in baseline.items()}
    return dict(kind="research_results_v2", strategy=data["strategy"], market=market,
                unit="minutes" if market == "UPBIT" else "sessions", fee_bps=data["fee_bps"],
                slip_bps=data["slip_bps"], embargo_bars=gap, excluded=excluded,
                boundaries=data["boundaries"], validation=comparisons, winner=winner, holdout=final,
                holdout_quant_baseline=baseline, holdout_mean_delta=delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", action="store_true", help="export labels for a separate audit")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose an unused report path")
    with threadpool_limits(limits=1):
        data = json.loads(args.input.read_text(encoding="utf-8"))
        report = label_export(data) if args.labels else evaluate(data)
        encoded = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as result:
        result.write(encoded)
