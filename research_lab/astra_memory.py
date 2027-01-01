"""Frozen offline research archive and paired structured inputs. No model client."""
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path

if __package__:
    from . import offline_feedback as fb
    from . import kr_intraday_replay as kr
else:
    import offline_feedback as fb
    import kr_intraday_replay as kr

AGE = {"KR": 180, "US": 365, "UPBIT": 30}
SIGN = ("gain", "loss", "flat")


def ref(value):
    return hashlib.sha256(fb.name(value).encode()).hexdigest()


def features(row):
    market = row["market"]
    at = fb.timestamp(row["at"])
    observed = fb.timestamp(row["features_at"])
    fb.check(row["quality"] == "ok" and observed <= at)
    fb.check(row["horizon"] == fb.HORIZONS[market])
    fb.check(0 <= fb.number(row["ml_score"]) <= 1)
    return dict(market=market, horizon=row["horizon"], strategy=ref(row["strategy"]),
                ticker=ref(row["ticker"]), source=ref(row["snapshot_id"]),
                at=at.isoformat(), features_at=observed.isoformat(), quality="ok",
                score=row["ml_score"], ml=ref(row["ml_version"]))


def build(data):
    split, frozen = map(fb.timestamp, (data["split"], data["asof"]))
    calendars = {m: [(fb.timestamp(o), fb.timestamp(c)) for o, c in pairs]
                 for m, pairs in data["calendar"].items()}
    rows = [r for r in data["decisions"] if fb.timestamp(r["at"]) < split]
    prices = [p for p in data["prices"] if fb.timestamp(p["known_at"]) < split]
    result = fb.report(rows, prices, calendars, split, frozen, data["fee_bps"], data["slip_bps"])
    ids = Counter(ref(r["snapshot_id"]) for r in rows)
    index = {fb.key(r): r for r in rows}
    cases = []
    for label in result["labels"]:
        row = index[fb.key(label)]
        if ids[ref(row["snapshot_id"])] != 1 or label["fold"] != "validation":
            continue
        votes = {}
        for stage in fb.STAGES:
            vote = row[stage]
            votes[stage] = dict(approved=vote["approved"], model=ref(vote["model"]),
                                at=fb.timestamp(vote["at"]).isoformat())
            if stage != "quant":
                votes[stage].update(prompt=ref(vote["prompt"]), usd=vote["usd"])
        snapshot = data.get("replays", {}).get(row["snapshot_id"])
        history = context(dict(row, phase=label["phase"]), snapshot)
        cases.append(dict(**history, votes=votes, **{k: label[k] for k in
                          ("entry", "end", "available_at", "net")}))
    return dict(kind="virtual_memory_v1", split=split.isoformat(), asof=frozen.isoformat(),
                fee_bps=data["fee_bps"], slip_bps=data["slip_bps"], cases=cases)


def context(query, replay=None):
    current = features(query)
    market = current["market"]
    phase = query["phase"]
    fb.check(phase in (("continuous",) if market == "UPBIT" else ("intraday", "outside_session")))
    current["phase"] = phase
    if replay is not None:
        fb.check(market == "KR" and phase == "intraday")
        fb.check(fb.timestamp(replay["asof"]) >= fb.timestamp(query["at"]))
        past = [dict(e, next_tick=None) for e in replay["events"]
                if fb.timestamp(e["signal_at"]) <= fb.timestamp(query["at"])]
        events = [e for e in kr.replay(dict(replay, events=past, asof=query["at"]))["events"]
                  if e["signal_id"] == query["snapshot_id"] and e["ticker"] == query["ticker"]
                  and fb.timestamp(e["signal_at"]) == fb.timestamp(query["at"])]
        fb.check(len(events) == 1 and "snapshot" in events[0])
        points = events[0]["snapshot"]
        fb.check(all(fb.timestamp(p["known_at"]) <= fb.timestamp(query["features_at"])
                     for p in points.values()))
        current["observations"] = {k: points[k]["value"] for k in kr.LIMITS}
    return current


def paired(archive, query, replay=None):
    current = context(query, replay)
    now = fb.timestamp(current["at"])
    split, frozen = map(fb.timestamp, (archive["split"], archive["asof"]))
    fb.check(archive["kind"] == "virtual_memory_v1" and split < frozen < now)
    buckets = {f"{decision}_{sign}": [] for decision in ("approved", "rejected") for sign in SIGN}
    seen = set()
    for case in archive["cases"]:
        fb.check(re.fullmatch("[0-9a-f]{64}", case["source"]) and case["source"] not in seen)
        seen.add(case["source"])
        if any(case[k] != current[k] for k in ("market", "strategy", "horizon", "phase", "ml", "quality")):
            continue
        at, entry, end, known = [fb.timestamp(case[k]) for k in ("at", "entry", "end", "available_at")]
        fb.check(fb.timestamp(case["features_at"]) <= at < entry < end <= known < split)
        score = fb.number(case["score"])
        gap = abs(score - current["score"])
        if (case["source"] == current["source"] or gap > 0.10
                or now - at > timedelta(days=AGE[current["market"]])):
            continue
        vote = case["votes"]["astra"]["approved"]
        fb.check(type(vote) is bool)
        net = fb.number(case["net"])
        sign = "gain" if net > 0 else "loss" if net < 0 else "flat"
        key = ("approved_" if vote else "rejected_") + sign
        # Only numeric data and a fresh digest leave the archive.
        buckets[key].append((gap, (now - at).total_seconds(), case["source"], score, net))
    counts = {k: len(v) for k, v in buckets.items()}
    enough = sum(counts.values()) >= 20 and all(n >= 2 for k, n in counts.items() if not k.endswith("flat"))
    memory = dict(counts=counts, sufficient=enough, examples={})
    if enough:
        for key, values in buckets.items():
            memory["examples"][key] = [
                dict(source=source, age_seconds=age, score=score, net=net)
                for _, age, source, score, net in sorted(values)[:2]]
    baseline = dict(candidate=current)
    return dict(baseline=baseline, augmented=dict(**baseline, memory=memory) if enough else baseline,
                diagnostics=dict(counts=counts, sufficient=enough))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "pair"))
    parser.add_argument("file", type=Path)
    parser.add_argument("--query", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    if args.action == "build":
        output = build(read(args.file))
    else:
        if not args.query:
            parser.error("pair requires --query")
        output = paired(read(args.file), read(args.query), read(args.replay) if args.replay else None)
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
