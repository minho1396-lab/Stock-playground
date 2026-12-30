"""Offline-only shadow labels and chronological policy replay. Standard library only."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

HORIZONS = {"KR": "3_sessions", "US": "20_sessions", "UPBIT": "300_seconds"}
STAGES = ("quant", "gemini", "astra")


def check(condition):
    if not condition:
        raise ValueError("invalid shadow data")


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    check(dt.tzinfo is not None)
    return dt.astimezone(timezone.utc)


def number(value):
    check(type(value) in (int, float) and math.isfinite(value))
    return value


def name(value):
    check(isinstance(value, str) and value.strip() == value and value)
    return value


def window(market, at, calendars):
    if market == "UPBIT":
        entry = at + timedelta(seconds=1)
        return entry, entry + timedelta(seconds=300)
    closes = [close for _, close in calendars[market]]
    i = bisect_right(closes, at)
    check(i > 0)  # require calendar coverage before decision too
    return closes[i], closes[i + {"KR": 3, "US": 20}[market]]


def snapshot(row, calendars):
    check(row["kind"] == "shadow_v1")
    market = row["market"]
    check(row["horizon"] == HORIZONS[market])
    at = timestamp(row["at"])
    check(timestamp(row["features_at"]) <= at)
    name(row["snapshot_id"])
    name(row["quality"])
    number(row["ml_score"])
    name(row["ml_version"])
    for stage in STAGES:
        vote = row[stage]
        check(type(vote["approved"]) is bool)
        name(vote["model"])
        check(timestamp(row["features_at"]) <= timestamp(vote["at"]) <= at)
        if stage != "quant":
            name(vote["prompt"])
            check(number(vote["usd"]) >= 0)
    return window(market, at, calendars)


def key(row):
    return name(row["market"]), name(row["ticker"]), timestamp(row["at"])


def unique(rows, kind, counts):
    index = {}
    for row in rows:
        try:
            check(row["kind"] == kind)
            k = key(row)
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
            counts["invalid_" + kind] += 1
            continue
        if k in index:
            counts["duplicate_extra_" + kind] += 1
            index[k] = None  # quarantine entire conflicting key
        else:
            index[k] = row
    return index


def metrics(rows):
    result = {}
    previous = [0.0] * len(rows)
    accepted = [True] * len(rows)
    cost = 0.0
    for stage in STAGES:
        if stage != "quant":
            cost += sum(r[stage]["usd"] for r, ok in zip(rows, accepted) if ok)
        accepted = [ok and r[stage]["approved"] for r, ok in zip(rows, accepted)]
        returns = [r["net"] if ok else 0.0 for r, ok in zip(rows, accepted)]
        delta = [a - b for a, b in zip(returns, previous)]
        losses = -sum(min(x, 0) for x in returns)
        equity = peak = drawdown = 0.0
        for x in returns:
            equity += x
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)
        result[stage] = dict(
            n=len(rows), selected=sum(accepted), mean_per_candidate=statistics.mean(returns),
            incremental_mean=statistics.mean(delta) if stage != "quant" else None,
            paired_sd=statistics.stdev(delta) if stage != "quant" and len(rows) > 1 else None,
            pf=sum(max(x, 0) for x in returns) / losses if losses else None,
            max_drawdown_units=drawdown, replay_api_usd=cost,
        )
        previous = returns
    return result


def report(decisions, prices, calendars, split, asof, fee, slip):
    check(split < asof and number(fee) >= 0 and number(slip) >= 0 and fee + slip < 10000)
    for market, times in calendars.items():
        check(market in ("KR", "US"))
        check(all(start < close for start, close in times))
        check(all(a[1] < b[0] for a, b in zip(times, times[1:])))
        times = [close for _, close in times]
        check(len({t.date() for t in times}) == len(times))
    counts = Counter()
    quotes = unique(prices, "mark_v1", counts)
    groups = defaultdict(list)
    labels = []
    for (market, ticker, at), row in sorted(unique(decisions, "shadow_v1", counts).items()):
        if row is None:
            counts["ambiguous"] += 1
            continue
        try:
            entry, end = snapshot(row, calendars)
            phase = "continuous"
            if market != "UPBIT":
                opening = dict((c, o) for o, c in calendars[market])[entry]
                phase = "intraday" if opening <= at else "outside_session"
            if row["quality"] != "ok":
                counts["poor_quality"] += 1
                continue
            if end > asof:
                counts["immature"] += 1
                continue
            if at < split <= end:
                counts["purged"] += 1
                continue
            fold = "validation" if at < split else "holdout"
            marks = []
            available = end
            for when in (entry, end):
                q = quotes[market, ticker, when]
                known = timestamp(q["known_at"])
                available = max(available, known)
                check(when <= known <= asof and (fold == "holdout" or known < split))
                check(q["quality"] == "ok" and number(q["price"]) > 0)
                marks.append(q["price"])
            rate = (fee + slip) / 10000
            net = number(marks[1] / marks[0] * (1 - rate) / (1 + rate) - 1)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError):
            counts["invalid_or_missing"] += 1
            continue
        labels.append(dict(kind="virtual_v1", market=market, ticker=ticker, at=at.isoformat(),
                           available_at=available.isoformat(),
                           phase=phase, features_at=row["features_at"], entry=entry.isoformat(), end=end.isoformat(), net=net,
                           snapshot_id=row["snapshot_id"], fold=fold))
        groups[market, fold, phase].append(dict(row, net=net, end=end))
    return dict(asof=asof.isoformat(), split=split.isoformat(), fee_bps=fee, slip_bps=slip,
                horizons=HORIZONS, excluded=dict(counts), labels=labels,
                reports={m + "/" + f + "/" + phase: metrics(sorted(rows, key=lambda r: r["end"]))
                         for (m, f, phase), rows in groups.items()})


def append_snapshot(path, row, calendars):
    """Single-writer JSONL log. Duplicate decisions are quarantined on replay."""
    key(row)
    snapshot(row, calendars)
    line = json.dumps(row, allow_nan=False, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def read_log(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("decisions", "prices", "calendar"):
        parser.add_argument(arg, type=Path)
    for arg in ("split", "asof"):
        parser.add_argument("--" + arg, type=timestamp, required=True)
    for arg in ("fee", "slip"):
        parser.add_argument("--" + arg, type=float, required=True, help="per-side bps")
    args = parser.parse_args()
    calendars = json.loads(args.calendar.read_text(encoding="utf-8"))
    data = report(read_log(args.decisions), read_log(args.prices),
                  {m: [(timestamp(o), timestamp(c)) for o, c in times] for m, times in calendars.items()},
                  args.split, args.asof, args.fee, args.slip)
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
