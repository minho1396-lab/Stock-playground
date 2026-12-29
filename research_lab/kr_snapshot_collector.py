"""File-only research adapter. No network, credentials, accounts or orders."""
import argparse
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))
LIMIT = {"price": 10, "volume": 10, "foreign": 300, "institution": 300}


def stamp(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t.astimezone(KST).isoformat(timespec="microseconds")


def require(condition):
    if not condition:
        raise ValueError("invalid research input")


def normalize(row):
    require(row["kind"] == "kr_point_v1" and re.fullmatch("[0-9]{6}", row["ticker"]))
    require(re.fullmatch("[A-Za-z0-9_.-]{1,64}", row["source"]))
    field, value, status = row["field"], row["value"], row["status"]
    require(field in LIMIT and status in ("observed", "provisional", "unknown", "final"))
    at, known = stamp(row["at"]), stamp(row["known_at"])
    lag = (datetime.fromisoformat(known) - datetime.fromisoformat(at)).total_seconds()
    flags = []
    if value is None:
        flags.append("missing")
    else:
        require(type(value) in (int, float) and math.isfinite(value))
        if (field == "price" and value <= 0) or (field == "volume" and value < 0):
            flags.append("invalid_value")
    if lag < 0:
        flags.append("invalid_time")
    if lag > LIMIT[field]:
        flags.append("stale")
    if status != ("provisional" if field in ("foreign", "institution") else "observed"):
        flags.append("unconfirmed")
    return dict(ticker=row["ticker"], source=row["source"], field=field, at=at,
                known_at=known, value=value, status=status, lag_seconds=lag, flags=flags)


def ingest(db, rows):
    db.execute("""CREATE TABLE IF NOT EXISTS kr_points_v1(
        ticker TEXT, field TEXT, source TEXT, known TEXT, at TEXT, payload TEXT,
        PRIMARY KEY(ticker,field,source,known,at))""")
    db.execute("CREATE INDEX IF NOT EXISTS kr_points_event ON kr_points_v1(ticker,field,source,at,known)")
    added = duplicates = flagged = 0
    with db:
        for raw in rows:
            p = normalize(raw)
            key = tuple(p[k] for k in ("ticker", "field", "source", "known_at", "at"))
            payload = json.dumps(p, allow_nan=False)
            cursor = db.execute("INSERT OR IGNORE INTO kr_points_v1 VALUES (?,?,?,?,?,?)", (*key, payload))
            if cursor.rowcount:
                added += 1
                flagged += bool(p["flags"])
            else:
                old = db.execute("""SELECT payload FROM kr_points_v1 WHERE ticker=? AND field=?
                    AND source=? AND known=? AND at=?""", key).fetchone()[0]
                if json.loads(old) != p:
                    raise ValueError("conflicting observation, batch rolled back")
                duplicates += 1
    return dict(added=added, duplicates=duplicates, flagged=flagged)


def export(db, plan):
    require(plan["kind"] == "kr_intraday_paper_v1" and plan["mode"] == "paper")
    sources = plan["sources"]
    opening, close, until = (stamp(plan[k]) for k in ("open", "close", "asof"))
    require(opening < close and opening[:10] == close[:10] and plan["trading_day"] is True)
    events = []
    for item in plan["events"]:
        require(item["kind"] == "intraday_candidate")
        event = {k: item[k] for k in ("kind", "ticker", "signal_id", "signal_at",
                                      "baseline_at", "price_floor", "min_volume")}
        signal = stamp(event["signal_at"])
        require(opening <= signal < close and signal <= until)
        for field in LIMIT:
            row = db.execute("""SELECT payload FROM kr_points_v1
                WHERE ticker=? AND field=? AND source=? AND known BETWEEN ? AND ?
                AND at BETWEEN ? AND ? ORDER BY at DESC, known DESC LIMIT 1""",
                (item["ticker"], field, sources[field], opening, signal, opening, signal)).fetchone()
            event[field] = json.loads(row[0]) if row else None
        # Earliest receipt after decision. Do not skip an unusable tick for a better price.
        tick = db.execute("""SELECT payload FROM kr_points_v1
            WHERE ticker=? AND field='price' AND source=? AND at>? AND at< ?
            AND known>=at AND known<=? AND known<? ORDER BY known, at LIMIT 1""",
            (item["ticker"], sources["price"], signal, close, until, close)).fetchone()
        event["next_tick"] = json.loads(tick[0]) if tick else None
        events.append(event)
    result = {k: plan[k] for k in ("kind", "mode", "open", "close", "trading_day",
                                  "asof", "fee_bps", "slip_bps")}
    return dict(result, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["ingest", "export"])
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    require(args.archive.name.endswith(".research.sqlite"))
    if args.action == "ingest":
        db = sqlite3.connect(args.archive)
        result = ingest(db, (json.loads(line) for line in sys.stdin if line.strip()))
    else:
        db = sqlite3.connect(args.archive.resolve().as_uri() + "?mode=ro", uri=True)
        db.execute("BEGIN")
        result = export(db, json.load(sys.stdin))
    db.close()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
