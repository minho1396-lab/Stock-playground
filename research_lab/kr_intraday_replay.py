"""Pure KRX paper replay. One session JSON on stdin, replacement report on stdout."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
LIMITS = {"price": 10, "volume": 10, "foreign": 300, "institution": 300}


def instant(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t.astimezone(KST)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def quality(field, item, opening, cutoff, historical=False):
    if not isinstance(item, dict) or any(item.get(k) is None for k in ("value", "at", "known_at")):
        return "missing"
    try:
        at, known = instant(item["at"]), instant(item["known_at"])
    except (ValueError, TypeError, AttributeError):
        return "invalid_time"
    value = item["value"]
    if not numeric(value) or (field == "price" and value <= 0) or (field == "volume" and value < 0):
        return "invalid_value"
    if known < at or at < opening:
        return "invalid_time"
    if known > cutoff:
        return "future"
    if not historical and (cutoff - at).total_seconds() > LIMITS[field]:
        return "stale"
    expected = "provisional" if field in ("foreign", "institution") else "observed"
    return expected if item.get("status") == expected else "unconfirmed"


def replay(data):
    if data.get("kind") != "kr_intraday_paper_v1" or data.get("mode") != "paper":
        raise ValueError("only KR intraday paper snapshots accepted")
    opening, close, asof = map(instant, (data["open"], data["close"], data["asof"]))
    if not (opening.date() == close.date() and opening.weekday() < 5
            and opening < close and opening <= asof and data["trading_day"] is True):
        raise ValueError("invalid session")
    fee, slip = data["fee_bps"], data["slip_bps"]
    if not all(numeric(x) and 0 <= x < 10000 for x in (fee, slip)):
        raise ValueError("invalid costs")
    results, filled, seen, volumes = [], set(), set(), {}
    for row in sorted(data["events"], key=lambda r: instant(r["signal_at"])):
        signal = instant(row["signal_at"])
        code, sid = row["ticker"], row["signal_id"]
        if not (isinstance(code, str) and len(code) == 6 and code.isascii() and code.isdigit()
                and isinstance(sid, str) and sid.strip() == sid and sid):
            raise ValueError("invalid candidate identity")
        record = dict(signal_id=sid, ticker=code, signal_at=signal.isoformat(), status="excluded")
        results.append(record)
        if row.get("kind") != "intraday_candidate" or not opening <= signal < close or signal > asof:
            record["reason"] = "wrong_source_or_session"
            continue
        if sid in filled or (code, signal) in seen:
            record["reason"] = "duplicate"
            continue
        seen.add((code, signal))
        states = {f: quality(f, row.get(f), opening, signal) for f in LIMITS}
        record["quality"] = states
        if states["volume"] == "observed":
            volume = row["volume"]["value"]
            if volume < volumes.get(code, 0):
                states["volume"] = "decreasing"
            else:
                volumes[code] = volume
        if set(states.values()) - {"observed", "provisional"}:
            record["reason"] = "data_quality"
            continue
        # Baselines must already have been frozen before this session.
        floor, minimum = row["price_floor"], row["min_volume"]
        if not (numeric(floor) and floor > 0 and numeric(minimum) and minimum > 0
                and instant(row["baseline_at"]) < opening):
            raise ValueError("invalid candidate baseline")
        record["snapshot"] = {f: row[f] for f in LIMITS}
        if not (row["price"]["value"] >= floor and volume >= minimum
                and row["foreign"]["value"] > 0 and row["institution"]["value"] > 0):
            record["status"] = "rejected"
            continue
        record["status"] = "qualified"
        tick = row.get("next_tick")
        state = quality("price", tick, opening, min(close, asof), historical=True)
        if state == "observed":
            at, known = instant(tick["at"]), instant(tick["known_at"])
            # Historical replay uses latency at receipt, not age at report generation.
            if tick.get("ticker") != code:
                state = "wrong_tick"
            elif not signal < at <= known < close or known - signal > timedelta(seconds=10):
                state = "outside_fill_window"
            else:
                state = "observed"
                price = tick["value"] * (1 + slip / 10000)
                cost = price * (1 + fee / 10000)
                if not numeric(cost):
                    raise ValueError("invalid virtual cost")
                record.update(status="virtual_buy", tick_at=at.isoformat(), fill_at=known.isoformat(),
                              reference_krw=tick["value"], unit_price_krw=price,
                              unit_cost_krw=cost)
                filled.add(sid)
        record["tick_quality"] = state
    return dict(kind="kr_virtual_report_v1", asof=asof.isoformat(), fee_bps=fee,
                slip_bps=slip, events=results)


if __name__ == "__main__":
    print(json.dumps(replay(json.load(sys.stdin)), allow_nan=False, indent=2))
