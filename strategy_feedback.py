"""Realized-outcome summaries for GPT Astra decisions.

These summaries are evidence for later policy calibration. Only fully closed positions inform later reviews.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def summarize_gpt_shadow_outcomes(accounts: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Group completed trades by Astra's saved entry verdict (legacy field name retained)."""
    grouped: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"pnl": 0.0, "notional": 0.0, "gpt_score": None, "gpt_approved": False, "chunks": 0}
    )
    for market, account in accounts:
        for trade in completed_legs(account):
            astra = trade.get("astra_decision") or trade.get("gpt_shadow")
            if not isinstance(astra, dict) or astra.get("status") != "ok":
                continue
            key = (
                market,
                str(trade.get("learning_id") or f"{trade.get('ticker')}:{trade.get('buy_date')}:{trade.get('buy_price')}"),
                "승인" if astra.get("approved") else "거절",
            )
            row = grouped[key]
            row["date"] = max(row.get("date", ""), str(trade.get("sell_date", "")))
            row["pnl"] += float(trade.get("realized_pnl") or 0.0)
            row["notional"] += float(trade.get("buy_price") or 0.0) * float(trade.get("shares") or 0.0)
            row["gpt_score"] = astra.get("score")
            row["gpt_approved"] = bool(astra.get("approved"))
            row["chunks"] += 1

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (market, _learning_id, verdict), data in grouped.items():
        if data["notional"] <= 0:
            continue
        data["return_pct"] = data["pnl"] / data["notional"] * 100.0
        buckets[(market, verdict)].append(data)

    result: list[dict[str, Any]] = []
    for (market, verdict), trades in sorted(buckets.items()):
        wins = sum(float(t["return_pct"]) > 0 for t in trades)
        gross_profit = sum(max(0.0, float(t["pnl"])) for t in trades)
        gross_loss = abs(sum(min(0.0, float(t["pnl"])) for t in trades))
        result.append(
            {
                "시장": market,
                "GPT 진입 판정": verdict,
                "완료 표본": len(trades),
                "승률": round(wins / len(trades) * 100.0, 1),
                "평균 순수익률": round(sum(float(t["return_pct"]) for t in trades) / len(trades), 2),
                "손익비(PF)": round(gross_profit / gross_loss, 2) if gross_loss else None,
                "실현 손익 합": round(sum(float(t["pnl"]) for t in trades), 2),
            }
        )
    return result


def suggest_gpt_score_threshold(
    accounts: list[tuple[str, dict[str, Any]]], *, market: str, minimum_samples: int = 40
) -> dict[str, Any] | None:
    """Suggest (never apply) an Astra score cutoff after holding-period-purged chronological validation.

    Strictly requires non-overlapping holding periods across the split boundary:
      - train:      sell_date < split_date
      - validation: buy_date >= split_date
    Trades missing buy_date or sell_date are excluded (unverified) rather than leaking across splits.
    """
    grouped: dict[str, dict[str, Any]] = {}
    for bot_market, account in accounts:
        if bot_market != market:
            continue
        for trade in completed_legs(account):
            astra = trade.get("astra_decision") or trade.get("gpt_shadow")
            if not isinstance(astra, dict) or astra.get("status") != "ok" or astra.get("score") is None:
                continue
            buy_dt = str(trade.get("buy_date") or "").strip()
            sell_dt = str(trade.get("sell_date") or "").strip()
            if not buy_dt or not sell_dt:
                continue
            key = str(trade.get("learning_id") or f"{trade.get('ticker')}:{buy_dt}:{trade.get('buy_price')}")
            row = grouped.setdefault(
                key,
                {
                    "pnl": 0.0,
                    "notional": 0.0,
                    "score": int(astra["score"]),
                    "buy_date": buy_dt,
                    "date": sell_dt,
                },
            )
            row["buy_date"] = min(row["buy_date"], buy_dt)
            row["date"] = max(row["date"], sell_dt)
            row["pnl"] += float(trade.get("realized_pnl") or 0.0)
            row["notional"] += float(trade.get("buy_price") or 0.0) * float(trade.get("shares") or 0.0) + float(trade.get("buy_fee") or 0.0)
    samples = [r for r in grouped.values() if r["notional"] > 0 and r["buy_date"] <= r["date"]]
    samples.sort(key=lambda r: (r["date"], r["buy_date"]))
    if len(samples) < minimum_samples:
        return None
    for row in samples:
        row["return_pct"] = row["pnl"] / row["notional"] * 100.0
    split_at = int(len(samples) * 0.7)
    split_date = samples[split_at]["date"]
    # Strictly purge any trade whose holding window straddles split_date
    train = [r for r in samples if r["date"] < split_date]
    validation = [r for r in samples if r["buy_date"] >= split_date]
    purged_overlap = len(samples) - len(train) - len(validation)
    if len(train) < 12 or len(validation) < 8:
        return {
            "market": market,
            "status": "insufficient_validation",
            "samples": len(samples),
            "purged_overlap": purged_overlap,
        }
    baseline = sum(r["return_pct"] for r in validation) / len(validation)
    candidates: list[tuple[float, int, int]] = []
    for threshold in range(40, 86, 5):
        selected = [r for r in train if r["score"] >= threshold]
        if len(selected) < 12:
            continue
        avg = sum(r["return_pct"] for r in selected) / len(selected)
        candidates.append((avg, threshold, len(selected)))
    if not candidates:
        return None
    _, threshold, train_n = max(candidates)
    validation_selected = [r for r in validation if r["score"] >= threshold]
    if len(validation_selected) < max(8, int(len(validation) * 0.25)):
        return {
            "market": market,
            "status": "insufficient_validation",
            "samples": len(samples),
            "threshold": threshold,
            "purged_overlap": purged_overlap,
        }
    validated_avg = sum(r["return_pct"] for r in validation_selected) / len(validation_selected)
    validated_lift = validated_avg - baseline
    return {
        "market": market,
        "status": "validated_candidate" if validated_lift > 0 else "no_improvement",
        "threshold": threshold,
        "samples": len(samples),
        "purged_overlap": purged_overlap,
        "train_selected": train_n,
        "validation_selected": len(validation_selected),
        "validation_avg_return_pct": round(validated_avg, 2),
        "baseline_avg_return_pct": round(baseline, 2),
        "validation_lift_pct_points": round(validated_lift, 2),
    }

def completed_legs(account: dict[str, Any]):
    """Do not train on the first half of a still open position."""
    open_ids = {p.get("learning_id") for p in account.get("holdings", {}).values() if p.get("learning_id")}
    for leg in account.get("closed_trades", account.get("trades", [])) or []:
        if leg.get("learning_id") not in open_ids:
            yield leg


def outcome_context(market: str, account: dict[str, Any]) -> dict[str, Any]:
    """Recompute on each review from the locked account, net of fees and partial exits."""
    import math
    samples = {}
    for trade in completed_legs(account):
        key = trade.get("learning_id")
        entry = trade.get("gpt_shadow") or {}
        if not key or not entry.get("approved") or entry.get("status") != "ok":
            continue
        if market == "UPBIT" and trade.get("strategy") != "swing":
            continue
        cost = float(trade.get("buy_price") or 0) * float(trade.get("shares") or 0) + float(trade.get("buy_fee") or 0)
        pnl = trade.get("realized_pnl")
        if cost <= 0 or pnl is None or not math.isfinite(cost + float(pnl)):
            continue
        row = samples.setdefault(key, {"cost": 0., "net": 0., "exit": "", "day": "", "score": entry.get("score")})
        row["cost"] += cost
        row["net"] += float(pnl)
        sell_d = str(trade.get("sell_date") or "")
        if sell_d >= row["day"]:
            row["day"] = sell_d
            row["exit"] = trade.get("reason") or "기타"
    recent = sorted(samples.values(), key=lambda x: x["day"])[-100:]
    out = {"closed": len(recent), "market": market}
    if len(recent) < 10:
        return out
    def stats(rows):
        return {"n": len(rows), "win_pct": round(100 * sum(t["net"] > 0 for t in rows) / len(rows), 1),
                "mean_net_pct": round(100 * sum(t["net"]/t["cost"] for t in rows) / len(rows), 2)}
    out.update(stats(recent))
    for label, group in [("entry_75plus", [t for t in recent if (t["score"] or 0) >= 75]),
                         ("entry_below75", [t for t in recent if (t["score"] or 0) < 75])]:
        if len(group) >= 5:
            out[label] = stats(group)
    out["by_exit"] = {label: stats(group) for label in sorted({t["exit"] for t in recent})
                      if len(group := [t for t in recent if t["exit"] == label]) >= 5}
    if len(samples) >= 40:
        data = account
        if market == "UPBIT":
            data = {**account, "closed_trades": [t for t in completed_legs(account) if t.get("strategy") == "swing"]}
        suggestion = suggest_gpt_score_threshold([(market, data)], market=market)
        if suggestion and suggestion["status"] == "validated_candidate":
            out["holdout_observation"] = suggestion
    return out
