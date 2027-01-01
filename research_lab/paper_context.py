"""Point-in-time evidence for an independent, paper-only Astra input pair."""
from .swing_replay import timestamp, experience, receipt, check, digest, HORIZONS


def paired_input(report, decision, horizon):
    check(horizon in HORIZONS[report["market"]])
    query_time=timestamp(decision["at"])
    check(timestamp(report["asof"])<query_time)
    query=receipt(decision,report["market"],report["strategy"],query_time)
    train=[]
    for key,stored in report["decisions"].items():
        vote=receipt(stored["receipt"],report["market"],report["strategy"],timestamp(report["asof"]))
        check(key==vote["id"])
        lab=stored["labels"][str(horizon)]
        if lab["status"]!="mature":
            continue
        check(timestamp(lab["available"])<=timestamp(report["asof"]))
        train.append(dict(vote,h=horizon,status=lab["status"],net=lab["net"],available=timestamp(lab["available"])))
    memo=experience(train,dict(query,h=horizon))
    # Whitelist only numeric fields and hashes. Never send recorded messages or a final decision.
    base=dict(symbol=digest(query["ticker"]),market=query["market"],strategy=digest(query["strategy"]),
              version=digest(query["version"]),regime=digest(query["regime"]),h=horizon,
              features=query["x"],probability=query["score"],asof=query_time.isoformat())
    return dict(without=base,with_memory=dict(base,memory=memo) if memo["eligible"] else base,
                evidence=memo,report_id=report["sha"])


def match_receipts(pair, receipts):
    """Accept only pre-recorded shadow responses to exactly these two frozen prompts."""
    check(pair["evidence"]["eligible"] and set(receipts)=={"without","with_memory"})
    plain,augmented=(receipts[k] for k in ("without","with_memory"))
    for key,value in receipts.items():
        check(value["input_sha"]==digest(pair[key]) and value["mode"]=="paper")
        check(timestamp(value["requested"])>=timestamp(pair[key]["asof"]))
        check(timestamp(value["requested"])<=timestamp(value["received"])<=timestamp(value["cutoff"]))
        check(type(value["approved"]) is bool)
    check(all(plain[k]==augmented[k] for k in ("model","prompt","cutoff","seed","decision_id")))
    return dict(plain=plain["approved"],memory=augmented["approved"],source=pair["report_id"])
