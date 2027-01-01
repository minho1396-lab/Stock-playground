"""Run on a frozen point-in-time JSON export, never on a writable broker account."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

from .swing_replay import digest, check, timestamp
from .swing_validation import evaluate, RULES, VERSION


def source_version():
    root=Path(__file__).resolve().parent
    files=[root/n for n in ("swing_validation.py","swing_replay.py","swing_split.py","shadow_rank.py",
                            "astra_memory.py","offline_feedback.py","kr_intraday_replay.py")]
    files += [root.parent/"learning_arena.py",root.parent/"quant_ml_engine.py"]
    return digest({p.name:p.read_text(encoding="utf8") for p in files})


def protocol(data):
    return dict(rules=RULES,version=VERSION,source=source_version(),
                config={k:data[k] for k in ("market","strategy","kind","boundaries","calendar_version","policy","closes")})


def write_new(path, obj):
    blob=json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,default=encode).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as file:
        file.write(blob)


def encode(value):
    if isinstance(value,datetime):
        return value.isoformat()
    if hasattr(value,"item"):
        return value.item()
    raise TypeError(type(value).__name__)


def run(data, folder, *, freeze=False, final=False, now=None):
    """One independent release per preregistered holdout. No production output paths."""
    now=now or datetime.now(timezone.utc)
    spec=protocol(data)
    uid=digest(spec)
    base=folder/uid
    gate=timestamp(data["boundaries"][2])
    check(timestamp(data["asof"])<=now)
    # Freeze the exact pre-holdout universe, features and observations, not future replies.
    def prefix(d):
        past=[r for r in d["events"] if timestamp(r["at"])<gate]
        quotes=[q for q in d["bars"] if timestamp(q["known_at"])<gate]
        return digest(dict(events=past,bars=quotes))
    if freeze:
        check(timestamp(data["asof"])<gate and now<gate and not final)
        check(all(timestamp(r["at"])<=timestamp(data["asof"]) for r in data["events"]))
        write_new(base/"plan.json",dict(spec=spec,prior=prefix(data),frozen=now.isoformat()))
        return uid
    if final:
        plan=json.loads((base/"plan.json").read_text(encoding="utf8"))
        check(plan["prior"]==prefix(data))
        check(digest(plan["spec"])==uid and timestamp(plan["frozen"])<gate)
        check(timestamp(data["asof"])>=timestamp(data["boundaries"][-1]))
    report=evaluate(data)
    report["protocol_id"]=uid
    report["frozen"]=final
    report["return_claim"]=False
    if not final or data["kind"]=="synthetic":
        for card in report["horizons"].values():
            card["proposal"]={"local":"retain","memory":"retain"}
    # Full receipts live only in the private artifact. The UI reads numeric aggregates.
    check(all(timestamp(e["at"])<=timestamp(data["asof"]) for e in data["events"]))
    # The source export and private artifacts are reproducible without a working data directory.
    frozen=base/("input-"+report["sha"]+".json")
    if not frozen.exists():
        write_new(frozen,data)
    check(digest(json.loads(frozen.read_text(encoding="utf8")))==report["sha"])
    write_new(base/("holdout.json" if final else report["sha"]+".json"),report)
    display={k:v for k,v in report.items() if k!="decisions"}
    for card in display["horizons"].values():
        card["shadow"].pop("candidates",None)
        for fold in card["folds"]:
            fold["model_available"]=bool(fold.pop("model",None))
            fold["context_count"]=sum(v["memory"]["eligible"] for v in fold.pop("contexts"))
    write_new(base/("sealed-summary.json" if final else "summary-"+report["sha"]+".json"),display)
    return uid


def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--freeze",action="store_true")
    group.add_argument("--final",action="store_true")
    args=p.parse_args()
    data=json.loads(args.snapshot.read_text(encoding="utf8"))
    root=Path.home()/".mv-review"/"swing"
    print(run(data,root,freeze=args.freeze,final=args.final))


if __name__=="__main__":
    main()
