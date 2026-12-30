"""Cron entry point. Idle ticks use only the standard library and read-only account state."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import swing_lab as lab


def main(job, market):
    os.umask(0o077)
    load_dotenv(Path(__file__).with_name(".env"))
    lab.paper_only()
    if market not in lab.FILES:
        raise ValueError("Unknown market")
    path = lab.DATA/lab.FILES[market]
    account = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if job=="train":
        from learning_arena import run
        from strategy_experiment import experiment
        run(market)
        experiment(market)
        return
    if job=="retrain":
        from learning_arena import train
        train(market)
        return
    if job=="experiment":
        from strategy_experiment import experiment
        experiment(market)
        return
    if job=="import":
        lab.archive(market,account,import_old=True)
        return
    if job=="review":
        from swing_review import review
        review(market)
        return
    if job!="tick":
        raise ValueError("Unknown task")
    now = datetime.now(ZoneInfo("America/New_York" if market=="US" else "Asia/Seoul"))
    clock = 100*now.hour+now.minute
    from session_watch import regular
    if not regular(market,now):
        return
    if market=="UPBIT":
        from run_upbit_bot import main as launch
        sys.argv = [sys.argv[0],"--monitor"]
    else:
        if now.weekday()>=5 or not ((930<=clock<1600) if market=="US" else (900<=clock<1530)):
            return
        if market=="US":
            from run_us_paper_bot import main as launch
            sys.argv = [sys.argv[0],"--session"]
        else:
            from run_paper_bot import main as launch
    if launch():
        raise RuntimeError("Paper job stopped")


if __name__=="__main__":
    main(*sys.argv[1:])
