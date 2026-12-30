"""Run MinhoBot's public-data US stock mid/long-term swing trading update."""

import logging
import os
import sys
from datetime import datetime,time
from zoneinfo import ZoneInfo
from pathlib import Path

from dotenv import load_dotenv

from ai_decider import is_ai_enabled, resolve_gemini_model
from us_paper_trader import run_daily_update


def main() -> int:
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    intraday = "--session" in sys.argv
    prepare = "--prepare" in sys.argv
    now = datetime.now(ZoneInfo("America/New_York"))
    if prepare and not time(6) <= now.time()<time(9,30):
        return 0
    if intraday and (now.weekday()>=5 or not time(9,30)<=now.time()<time(16)):
        return 0
    from live_executor import load_broker_ledger
    if (os.getenv("LIVE_TRADING","false").lower() != "false" or
            os.getenv("TRADING_KILL_SWITCH","false").lower()!="false" or load_broker_ledger().get("kill_switch")):
        return 1
    us_mode = "swing_daily"
    logging.info(
        "미국주식 봇 실행 시작: MODE=%s, AI_ENABLED=%s, GEMINI_MODEL=%s",
        us_mode,
        is_ai_enabled(),
        resolve_gemini_model(),
    )
    try:
        account = run_daily_update(strategy_mode=us_mode,intraday=intraday,prepare=prepare)
    except Exception:
        logging.getLogger(__name__).exception("미국주식 가상투자 일일 업데이트 실패")
        return 1

    logging.info(
        "미국주식 가상계좌 업데이트 완료: 모드=%s 기준일=%s 현금=$%.2f 보유=%d 평가자산=$%.2f AI심사=%d건",
        us_mode,
        account["last_updated_date"] or "시작일 이전",
        account["cash"],
        len(account["holdings"]),
        account["history"][-1]["equity"] if account["history"] else account["cash"],
        len(account.get("ai_decisions", [])),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
