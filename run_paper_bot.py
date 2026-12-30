"""Run MinhoBot's daily paper-trading update from cron or manually."""

import logging
from pathlib import Path

from dotenv import load_dotenv

from ai_decider import is_ai_enabled, resolve_gemini_model
from paper_trader import run_daily_update


def main() -> int:
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.info(
        "한국주식 봇 실행 시작: AI_ENABLED=%s, GEMINI_MODEL=%s",
        is_ai_enabled(),
        resolve_gemini_model(),
    )
    import os
    from live_executor import load_broker_ledger
    if (os.getenv("LIVE_TRADING","false").lower()!="false" or os.getenv("TRADING_KILL_SWITCH","false").lower()!="false"
            or load_broker_ledger().get("kill_switch")):
        return 1
    try:
        account = run_daily_update(strategy_mode="swing_3d")
    except Exception:
        logging.getLogger(__name__).exception("MinhoBot 일일 업데이트 실패")
        return 1

    logging.info(
        "가상계좌 업데이트 완료: 기준일=%s 현금=%.0f원 보유=%d 평가자산=%.0f원 AI심사=%d건",
        account["last_updated_date"] or "시작일 이전",
        account["cash"],
        len(account["holdings"]),
        account["history"][-1]["equity"] if account["history"] else account["cash"],
        len(account.get("ai_decisions", [])),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
