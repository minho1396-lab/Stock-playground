"""Run MinhoBot's public-data US stock paper-trading update."""

import logging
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
    logging.info(
        "미국주식 봇 실행 시작: AI_ENABLED=%s, GEMINI_MODEL=%s",
        is_ai_enabled(),
        resolve_gemini_model(),
    )
    try:
        account = run_daily_update(strategy_mode="tv_modern")
    except Exception:
        logging.getLogger(__name__).exception("미국주식 가상투자 일일 업데이트 실패")
        return 1

    logging.info(
        "미국주식 가상계좌 업데이트 완료: 기준일=%s 현금=$%.2f 보유=%d 평가자산=$%.2f AI심사=%d건",
        account["last_updated_date"] or "시작일 이전",
        account["cash"],
        len(account["holdings"]),
        account["history"][-1]["equity"] if account["history"] else account["cash"],
        len(account.get("ai_decisions", [])),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
