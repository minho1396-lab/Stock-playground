"""Run MinhoBot's public-data Upbit 15m scalping (or swing) trading update."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from ai_decider import is_ai_enabled, resolve_gemini_model
from upbit_paper_trader import run_daily_update


def main() -> int:
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    bot_mode = os.getenv("UPBIT_BOT_MODE", "scalp").strip().lower() or "scalp"
    logging.info(
        "업비트 코인 봇 실행 시작: MODE=%s, AI_ENABLED=%s, GEMINI_MODEL=%s",
        bot_mode,
        is_ai_enabled(),
        resolve_gemini_model(),
    )
    try:
        account = run_daily_update(strategy_mode=bot_mode)
    except Exception:
        logging.getLogger(__name__).exception("업비트 코인 봇 업데이트 실패")
        return 1

    logging.info(
        "업비트 코인 봇 완료: 모드=%s 기준봉=%s 현금=%.2f원 보유=%d 평가자산=%.2f원 AI심사=%d건",
        bot_mode,
        account.get("last_scalp_bar") or account["last_updated_date"] or "시작일 이전",
        account["cash"],
        len(account["holdings"]),
        account["history"][-1]["equity"] if account["history"] else account["cash"],
        len(account.get("ai_decisions", [])),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
