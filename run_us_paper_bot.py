"""Run MinhoBot's public-data US stock paper-trading update."""

import logging

from us_paper_trader import run_daily_update


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        account = run_daily_update(strategy_mode="tv_modern")
    except Exception:
        logging.getLogger(__name__).exception("미국주식 가상투자 일일 업데이트 실패")
        return 1

    logging.info(
        "미국주식 가상계좌 업데이트 완료: 기준일=%s 현금=$%.2f 보유=%d 평가자산=$%.2f",
        account["last_updated_date"] or "시작일 이전",
        account["cash"],
        len(account["holdings"]),
        account["history"][-1]["equity"] if account["history"] else account["cash"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
