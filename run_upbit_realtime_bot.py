"""24/7 Hybrid Real-Time WebSocket Upbit Crypto Scalper Daemon.

Usage:
  - 24/7 daemon mode (default):
      python run_upbit_realtime_bot.py
  - Timed dry-run verification (e.g. 15 seconds live WebSocket test):
      python run_upbit_realtime_bot.py --duration 15
  - Single synchronous hybrid snapshot cycle:
      python run_upbit_realtime_bot.py --once
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from dotenv import load_dotenv

from ai_decider import is_ai_enabled, resolve_gemini_model
from upbit_realtime_scalper import (
    RealtimeScalpConfig,
    UpbitRealtimeScalper,
    get_effective_scalp_ai_mode,
    run_hybrid_once_sync,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MinhoBot 24/7 Upbit Hybrid Real-Time Scalper")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single synchronous hybrid snapshot cycle and exit.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional run duration in seconds (for local live WebSocket verification).",
    )
    parser.add_argument(
        "--ai-mode",
        choices=["regime_cache", "per_trade"],
        default=None,
        help="Override Gemini AI filter mode for this run.",
    )
    return parser.parse_args(argv)


async def _run_daemon(duration: float | None, ai_mode_override: str | None) -> int:
    cfg = RealtimeScalpConfig.from_environment(ai_mode_override=ai_mode_override)
    scalper = UpbitRealtimeScalper(cfg)

    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, scalper.stop)
        except (NotImplementedError, RuntimeError):
            # Windows ProactorEventLoop does not support add_signal_handler
            signal.signal(sig, lambda *_args: scalper.stop())

    status = await scalper.run_forever(duration_seconds=duration)
    logging.info(
        "업비트 실시간 스캘퍼 종료: 수신틱=%s 감시종목=%s 진입=%s 청산=%s AI모드=%s",
        status.get("ticks_received", 0),
        status.get("watched_count", 0),
        status.get("entries_session", 0),
        status.get("exits_session", 0),
        status.get("ai_mode", cfg.ai_mode),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    import os
    from live_executor import load_broker_ledger
    import swing_lab as lab

    if os.getenv("UPBIT_BOT_MODE", "swing").strip().lower() != "scalp":
        return 0
    # Strict fail-closed paper-only gate: never start when live trading or kill switch is active
    try:
        lab.paper_only()
    except RuntimeError as exc:
        logging.error("실시간 스캘퍼 기동 차단(paper_only): %s", exc)
        return 1
    if load_broker_ledger().get("kill_switch"):
        logging.error("실시간 스캘퍼 기동 차단: kill_switch 활성 상태")
        return 1
    args = _parse_args(argv)
    eff_ai_mode = args.ai_mode or get_effective_scalp_ai_mode()
    logging.info(
        "업비트 실시간 하이브리드 코인 봇 부팅: AI_ENABLED=%s, AI_MODE=%s, GEMINI_MODEL=%s",
        is_ai_enabled(),
        eff_ai_mode,
        resolve_gemini_model(),
    )
    if args.once:
        res = run_hybrid_once_sync(ai_mode=args.ai_mode)
        acct = res["account"]
        logging.info(
            "업비트 하이브리드 1회 스캔 완료: AI모드=%s 후보=%d 진입=%d 청산=%d 현금=%.2f원 보유=%d",
            res["ai_mode"],
            res["candidates_found"],
            len(res["entries"]),
            len(res["exits"]),
            acct["cash"],
            len(acct["holdings"]),
        )
        return 0
    try:
        return asyncio.run(_run_daemon(args.duration, args.ai_mode))
    except KeyboardInterrupt:
        logging.info("사용자 중단(Ctrl+C)으로 실시간 코인 봇을 안전 종료했습니다.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
