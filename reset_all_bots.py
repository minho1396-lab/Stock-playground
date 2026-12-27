"""Reset all 3 MinhoBot paper accounts (KR, US, Upbit) to clean 2026-01-01 initial state.

Usage:
    python reset_all_bots.py
    python reset_all_bots.py --keep-ledger
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from live_executor import (
    DEFAULT_LEDGER_PATH,
    _empty_ledger,
    _ledger_lock,
    _save_broker_ledger,
    load_broker_ledger,
)
from paper_trader import DEFAULT_DATA_PATH as KR_DEFAULT_PATH, reset_account as reset_kr_account
from upbit_paper_trader import DEFAULT_DATA_PATH as UPBIT_DEFAULT_PATH, reset_account as reset_upbit_account
from us_paper_trader import DEFAULT_DATA_PATH as US_DEFAULT_PATH, reset_account as reset_us_account


def reset_all_bot_accounts(
    *,
    kr_path: str | Path = KR_DEFAULT_PATH,
    us_path: str | Path = US_DEFAULT_PATH,
    upbit_path: str | Path = UPBIT_DEFAULT_PATH,
    ledger_path: str | Path | None = DEFAULT_LEDGER_PATH,
    reset_ledger: bool = True,
) -> dict[str, Any]:
    """Reset KR, US, and Upbit paper trading accounts cleanly to their initial capital & START_DATE."""
    # Preserve user's Upbit AI filter mode preference (regime_cache vs per_trade) across resets
    saved_ai_mode: str | None = None
    up_p = Path(upbit_path)
    if up_p.exists():
        try:
            old_upbit = json.loads(up_p.read_text(encoding="utf-8"))
            if isinstance(old_upbit, dict) and old_upbit.get("scalp_ai_mode") in {"regime_cache", "per_trade"}:
                saved_ai_mode = str(old_upbit["scalp_ai_mode"])
        except (OSError, json.JSONDecodeError):
            pass

    kr_acc = reset_kr_account(kr_path)
    us_acc = reset_us_account(us_path)
    upbit_acc = reset_upbit_account(upbit_path)

    if saved_ai_mode:
        from upbit_realtime_scalper import set_scalp_ai_mode

        set_scalp_ai_mode(saved_ai_mode, upbit_path)
        upbit_acc["scalp_ai_mode"] = saved_ai_mode

    ledger_reset_done = False
    if reset_ledger and ledger_path is not None:
        lp = Path(ledger_path)
        with _ledger_lock(lp):
            prev = load_broker_ledger(lp) if lp.exists() else _empty_ledger()
            fresh = _empty_ledger()
            fresh["kill_switch"] = bool(prev.get("kill_switch", False))
            _save_broker_ledger(fresh, lp)
            ledger_reset_done = True

    return {
        "kr": {"start_date": kr_acc["start_date"], "cash": kr_acc["cash"], "holdings": len(kr_acc["holdings"])},
        "us": {"start_date": us_acc["start_date"], "cash": us_acc["cash"], "holdings": len(us_acc["holdings"])},
        "upbit": {
            "start_date": upbit_acc["start_date"],
            "cash": upbit_acc["cash"],
            "holdings": len(upbit_acc["holdings"]),
            "ai_mode": saved_ai_mode or "regime_cache",
        },
        "ledger_reset": ledger_reset_done,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reset all 3 MinhoBot accounts to clean 2026-01-01 baseline.")
    parser.add_argument(
        "--keep-ledger",
        action="store_true",
        help="Keep broker_order_ledger.json intact instead of clearing dry-run order logs.",
    )
    args = parser.parse_args(argv)
    summary = reset_all_bot_accounts(reset_ledger=not args.keep_ledger)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
