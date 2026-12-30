"""Shared execution-log schema for paper-trading accounts."""

from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any


def record_trade_event(
    account: dict[str, Any],
    *,
    side: str,
    ticker: str,
    name: str,
    price: float,
    quantity: float,
    fee_tax: float,
    reason: str,
    realized_pnl: float | None = None,
    return_pct: float | None = None,
    event_time: datetime | None = None,
    trade_date: str | None = None,
) -> None:
    kst = ZoneInfo("Asia/Seoul")
    ts = (
        event_time.astimezone(kst)
        if (event_time is not None and event_time.tzinfo is not None)
        else (event_time.replace(tzinfo=kst) if event_time is not None else datetime.now(kst))
    )
    account.setdefault("trade_logs", []).append(
        {
            "timestamp": ts.isoformat(timespec="microseconds"),
            "trade_date": trade_date,
            "side": side,
            "ticker": ticker,
            "name": name,
            "fill_price": round(float(price), 8),
            "quantity": round(float(quantity), 8),
            "amount": round(float(price) * float(quantity), 2),
            "fee_tax": round(float(fee_tax), 2),
            "reason": reason,
            "realized_pnl": (
                round(float(realized_pnl), 2) if realized_pnl is not None else None
            ),
            "return_pct": (
                round(float(return_pct), 4) if return_pct is not None else None
            ),
        }
    )
