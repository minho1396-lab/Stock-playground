"""Async facade wrapping the official Kiwoom Securities REST API adapter."""

from __future__ import annotations

import asyncio

from broker_adapters import BrokerOrderResponse, KiwoomBrokerAdapter


class KiwoomAdapter:
    def __init__(self, client: KiwoomBrokerAdapter | None = None) -> None:
        self.client = client or KiwoomBrokerAdapter()

    async def submit_order(
        self,
        action: str,
        symbol: str,
        amount_usd: float,
        *,
        price: float | None = None,
    ) -> BrokerOrderResponse:
        sym = symbol.strip().upper()
        if sym.isdigit() and len(sym) == 6:
            unit_price = float(price or 0.0)
            qty = max(1, int(amount_usd // unit_price)) if unit_price > 0 else 1
            return await asyncio.to_thread(
                self.client.submit_kr_order,
                ticker=sym,
                side=action,
                quantity=qty,
                price=unit_price,
            )
        unit_price = float(price or amount_usd)
        qty = max(1, int(amount_usd // unit_price)) if unit_price > 0 else 1
        return await asyncio.to_thread(
            self.client.submit_us_order,
            ticker=sym,
            side=action,
            quantity=qty,
            price=unit_price,
        )
