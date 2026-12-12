class KiwoomAdapter:
    async def submit_order(self, action: str, symbol: str, amount_usd: float) -> None:
        raise RuntimeError(
            "Live orders are not implemented. Verify the official Kiwoom API "
            "specification and account permissions before enabling them."
        )
