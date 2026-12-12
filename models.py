from pydantic import BaseModel, Field


class WebhookEvent(BaseModel):
    secret: str
    action: str = Field(pattern="^(BUY|SELL)$")
    symbol: str = Field(min_length=1, max_length=20)
    price: float | None = None
    source: str = "tradingview"
    event_id: str | None = Field(default=None, min_length=1, max_length=160)


class OrderResult(BaseModel):
    accepted: bool
    dry_run: bool
    reason: str
    duplicate: bool = False
