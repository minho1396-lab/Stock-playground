"""Pure-Python 5-minute bar aggregation and swing-trigger evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import fmean


@dataclass(frozen=True)
class Bar:
    start: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class FiveMinuteBarBuilder:
    def __init__(self) -> None:
        self._current: Bar | None = None

    @staticmethod
    def _bucket(timestamp: datetime) -> datetime:
        return timestamp.replace(
            minute=(timestamp.minute // 5) * 5,
            second=0,
            microsecond=0,
        )

    def add_tick(
        self, timestamp: datetime, price: float, volume: float
    ) -> Bar | None:
        if price <= 0.0 or volume < 0.0:
            raise ValueError("가격은 양수, 체결량은 0 이상이어야 합니다.")

        bucket = self._bucket(timestamp)
        if self._current is None:
            self._current = Bar(bucket, price, price, price, price, volume)
            return None
        if bucket < self._current.start:
            return None
        if bucket == self._current.start:
            current = self._current
            self._current = Bar(
                start=current.start,
                open=current.open,
                high=max(current.high, price),
                low=min(current.low, price),
                close=price,
                volume=current.volume + volume,
            )
            return None

        completed = self._current
        self._current = Bar(bucket, price, price, price, price, volume)
        return completed


def _wilder_rsi(closes: list[float], length: int = 14) -> list[float | None]:
    result: list[float | None] = [None] * len(closes)
    if len(closes) <= length:
        return result

    changes = [closes[index] - closes[index - 1] for index in range(1, len(closes))]
    average_gain = fmean(max(change, 0.0) for change in changes[:length])
    average_loss = fmean(max(-change, 0.0) for change in changes[:length])

    def current_rsi(gain: float, loss: float) -> float:
        if loss == 0.0:
            return 100.0 if gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    result[length] = current_rsi(average_gain, average_loss)
    for index in range(length, len(changes)):
        average_gain = (average_gain * (length - 1) + max(changes[index], 0.0)) / length
        average_loss = (average_loss * (length - 1) + max(-changes[index], 0.0)) / length
        result[index + 1] = current_rsi(average_gain, average_loss)
    return result


def is_intraday_bounce(
    bars: list[Bar],
    rsi_pullback_max: float = 45.0,
    volume_multiple: float = 1.2,
) -> bool:
    if not 0.0 <= rsi_pullback_max <= 100.0:
        raise ValueError("RSI 기준은 0~100 사이여야 합니다.")
    if volume_multiple <= 0.0:
        raise ValueError("거래량 배수는 0보다 커야 합니다.")
    if len(bars) < 20:
        return False

    rsi_values = _wilder_rsi([bar.close for bar in bars])
    current_rsi = rsi_values[-1]
    previous_rsi = rsi_values[-2]
    prior_five_rsi = rsi_values[-6:-1]
    if current_rsi is None or previous_rsi is None:
        return False
    if any(value is None for value in prior_five_rsi):
        return False

    current = bars[-1]
    previous_five = bars[-6:-1]
    average_volume = fmean(bar.volume for bar in previous_five)
    had_pullback = min(value for value in prior_five_rsi if value is not None) <= rsi_pullback_max
    bullish_reversal = current.close > current.open and current_rsi > previous_rsi
    volume_expansion = current.volume > average_volume * volume_multiple
    return had_pullback and bullish_reversal and volume_expansion
