from datetime import datetime, timedelta

import pytest

from intraday_signals import Bar, FiveMinuteBarBuilder, is_intraday_bounce


def test_five_minute_builder_aggregates_ticks_and_closes_previous_bar():
    builder = FiveMinuteBarBuilder()
    start = datetime(2026, 12, 12, 9, 0)

    assert builder.add_tick(start, 100.0, 10.0) is None
    assert builder.add_tick(start + timedelta(minutes=2), 103.0, 5.0) is None
    completed = builder.add_tick(start + timedelta(minutes=5), 102.0, 8.0)

    assert completed == Bar(start, 100.0, 103.0, 100.0, 103.0, 15.0)


def test_five_minute_builder_ignores_out_of_order_ticks():
    builder = FiveMinuteBarBuilder()
    start = datetime(2026, 12, 12, 9, 5)
    builder.add_tick(start, 100.0, 1.0)

    assert builder.add_tick(start - timedelta(minutes=5), 90.0, 100.0) is None
    assert builder.add_tick(start + timedelta(minutes=5), 101.0, 1.0) == Bar(
        start, 100.0, 100.0, 100.0, 100.0, 1.0
    )


def test_bounce_requires_rsi_recovery_bullish_bar_and_volume_surge():
    closes = [100.0] * 15 + [99.0, 98.0, 97.0, 96.0, 99.0]
    bars = [
        Bar(
            start=datetime(2026, 12, 12, 9, 0) + timedelta(minutes=5 * index),
            open=close - 0.5,
            high=close + 1.0,
            low=close - 1.0,
            close=close,
            volume=100.0,
        )
        for index, close in enumerate(closes)
    ]
    bars[-1] = Bar(
        start=bars[-1].start,
        open=96.5,
        high=100.0,
        low=96.0,
        close=99.0,
        volume=250.0,
    )

    assert is_intraday_bounce(bars)


def test_bounce_rejects_non_bullish_bar():
    bars = [
        Bar(
            start=datetime(2026, 12, 12, 9, 0) + timedelta(minutes=5 * index),
            open=100.0 + index,
            high=102.0 + index,
            low=99.0 + index,
            close=101.0 + index,
            volume=100.0,
        )
        for index in range(20)
    ]
    bars[-1] = Bar(
        start=bars[-1].start,
        open=120.0,
        high=121.0,
        low=118.0,
        close=119.0,
        volume=1000.0,
    )

    assert not is_intraday_bounce(bars)


@pytest.mark.parametrize(
    ("price", "volume"),
    [(0.0, 1.0), (1.0, -1.0)],
)
def test_builder_rejects_invalid_tick(price, volume):
    with pytest.raises(ValueError):
        FiveMinuteBarBuilder().add_tick(datetime(2026, 12, 12, 9, 0), price, volume)
