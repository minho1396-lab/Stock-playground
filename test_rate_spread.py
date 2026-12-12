from datetime import date

import pytest

from rate_spread import KOREA_SERIES, US_SERIES, parse_fred_rate_csv


def test_parse_fred_csv_returns_recent_rates_and_spread():
    rows = [
        "observation_date,FEDFUNDS,IRSTCI01KRM156N",
        "2024-01-01,5.33,3.50",
        "2025-01-01,4.33,3.00",
        "2026-01-01,3.50,2.50",
        "2026-02-01,.,2.40",
        "2026-03-01,3.25,2.25",
    ]

    result = parse_fred_rate_csv(
        "\n".join(rows),
        today=date(2026, 3, 15),
    )

    assert result.korea_rate == pytest.approx(2.25)
    assert result.us_rate == pytest.approx(3.25)
    assert result.spread == pytest.approx(-1.0)
    assert result.observation_date == "2026-03"
    assert len(result.history) == 3


def test_parse_fred_csv_rejects_missing_series():
    content = f"observation_date,{US_SERIES}\n2026-01-01,3.5\n"

    with pytest.raises(ValueError, match="필요한 금리 계열"):
        parse_fred_rate_csv(content, today=date(2026, 1, 15))
