from datetime import date

import pytest

from rate_spread import US_SERIES, parse_fred_rate_csv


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


def test_rate_spread_figure_has_light_theme_and_complete_hover_values():
    import pandas as pd

    from app import _build_rate_spread_figure

    history = pd.DataFrame(
        {
            "날짜": pd.to_datetime(["2026-11-01", "2026-12-01"]),
            "한국 단기금리": [2.5, 2.4],
            "미국 연방기금 실효금리": [3.8, 3.7],
            "한-미 스프레드": [-1.3, -1.3],
        }
    )

    figure = _build_rate_spread_figure(history)

    assert figure.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert figure.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert len(figure.data) == 4
    assert figure.data[0].fill == "tozeroy"
    assert figure.data[0].line.color == "#F04452"
    assert figure.data[0].line.shape == "spline"
    assert figure.data[1].line.color == "#3182F6"
    assert figure.data[2].line.color == "#3182F6"
    assert "한국 금리" in figure.data[2].hovertemplate
    assert "미국 금리" in figure.data[2].hovertemplate
    assert "한-미 스프레드" in figure.data[2].hovertemplate
    assert figure.layout.font.color == "#191F28"
    assert figure.layout.yaxis.showgrid is False
