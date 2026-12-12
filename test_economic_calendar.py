from datetime import date

from economic_calendar import EconomicCalendarError, parse_investing_calendar


def test_parse_calendar_keeps_three_star_events_in_kst_week():
    html = """
    <table>
      <thead><tr>
        <th>Time</th><th>Cur.</th><th>Event</th><th>Imp.</th>
        <th>Actual</th><th>Forecast</th><th>Previous</th>
      </tr></thead>
      <tbody>
        <tr data-event-datetime="2026-12-15 08:30:00">
          <td>08:30</td><td><span title="United States">USD</span></td>
          <td>Inflation rate</td>
          <td><i class="grayFullBullishIcon"></i><i class="grayFullBullishIcon"></i><i class="grayFullBullishIcon"></i></td>
          <td>3.1%</td><td>3.0%</td><td>2.9%</td>
        </tr>
        <tr data-event-datetime="2026-12-16 09:00:00">
          <td>09:00</td><td><span title="United States">USD</span></td>
          <td>Low impact event</td>
          <td><i class="grayFullBullishIcon"></i><i class="grayFullBullishIcon"></i></td>
          <td></td><td>—</td><td>—</td>
        </tr>
        <tr data-event-datetime="2026-12-21 09:00:00">
          <td>09:00</td><td><span title="United States">USD</span></td>
          <td>Next week event</td>
          <td><i class="grayFullBullishIcon"></i><i class="grayFullBullishIcon"></i><i class="grayFullBullishIcon"></i></td>
          <td></td><td>—</td><td>—</td>
        </tr>
      </tbody>
    </table>
    """

    events = parse_investing_calendar(html, today=date(2026, 12, 14))

    assert len(events) == 1
    assert events[0]["발표 시각(KST)"] == "2026-12-15 08:30"
    assert events[0]["국가"] == "United States (USD)"
    assert events[0]["실제(Actual)"] == "3.1%"


def test_parse_calendar_rejects_missing_calendar_table():
    try:
        parse_investing_calendar("<html><body>No data</body></html>")
    except EconomicCalendarError as exc:
        assert "표 형식" in str(exc)
    else:
        raise AssertionError("Expected a calendar parsing error")
