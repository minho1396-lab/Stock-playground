from app import TRADINGVIEW_ECONOMIC_CALENDAR_HTML


def test_tradingview_economic_calendar_uses_official_direct_widget():
    html = TRADINGVIEW_ECONOMIC_CALENDAR_HTML

    assert "embed-widget-events.js" in html
    assert '"colorTheme": "light"' in html
    assert '"isTransparent": true' in html
    assert '"width": "100%"' in html
    assert '"height": "460"' in html
    assert '"locale": "kr"' in html
    assert '"importanceFilter": "0,1"' in html
    assert '"countryFilter": "us,kr,jp,eu,cn"' in html
    assert "onerror=" not in html
    assert "경제 캘린더를 사용할 수 없습니다" not in html
    assert "background: transparent" in html
    assert "overflow: hidden" in html
