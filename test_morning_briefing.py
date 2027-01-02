"""Comprehensive synthetic & edge-case tests for independent 06:00 KST Morning Briefing."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import morning_briefing as mb

KST = ZoneInfo("Asia/Seoul")
VALID_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"
VALID_GROUP_ID = "-1001234567890"
PERSONAL_CHAT_ID = "987654321"


class _FakeResp:
    def __init__(self, *, status_code: int = 200, text: str = "", json_data=None):
        self.status_code = status_code
        self._json = json_data
        if json_data is not None and not text:
            self.text = json.dumps(json_data, ensure_ascii=False)
        else:
            self.text = text
        self.content = self.text.encode("utf-8")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        if self._json is not None:
            return self._json
        return json.loads(self.text)


def test_wilder_rsi14_math_and_nasdaq100_classification_and_fallback():
    # Canonical Wilder RSI(14) test (Wilder 1978 textbook reference series -> ~70.46)
    wilder_closes = [
        44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
        45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
    ]
    # Independent exact Wilder (1978) reference calculation
    deltas = [wilder_closes[i] - wilder_closes[i - 1] for i in range(1, len(wilder_closes))]
    ag = sum(max(d, 0.0) for d in deltas[:14]) / 14.0
    al = sum(max(-d, 0.0) for d in deltas[:14]) / 14.0
    assert mb.compute_wilder_rsi(wilder_closes[:15], period=14) == pytest.approx(100.0 - 100.0 / (1.0 + ag / al), abs=0.01)
    assert mb.compute_wilder_rsi(wilder_closes[:15], period=14) == pytest.approx(70.46, abs=0.1)
    for d in deltas[14:]:
        ag = (ag * 13.0 + max(d, 0.0)) / 14.0
        al = (al * 13.0 + max(-d, 0.0)) / 14.0
    assert mb.compute_wilder_rsi(wilder_closes, period=14) == pytest.approx(100.0 - 100.0 / (1.0 + ag / al), abs=0.01)

    # Edge cases: too short, monotonic rise, monotonic drop
    assert mb.compute_wilder_rsi([100.0] * 14, period=14) is None
    assert mb.compute_wilder_rsi(np.linspace(100.0, 200.0, 25), period=14) == 100.0
    assert mb.compute_wilder_rsi(np.linspace(200.0, 100.0, 25), period=14) == 0.0

    # Case A: oversold <=30, 30~33, normal, and missing ticker
    idx = pd.date_range("2026-11-01", periods=30, freq="B")
    # Build deterministic series with known RSI ranges
    s_le30 = np.linspace(150.0, 80.0, 30)  # RSI ~ 0
    # Alternating +0.43 / -1.0 steps ending on +0.43 land strictly inside 30 < RSI <= 33 (~31.4)
    s_mid31 = [100.0]
    for i in range(29):
        s_mid31.append(s_mid31[-1] + (0.43 if i % 2 == 0 else -1.0))
    s_mid31 = np.array(s_mid31, dtype=float)
    s_high = np.linspace(100.0, 160.0, 30)  # RSI ~ 100
    df = pd.DataFrame({"AAA": s_le30, "BBB": s_mid31, "CCC": s_high, "SHORT": [np.nan] * 20 + [10.0] * 10}, index=idx)
    res_a = mb.compute_nasdaq100_rsi_scan(["AAA", "BBB", "CCC", "SHORT", "MISSING"], close_frame=df)
    assert res_a["collected"] == 3
    assert res_a["missing_count"] == 2
    assert set(res_a["missing_tickers"]) == {"SHORT", "MISSING"}
    assert [r["ticker"] for r in res_a["rsi_le_30"]] == ["AAA"]
    assert [r["ticker"] for r in res_a["rsi_30_33"]] == ["BBB"]
    assert res_a["bottom5_fallback"] == []
    assert res_a["as_of_date"] == idx[-1].strftime("%Y-%m-%d")

    # Case B: NO ticker <=33 -> must populate bottom5_fallback with exact lowest 5
    df_all_hi = pd.DataFrame(
        {
            f"T{i}": np.linspace(100.0, 110.0 + i * 10.0, 30) + np.sin(np.arange(30)) * (2.5 - i * 0.2)
            for i in range(7)
        },
        index=idx,
    )
    res_b = mb.compute_nasdaq100_rsi_scan([f"T{i}" for i in range(7)], close_frame=df_all_hi)
    assert res_b["rsi_le_30"] == []
    assert res_b["rsi_30_33"] == []
    assert len(res_b["bottom5_fallback"]) == 5
    rsis = [r["rsi14"] for r in res_b["bottom5_fallback"]]
    assert rsis == sorted(rsis)


def test_gwacheon_weather_kma_parse_and_missing_fallback():
    kma_cur_html = """
    <html><body>
      <span>01.02.(토) 05:40</span><span>기온:</span><span>-6.2</span><span>℃</span>
      <span>체감(-10.5℃)</span>
      <span>해당지역에</span><span>한파주의보</span><span>발효중</span>
      <span>초미세먼지</span><span>(PM2.5)</span><span>18</span><span>㎍/m³</span><span>보통</span>
      <span>미세먼지</span><span>(PM10)</span><span>31</span><span>㎍/m³</span><span>보통</span>
    </body></html>
    """
    kma_fct_html = """
    <html><body>
      <span>오늘</span><span>오전</span><span>맑음</span><span>오후</span><span>구름많음</span>
      <span>최저 :</span><span>-10℃</span><span>최고 :</span><span>-2℃</span>
      <span>오전 강수확률</span><span>0%</span><span>오후 강수확률</span><span>20%</span>
      <span>내일</span><span>오전</span><span>맑음</span><span>오후</span><span>한때 눈</span>
      <span>최저 :</span><span>-11℃</span><span>최고 :</span><span>-1℃</span>
      <span>오전 강수확률</span><span>0%</span><span>오후 강수확률</span><span>60%</span>
    </body></html>
    """

    class _FakeSess:
        def get(self, url, **_kw):
            if "current-weather.do" in url:
                return _FakeResp(text=kma_cur_html)
            if "digital-forecast.do" in url:
                return _FakeResp(text=kma_fct_html)
            return _FakeResp(status_code=500)

    w = mb.fetch_gwacheon_weather(session=_FakeSess(), now_kst=datetime(2027, 1, 2, 6, 0, tzinfo=KST))
    assert w["location"] == "경기도 과천시"
    assert w["source"] == "기상청·에어코리아"
    assert w["observed_at"] == "01.02.(토) 05:40 KST"
    assert w["current_temp_c"] == -6.2
    assert w["feels_like_c"] == -10.5
    assert w["today_min_c"] == -10.0
    assert w["today_max_c"] == -2.0
    assert w["today_rain_prob_pct"] == 20.0
    assert w["pm10"] == 31.0 and w["pm10_grade"] == "보통"
    assert w["pm25"] == 18.0 and w["pm25_grade"] == "보통"
    assert "한파주의보" in w["warnings"]
    assert "한때 눈" in w["tomorrow_summary"] and "60%" in w["tomorrow_summary"]

    # All providers fail -> graceful 미확인, never crashes or fabricates values
    class _BrokenSess:
        def get(self, *_a, **_kw):
            raise RuntimeError("network down")

    w_err = mb.fetch_gwacheon_weather(session=_BrokenSess(), now_kst=datetime(2027, 1, 2, 6, 0, tzinfo=KST))
    assert w_err["ok"] is False
    assert w_err["current_temp_c"] is None
    assert w_err["pm10"] is None
    assert w_err["observed_at"] == "미확인"


def test_us_regular_vs_extended_separation_and_config_watchlist(tmp_path, monkeypatch):
    # Config file + env override for watchlist
    cfg_path = tmp_path / "morning_briefing_config.json"
    cfg_path.write_text(json.dumps({"watchlist": ["AAPL", "MSFT"]}), encoding="utf-8")
    monkeypatch.delenv("BRIEFING_WATCHLIST", raising=False)
    assert mb.load_briefing_config(cfg_path)["watchlist"] == ["AAPL", "MSFT"]

    monkeypatch.setenv("BRIEFING_WATCHLIST", "tsla, apps, nvda")
    assert mb.load_briefing_config(cfg_path)["watchlist"] == ["TSLA", "APPS", "NVDA"]

    # Verify daily regular return uses last 2 regular closes (not 5d chartPreviousClose) + separate post-market
    d1_ts = int(datetime(2026, 12, 30, 16, 0, tzinfo=mb.NY_TZ).timestamp())
    d2_ts = int(datetime(2026, 12, 31, 16, 0, tzinfo=mb.NY_TZ).timestamp())
    post_start = d2_ts
    post_end = d2_ts + 4 * 3600
    post_print = d2_ts + 3600

    class _YahooSess:
        def get(self, url, params=None, **_kw):
            params = params or {}
            if params.get("interval") == "1d":
                return _FakeResp(
                    json_data={
                        "chart": {
                            "result": [
                                {
                                    "meta": {"regularMarketPrice": 400.0, "regularMarketTime": d2_ts, "chartPreviousClose": 350.0},
                                    "timestamp": [d1_ts, d2_ts],
                                    "indicators": {"quote": [{"close": [390.0, 400.0]}]},
                                }
                            ]
                        }
                    }
                )
            return _FakeResp(
                json_data={
                    "chart": {
                        "result": [
                            {
                                "meta": {
                                    "currentTradingPeriod": {
                                        "regular": {"start": d2_ts - 23400, "end": d2_ts},
                                        "post": {"start": post_start, "end": post_end},
                                        "pre": {"start": d2_ts - 40000, "end": d2_ts - 23400},
                                    }
                                },
                                "timestamp": [d2_ts - 600, post_print],
                                "indicators": {"quote": [{"close": [400.0, 404.0]}]},
                            }
                        ]
                    }
                }
            )

    q = mb._fetch_yahoo_regular_and_extended("TSLA", session=_YahooSess(), include_extended=True)
    assert q["regular_price"] == 400.0
    assert q["regular_change_pct"] == pytest.approx((400.0 - 390.0) / 390.0 * 100.0, abs=0.01)
    assert q["regular_trade_date"] == "2026-12-31"
    assert q["extended_session"] == "애프터마켓"
    assert q["extended_price"] == 404.0
    assert q["extended_change_pct"] == 1.0


def test_kr_holiday_late_open_and_night_vs_day_futures_distinction():
    class _NaverDaySess:
        def get(self, url, **_kw):
            if "/KOSPI/basic" in url:
                return _FakeResp(json_data={"closePrice": "5,177.80", "compareToPreviousClosePrice": "-60.64", "fluctuationsRatio": "-1.16", "localTradedAt": "2026-12-30T15:30:00+09:00"})
            if "/KOSDAQ/basic" in url:
                return _FakeResp(json_data={"closePrice": "779.11", "compareToPreviousClosePrice": "17.31", "fluctuationsRatio": "2.27", "localTradedAt": "2026-12-30T15:30:00+09:00"})
            if "/FUT/basic" in url:
                return _FakeResp(json_data={"closePrice": "785.45", "compareToPreviousClosePrice": "-17.00", "fluctuationsRatio": "-2.12", "localTradedAt": "2026-12-30T15:34:59+09:00"})
            if "/FUT/integration" in url:
                return _FakeResp(json_data={"totalInfos": [{"code": "accumulatedTradingVolume", "value": "76,967"}]})
            return _FakeResp(status_code=404)

    # Saturday 2027-01-02 -> weekend closed, next trading day 2027-01-04 (10:00 late open!)
    sat_kr = mb.fetch_kr_market_and_futures(session=_NaverDaySess(), now_kst=datetime(2027, 1, 2, 6, 0, tzinfo=KST))
    assert "주말 휴장" in sat_kr["schedule_note"]
    assert "2027-01-04" in sat_kr["next_open_note"] and "10:00" in sat_kr["next_open_note"]
    # Daytime futures print MUST NOT be misrepresented as night futures
    assert sat_kr["night_futures"]["available"] is False
    assert sat_kr["day_futures"]["volume"] == 76967.0

    # Monday 2027-01-04 -> late open 10:00~15:30 KST
    mon_kr = mb.fetch_kr_market_and_futures(session=_NaverDaySess(), now_kst=datetime(2027, 1, 4, 6, 0, tzinfo=KST))
    assert "10:00~15:30" in mon_kr["schedule_note"]


def test_full_9_sections_format_length_limits_no_private_leak_and_idempotent_dispatch(tmp_path):
    synthetic_data = {
        "generated_at_kst": "2027.01.02 06:00 KST",
        "run_date": "2027-01-02",
        "weekday_kr": "토",
        "weather": {
            "location": "경기도 과천시",
            "source": "기상청·에어코리아",
            "observed_at": "01.02.(토) 05:40 KST",
            "current_temp_c": -6.0,
            "feels_like_c": -10.2,
            "today_min_c": -10.0,
            "today_max_c": -2.0,
            "today_rain_prob_pct": 10.0,
            "today_sky": "맑음",
            "pm10": 32.0,
            "pm10_grade": "보통",
            "pm25": 18.0,
            "pm25_grade": "보통",
            "warnings": ["한파영향예보"],
            "tomorrow_summary": "-11℃~-1℃ · 오전 맑음 → 오후 한때 눈 (강수확률 최대 60%)",
        },
        "us": {
            "source": "Yahoo Finance",
            "latest_trade_date": "2026-12-31",
            "indices": [
                {"symbol": "^IXIC", "label": "나스닥", "regular_price": 24493.17, "regular_change_pct": -1.12},
                {"symbol": "^GSPC", "label": "S&P 500", "regular_price": 7265.61, "regular_change_pct": -0.78},
                {"symbol": "^DJI", "label": "다우존스", "regular_price": 49520.78, "regular_change_pct": -0.54},
                {"symbol": "^SOX", "label": "필라델피아 반도체(SOX)", "regular_price": 9339.92, "regular_change_pct": -1.85},
                {"symbol": "^VIX", "label": "VIX", "regular_price": 17.69, "regular_change_pct": 6.20},
            ],
            "macro_aux": [
                {"symbol": "^TNX", "label": "미 10년물 국채금리", "unit": "%", "regular_price": 4.42, "regular_change_pct": 0.91},
                {"symbol": "KRW=X", "label": "원/달러 환율", "unit": "원", "regular_price": 1445.5, "regular_change_pct": 0.35},
                {"symbol": "CL=F", "label": "WTI 유가", "unit": "$", "regular_price": 71.25, "regular_change_pct": 1.15},
                {"symbol": "EWY", "label": "MSCI Korea ETF(EWY)", "unit": "$", "regular_price": 61.20, "regular_change_pct": -0.95, "regular_trade_date": "2026-12-31"},
            ],
            "watchlist": [
                {
                    "symbol": "TSLA",
                    "regular_price": 389.99,
                    "regular_change_pct": -1.02,
                    "regular_trade_date": "2026-12-31",
                    "extended_session": "애프터마켓",
                    "extended_price": 389.60,
                    "extended_change_pct": -0.10,
                    "extended_time_kst": "01.01 09:59 KST",
                    "news": [{"title": "Tesla delivery preview", "source": "Reuters", "published_kst": "01.02 03:10 KST", "link": "https://example.com/tsla"}],
                },
                {
                    "symbol": "APPS",
                    "regular_price": 7.59,
                    "regular_change_pct": -5.01,
                    "regular_trade_date": "2026-12-31",
                    "extended_session": None,
                    "extended_price": None,
                    "extended_change_pct": None,
                    "extended_time_kst": "미확인",
                    "news": [],
                },
                {
                    "symbol": "NVDA",
                    "regular_price": 134.85,
                    "regular_change_pct": -2.10,
                    "regular_trade_date": "2026-12-31",
                    "extended_session": "애프터마켓",
                    "extended_price": 135.20,
                    "extended_change_pct": 0.26,
                    "extended_time_kst": "01.01 09:58 KST",
                    "news": [{"title": "NVIDIA AI chip demand update", "source": "CNBC", "published_kst": "01.02 04:00 KST", "link": "https://example.com/nvda"}],
                },
            ],
        },
        "kr": {
            "kospi": {"price": 5177.80, "change_pct": -1.16, "source": "네이버 증권", "traded_at": "2026-12-30 15:30 KST"},
            "kosdaq": {"price": 779.11, "change_pct": 2.27, "source": "네이버 증권", "traded_at": "2026-12-30 15:30 KST"},
            "day_futures": {"price": 785.45, "change_pct": -2.12, "volume": 76967.0, "source": "네이버 증권", "traded_at": "2026-12-30 15:34 KST"},
            "night_futures": {"available": False, "note": "무료 야간 파생 시세 미제공"},
            "today_date": "2027-01-02",
            "schedule_note": "주말 휴장 (주말)",
            "next_open_note": "다음 개장일: 2027-01-04(월) · 10:00 개장",
        },
        "fear_greed": {
            "score": 40.7,
            "previous_close": 40.8,
            "change": -0.1,
            "rating_kr": "공포",
            "updated_kst": "2027-01-01 10:00 KST",
            "source": "CNN Business Fear & Greed",
            "cnn_news": [{"title": "Markets cool on year-end profit taking", "link": "https://example.com/cnn"}],
        },
        "global_news": [
            {"title": "Fed minutes signal patience on rates", "source": "Reuters", "published_kst": "01.02 02:00 KST", "link": "https://example.com/fed"},
            {"title": "Chipmakers pull back on yield rise", "source": "CNBC", "published_kst": "01.02 03:00 KST", "link": "https://example.com/semi"},
        ],
        "calendar": {
            "source": "TradingView Economic Calendar (★★★ 고중요도)",
            "checked_kst": "2027-01-02 06:00 KST",
            "overnight": [{"country": "US", "title": "Initial Jobless Claims", "time_kst": "01.01 22:30 KST", "actual": "215K", "forecast": "220K", "previous": "218K"}],
            "today": [],
            "upcoming": [{"country": "US", "title": "ISM Manufacturing PMI", "time_kst": "01.06 00:00 KST", "forecast": "55", "previous": "55.4"}],
        },
        "nasdaq100_rsi": {
            "source": "Yahoo Finance 일봉 종가 (Wikipedia Nasdaq-100)",
            "method": "일봉 종가 기준 Wilder RSI(14)",
            "as_of_date": "2026-12-31",
            "total_constituents": 100,
            "collected": 99,
            "missing_count": 1,
            "missing_tickers": ["XYZ"],
            "rsi_le_30": [{"ticker": "INTC", "rsi14": 27.45, "close": 19.80, "change_pct": -2.1}],
            "rsi_30_33": [{"ticker": "MCHP", "rsi14": 31.80, "close": 57.10, "change_pct": -1.2}],
            "bottom5_fallback": [],
        },
        "crypto": {
            "source": "Upbit 공개 API · Yahoo Finance(USD)",
            "observed_kst": "2027-01-02 05:59 KST",
            "btc": {"krw": 135_000_000.0, "usd": 93_500.0, "change_24h_pct": 1.45},
            "eth": {"krw": 4_850_000.0, "usd": 3_350.0, "change_24h_pct": -0.62},
            "upbit_breadth": {"advancers": 82, "decliners": 60, "unchanged": 8, "total": 150},
            "upbit_top_volume": [{"market": "KRW-BTC", "name": "비트코인", "change_24h_pct": 1.45}],
            "news": [{"source": "Cointelegraph", "title": "Bitcoin holds key support", "published_kst": "01.02 04:20 KST", "link": "https://example.com/btc"}],
        },
    }

    msgs = mb.format_briefing_messages(synthetic_data)
    assert len(msgs) == 3
    assert all(len(m) <= 3800 for m in msgs)
    joined = "\n".join(msgs)

    # All 9 sections (0~8) rendered cleanly
    for marker in ("0️⃣ 과천시 오늘의 날씨", "1️⃣ 미국 증시 마감", "2️⃣ 관심 종목 동향", "3️⃣ 국내 증시 및 야간 선물", "4️⃣ CNN Fear & Greed", "5️⃣ 미국·글로벌 주요 뉴스", "6️⃣ 주요 경제 일정", "7️⃣ 국내 주목 테마·종목", "8️⃣ 나스닥100 과매도 & 코인 동향"):
        assert marker in joined
    # Strict separation checks + honest missing flags + original links + no buy rec
    assert "정규장(2026-12-31)" in joined and "애프터마켓 $389.60" in joined
    assert "APPS" in joined and "시간외 미확인" in joined
    assert "야간 코스피200 선물: 미확인" in joined
    assert "24시간 등락률 기준" in joined and "🔴▲ 24h +1.45%" in joined
    assert "🔵▼ -1.12%" in joined
    assert "수집 99/100종목 (미수집 1개)" in joined
    assert "https://example.com/tsla" in joined and "https://example.com/fed" in joined
    assert "매수 추천 아님" in joined and "투자 권유 아님" in joined
    assert "실계좌" in joined  # explicit disclaimer only, no actual account keys/balances

    # Idempotent dispatch: blocks personal chat_id, handles 429 retry, skips duplicate on same run_date
    bad_disp = mb.MorningBriefingDispatcher(db_path=tmp_path / "b1.sqlite3", token=VALID_TOKEN, group_chat_id=PERSONAL_CHAT_ID)
    assert bad_disp.send_briefing("2027-01-02", msgs, pause_seconds=0)["status"] == "config_error"

    sent_payloads: list[tuple[str, str]] = []
    flaky_once = [True]

    def fake_group_send(token: str, gid: str, text: str):
        if flaky_once[0]:
            flaky_once[0] = False
            return "retry", None, 0, "HTTP 429"
        sent_payloads.append((gid, text))
        return "sent", 500 + len(sent_payloads), None, "ok"

    db_path = tmp_path / "briefing.sqlite3"
    disp = mb.MorningBriefingDispatcher(db_path=db_path, token=VALID_TOKEN, group_chat_id=VALID_GROUP_ID, sender=fake_group_send)
    r1 = disp.send_briefing("2027-01-02", msgs, pause_seconds=0)
    assert r1["ok"] is True and r1["status"] == "sent" and r1["sent"] == 3
    assert len(sent_payloads) == 3

    # Re-run on same day (even after fresh restart) -> duplicate skipped with 0 sends!
    disp_restarted = mb.MorningBriefingDispatcher(db_path=db_path, token=VALID_TOKEN, group_chat_id=VALID_GROUP_ID, sender=fake_group_send)
    r2 = disp_restarted.send_briefing("2027-01-02", msgs, pause_seconds=0)
    assert r2["ok"] is True and r2["status"] == "duplicate_skipped"
    assert len(sent_payloads) == 3
