import asyncio

import pandas as pd
import pytest

import ai_decider
from broker_adapters import (
    KISBrokerAdapter,
    KiwoomBrokerAdapter,
    OrderGuard,
    RiskGuardConfig,
    UpbitBrokerAdapter,
    encode_hs256_jwt,
    resolve_stock_broker,
)
from kiwoom_adapter import KiwoomAdapter
from paper_trader import update_account as update_kr_account
from upbit_paper_trader import update_account as update_coin_account
from us_paper_trader import update_account as update_us_account


class _FakeGeminiResp:
    def __init__(self, text: str):
        self._text = text

    def raise_for_status(self):
        pass

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self._text}]}}]}


class _FakeAsyncClient:
    def __init__(self, text: str, **kwargs):
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def post(self, url, headers, json):
        return _FakeGeminiResp(self._text)


def test_structured_ai_candidate_evaluation_approves_and_rejects(monkeypatch):
    monkeypatch.setenv("AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        ai_decider.httpx,
        "AsyncClient",
        lambda **kwargs: _FakeAsyncClient(
            '```json\n{"decision":"APPROVE","score":84,"reason":"수급 및 손익비 우수"}\n```',
            **kwargs,
        ),
    )

    approved = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US",
            action="BUY",
            symbol="NVDA",
            name="엔비디아",
            price=140.0,
            stop_price=134.0,
            target_price=152.0,
            tv_score=82,
        )
    )
    assert approved.approved is True
    assert approved.score == 84
    assert "수급" in approved.reason

    # Below min_score threshold is rejected safely
    low_score = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US",
            action="BUY",
            symbol="NVDA",
            name="엔비디아",
            price=140.0,
            min_score=90,
        )
    )
    assert low_score.approved is False
    assert "점수 미달" in low_score.reason


def test_quant_ai_structured_works_without_gemini_key(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("AI_ENABLED", "false")
    import numpy as np

    dates = pd.bdate_range(end="2026-12-23", periods=80)
    closes = np.linspace(100.0, 145.0, 80)
    opens = closes - 0.5
    highs = closes + 1.0
    lows = opens - 1.0
    vols = np.full(80, 1_500_000.0)
    ohlcv = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )

    decision = ai_decider.evaluate_trade_candidate_sync(
        market="US",
        action="BUY",
        symbol="NVDA",
        name="엔비디아",
        price=145.0,
        stop_price=139.0,
        target_price=160.0,
        force=True,
        ohlcv=ohlcv,
        allow_local_fallback=True,
        model_dir=tmp_path,
    )
    assert decision.model == "quant-ai-v2"
    assert decision.score is not None and decision.score >= 60
    assert decision.approved is True
    assert decision.details is not None
    assert len(decision.details["checklist"]) == 7
    assert decision.details["rr_ratio"] == pytest.approx(2.5)

    # Inverted stop/target must be safely rejected
    bad = ai_decider.evaluate_quant_ai_structured(
        market="US",
        action="BUY",
        symbol="NVDA",
        name="엔비디아",
        price=145.0,
        stop_price=155.0,
        target_price=130.0,
        ohlcv=ohlcv,
    )
    assert bad.approved is False
    assert bad.score <= 25


def test_ai_pre_buy_filter_blocks_and_logs_across_all_three_bots(tmp_path):
    approve_fn = lambda **kwargs: ai_decider.AIDecision(True, 85, "AI 승인", "gemini-2.5-flash")
    reject_fn = lambda **kwargs: ai_decider.AIDecision(False, 32, "변동성 과다 거절", "gemini-2.5-flash")

    # 1. US Bot: Rejected candidate is NOT bought, decision is logged
    us_path = tmp_path / "us.json"
    us_cands = pd.DataFrame(
        [
            {
                "ticker": "NVDA",
                "name": "엔비디아",
                "current_price": 100.0,
                "stop_price": 94.0,
                "target_price": 112.0,
                "dollar_volume": 1e9,
            }
        ]
    )
    us_rej = update_us_account("20261216", us_cands, {}, data_path=us_path, ai_evaluator=reject_fn)
    assert "NVDA" not in us_rej["holdings"]
    assert us_rej["ai_decisions"][-1]["approved"] is False
    assert us_rej["ai_decisions"][-1]["score"] == 32

    # 2. Coin Bot: Approved candidate is bought and records AI score
    coin_path = tmp_path / "coin.json"
    coin_cands = pd.DataFrame(
        [
            {
                "ticker": "KRW-SOL",
                "name": "솔라나",
                "current_price": 200_000.0,
                "stop_price": 185_000.0,
                "target_price": 230_000.0,
                "turnover_24h": 5e10,
            }
        ]
    )
    coin_ok = update_coin_account("20261216", coin_cands, {}, data_path=coin_path, ai_evaluator=approve_fn)
    assert "KRW-SOL" in coin_ok["holdings"]
    assert coin_ok["holdings"]["KRW-SOL"]["ai_score"] == 85
    assert "AI 85점" in coin_ok["trade_logs"][-1]["reason"]

    # 3. KR Bot: Approved candidate records AI score & reason
    kr_path = tmp_path / "kr.json"
    kr_cands = pd.DataFrame(
        [
            {
                "티커": "005930",
                "종목명": "삼성전자",
                "현재가": 80_000,
                "추천손절(-2ATR)": 76_000,
                "1차익절(+3ATR)": 86_000,
                "외인(억)": 120,
                "기관(억)": 80,
                "RSI14": 44.0,
            }
        ]
    )
    kr_ok = update_kr_account("20261216", kr_cands, api=None, data_path=kr_path, ai_evaluator=approve_fn)
    assert "005930" in kr_ok["holdings"]
    assert kr_ok["holdings"]["005930"]["ai_score"] == 85
    assert "AI 85점" in kr_ok["trade_logs"][-1]["reason"]


def test_upbit_and_kis_adapters_enforce_guards_and_dry_run():
    jwt_token = encode_hs256_jwt({"access_key": "k", "nonce": "n"}, "secret")
    assert len(jwt_token.split(".")) == 3

    # Kill-switch blocks orders immediately
    killed_guard = OrderGuard(RiskGuardConfig(live_trading=True, kill_switch=True))
    upbit_killed = UpbitBrokerAdapter("ak", "sk", guard=killed_guard)
    res_killed = upbit_killed.submit_market_order(market="KRW-BTC", side="BUY", krw_amount=50_000)
    assert res_killed.accepted is False
    assert "킬스위치" in res_killed.message

    # Notional cap blocks oversized orders
    cap_guard = OrderGuard(RiskGuardConfig(live_trading=False, max_order_krw=100_000, max_order_usd=150))
    upbit_cap = UpbitBrokerAdapter("", "", guard=cap_guard)
    res_over = upbit_cap.submit_market_order(market="KRW-BTC", side="BUY", krw_amount=150_000)
    assert res_over.accepted is False
    assert "한도" in res_over.message

    # Valid dry-run Upbit + KIS KR + KIS US orders pass cleanly
    dry_guard = OrderGuard(RiskGuardConfig(live_trading=False, max_order_krw=300_000, max_order_usd=500))
    upbit_dry = UpbitBrokerAdapter("", "", guard=dry_guard)
    u_ok = upbit_dry.submit_market_order(market="KRW-BTC", side="BUY", krw_amount=100_000)
    assert u_ok.accepted is True and u_ok.dry_run is True

    kis_dry = KISBrokerAdapter("", "", "1234567801", is_paper=True, guard=dry_guard)
    kr_ok = kis_dry.submit_kr_order(ticker="005930", side="BUY", quantity=2, price=80_000)
    assert kr_ok.accepted is True and kr_ok.dry_run is True and kr_ok.paper_account is True

    us_ok = kis_dry.submit_us_order(ticker="NVDA", side="BUY", quantity=2, price=140.0)
    assert us_ok.accepted is True and us_ok.dry_run is True and us_ok.raw["ORD_DVSN"] == "00"


def test_kis_live_paper_vts_order_calls_official_endpoints():
    calls = []

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    class FakeSession:
        def post(self, url, headers=None, json=None, timeout=10):
            calls.append((url, headers, json))
            if url.endswith("/oauth2/tokenP"):
                return FakeResp({"access_token": "tok-123", "expires_in": 3600})
            return FakeResp({"rt_cd": "0", "msg1": "모의주문 완료", "output": {"ODNO": "00012345"}})

    live_guard = OrderGuard(RiskGuardConfig(live_trading=True, max_order_krw=500_000, max_order_usd=500))
    kis = KISBrokerAdapter(
        "appk",
        "apps",
        "50123456-01",
        is_paper=True,
        guard=live_guard,
        session=FakeSession(),
    )
    res = kis.submit_kr_order(ticker="005930", side="BUY", quantity=1, price=80_000)
    assert res.accepted is True
    assert res.dry_run is False
    assert res.order_id == "00012345"
    assert calls[1][1]["tr_id"] == "VTTC0802U"


def test_kiwoom_rest_adapter_token_kr_us_orders_balance_and_async_facade(monkeypatch):
    monkeypatch.delenv("STOCK_BROKER", raising=False)
    assert resolve_stock_broker() == "KIWOOM"
    assert resolve_stock_broker("kis") == "KIS"

    # 1. Safe DRY RUN and risk guard enforcement
    dry_guard = OrderGuard(RiskGuardConfig(live_trading=False, max_order_krw=300_000, max_order_usd=500))
    kw_dry = KiwoomBrokerAdapter("", "", is_paper=True, guard=dry_guard)
    assert kw_dry.is_configured is False
    dry_kr = kw_dry.submit_kr_order(ticker="5930", side="BUY", quantity=2, price=80_000)
    assert dry_kr.accepted is True and dry_kr.dry_run is True and dry_kr.symbol == "005930"
    assert dry_kr.raw["trde_tp"] == "0" and dry_kr.raw["dmst_stex_tp"] == "KRX"

    dry_us = kw_dry.submit_us_order(ticker="nvda", side="SELL", quantity=1, price=145.5, exchange="NYSE")
    assert dry_us.accepted is True and dry_us.dry_run is True and dry_us.raw["stex_tp"] == "NY"

    # 2. Live OAuth2 token caching + KR/US orders & balance via mockapi.kiwoom.com
    calls = []

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    class FakeSession:
        def post(self, url, headers=None, json=None, timeout=10):
            calls.append((url, headers, json))
            if url.endswith("/oauth2/token"):
                return FakeResp({"token": "kw-tok-999", "expires_dt": "20991231235959", "return_code": 0})
            if url.endswith("/api/dostk/acnt"):
                return FakeResp({"return_code": "0", "return_msg": "국내잔고 정상조회"})
            if url.endswith("/api/us/acnt"):
                return FakeResp({"return_code": "0", "return_msg": "미국잔고 정상조회"})
            if url.endswith("/api/dostk/ordr"):
                return FakeResp({"return_code": "0", "return_msg": "키움 국내주문 완료", "ord_no": "KW-KR-001"})
            if url.endswith("/api/us/ordr"):
                return FakeResp({"return_code": "0", "return_msg": "키움 미국주문 완료", "ord_no": "KW-US-002"})
            raise AssertionError(f"Unexpected URL: {url}")

    live_guard = OrderGuard(RiskGuardConfig(live_trading=True, max_order_krw=500_000, max_order_usd=500))
    kw_live = KiwoomBrokerAdapter(
        "kw-app-key",
        "kw-app-secret",
        "8012-3456",
        is_paper=True,
        guard=live_guard,
        session=FakeSession(),
    )
    assert kw_live.is_configured is True
    assert kw_live.base_url == "https://mockapi.kiwoom.com"

    kr_bal = kw_live.get_kr_balance()
    assert kr_bal["return_code"] == "0"
    us_bal = kw_live.get_us_balance()
    assert us_bal["return_code"] == "0"

    kr_res = kw_live.submit_kr_order(ticker="005930", side="BUY", quantity=1, price=80_000)
    assert kr_res.accepted is True and kr_res.dry_run is False and kr_res.order_id == "KW-KR-001"

    us_res = kw_live.submit_us_order(ticker="NVDA", side="BUY", quantity=1, price=140.0)
    assert us_res.accepted is True and us_res.dry_run is False and us_res.order_id == "KW-US-002"

    # Async facade delegates cleanly for both KR and US
    facade = KiwoomAdapter(client=kw_live)
    async_res = asyncio.run(facade.submit_order("SELL", "005930", 160_000.0, price=80_000.0))
    assert async_res.accepted is True and async_res.order_id == "KW-KR-001"

    # OAuth2 token endpoint must be called ONLY ONCE (cached across all 5 subsequent requests)
    token_calls = [c for c in calls if c[0].endswith("/oauth2/token")]
    assert len(token_calls) == 1
    assert token_calls[0][1]["api-id"] == "au10001"
    api_ids = [c[1]["api-id"] for c in calls]
    assert api_ids == ["au10001", "kt00018", "ust21070", "kt10000", "ust20000", "kt10001"]


def test_gemini_latest_models_vertex_express_routing_fallback_and_multi_agent(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_DEEP_MODEL", raising=False)
    assert ai_decider.resolve_gemini_model() == "gemini-3.5-flash-lite"
    assert ai_decider.resolve_gemini_model(deep_analysis=True) == "gemini-3-flash-preview"

    # Both AQ.* and AIza* keys route cleanly to Gemini Developer API (configurable via GEMINI_API_BASE_URL)
    assert "generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent" in ai_decider._gemini_generate_url(
        "gemini-3.5-flash-lite", "AQ.example-key"
    )
    assert "generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent" in ai_decider._gemini_generate_url(
        "gemini-3.5-flash-lite", "AIzaExampleKey"
    )

    # First model returns 404 -> falls back automatically to gemini-3-flash-preview and parses 3-role consensus
    seen_urls: list[str] = []

    class _FallbackResp:
        def __init__(self, status_code: int, text: str = ""):
            self.status_code = status_code
            self._text = text

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": self._text}]}}]}

    class _FallbackClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, headers, json):
            seen_urls.append(url)
            if "gemini-3.5-flash-lite" in url:
                return _FallbackResp(404)
            return _FallbackResp(
                200,
                '{"decision":"APPROVE","score":86,"reason":"3역할 합의 통과",'
                '"agents":{"technical":{"verdict":"APPROVE","note":"추세 정배열"},'
                '"risk":{"verdict":"APPROVE","note":"손익비 2.1 양호"},'
                '"macro":{"verdict":"CAUTION","note":"환율 경계"}}}',
            )

    monkeypatch.setenv("AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-express-key")
    monkeypatch.setattr(ai_decider.httpx, "AsyncClient", lambda **kwargs: _FallbackClient())

    dec = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US",
            action="BUY",
            symbol="NVDA",
            name="엔비디아",
            price=140.0,
            stop_price=133.0,
            target_price=155.0,
        )
    )
    assert dec.approved is True
    assert dec.model == "gemini-3-flash-preview"
    assert len(seen_urls) == 2
    assert "generativelanguage.googleapis.com" in seen_urls[0]
    assert dec.details is not None
    assert len(dec.details["agent_consensus"]) == 3
    assert dec.details["agent_consensus"][0]["verdict"] == "APPROVE"


def test_kr_public_fallback_api_and_fast_candidate_adapter():
    import numpy as np
    from paper_trader import _KRPublicFallbackAPI, _adapt_fast_candidates_for_paper_bot

    dates = pd.bdate_range("2026-12-10", periods=10)
    sample = pd.DataFrame(
        {
            "open": np.linspace(70000, 79000, 10),
            "high": np.linspace(71000, 80000, 10),
            "low": np.linspace(69000, 78000, 10),
            "close": np.linspace(70500, 79500, 10),
            "volume": np.full(10, 1_000_000.0),
        },
        index=dates,
    )
    api = _KRPublicFallbackAPI(fetcher=lambda sym, tf: sample)
    assert api.latest_trade_date() == dates[-1].strftime("%Y%m%d")
    day_df = api.get_market_ohlcv("20261215", "20261215", "005930")
    assert list(day_df.columns) == ["시가", "고가", "저가", "종가"]
    assert float(day_df["종가"].iloc[-1]) > 0

    adapted = _adapt_fast_candidates_for_paper_bot(
        pd.DataFrame(
            [
                {
                    "티커": "005930",
                    "종목명": "삼성전자",
                    "현재가": 79500,
                    "추천손절": 75000,
                    "3일목표가": 86000,
                    "3일 외인(억)": 150.0,
                    "3일 기관(억)": 90.0,
                    "RSI(2)": 22.5,
                }
            ]
        )
    )
    assert {"추천손절(-2ATR)", "1차익절(+3ATR)", "외인(억)", "기관(억)", "RSI14"}.issubset(adapted.columns)


def test_gemini_free_tier_quota_guard_daily_cap_bot_reserve_and_cache(monkeypatch, tmp_path):
    ledger = tmp_path / "gemini_quota.json"
    monkeypatch.setenv("AI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.free-tier-test-key")
    monkeypatch.setenv("GEMINI_FREE_TIER_MODE", "true")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-pro-preview")  # paid-only -> must steer to free-tier safe model
    monkeypatch.setenv("GEMINI_DAILY_LIMIT", "4")
    monkeypatch.setenv("GEMINI_BOT_RESERVE", "2")
    monkeypatch.setenv("GEMINI_RPM_LIMIT", "10")
    monkeypatch.setenv("GEMINI_MIN_INTERVAL_SEC", "0")
    monkeypatch.setenv("GEMINI_CACHE_TTL_SECONDS", "1800")

    # Paid-only model automatically steered to free-tier safe default
    assert ai_decider.resolve_gemini_model() == "gemini-3.5-flash-lite"

    http_calls = {"count": 0}

    class _CountingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, headers, json):
            http_calls["count"] += 1
            return _FakeGeminiResp('{"decision":"APPROVE","score":82,"reason":"무료 API 정상 응답"}')

    monkeypatch.setattr(ai_decider.httpx, "AsyncClient", lambda **kwargs: _CountingClient())

    # 1. UI call #1 -> hits API (daily_used = 1/4)
    d1 = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US", action="BUY", symbol="NVDA", name="엔비디아",
            price=140.0, stop_price=133.0, target_price=156.0,
            allow_local_fallback=True, caller_source="UI", quota_ledger_path=ledger,
        )
    )
    assert d1.approved is True and http_calls["count"] == 1

    # 2. Exact repeat UI call -> served from 30m cache (0 extra API calls!)
    d1_cached = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US", action="BUY", symbol="NVDA", name="엔비디아",
            price=140.0, stop_price=133.0, target_price=156.0,
            allow_local_fallback=True, caller_source="UI", quota_ledger_path=ledger,
        )
    )
    assert d1_cached.approved is True and http_calls["count"] == 1
    assert (d1_cached.details or {}).get("cache_hit") is True

    # 3. UI call #2 (distinct symbol) -> hits API (daily_used = 2/4, remaining = 2 == bot_reserve!)
    d2 = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US", action="BUY", symbol="AAPL", name="애플",
            price=220.0, stop_price=210.0, target_price=245.0,
            allow_local_fallback=True, caller_source="UI", quota_ledger_path=ledger,
        )
    )
    assert d2.approved is True and http_calls["count"] == 2

    # 4. UI call #3 -> BLOCKED by bot_reserve (2 remaining reserved for BOT), gracefully falls back to local Quant!
    d3_ui_blocked = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US", action="BUY", symbol="MSFT", name="마소",
            price=420.0, stop_price=400.0, target_price=465.0,
            allow_local_fallback=True, caller_source="UI", quota_ledger_path=ledger,
        )
    )
    assert http_calls["count"] == 2
    assert "예약 한도" in d3_ui_blocked.reason

    # 5. BOT calls #1 and #2 -> allowed to use the 2 reserved slots (daily_used = 4/4)
    for sym in ("MSFT", "META"):
        asyncio.run(
            ai_decider.evaluate_trade_candidate(
                market="US", action="BUY", symbol=sym, name=sym,
                price=300.0, stop_price=285.0, target_price=335.0,
                allow_local_fallback=True, caller_source="BOT", quota_ledger_path=ledger,
            )
        )
    assert http_calls["count"] == 4

    # 6. BOT call #3 -> BLOCKED by daily_limit (4/4), 0 extra API calls, falls back cleanly!
    d_cap = asyncio.run(
        ai_decider.evaluate_trade_candidate(
            market="US", action="BUY", symbol="GOOGL", name="알파벳",
            price=180.0, stop_price=171.0, target_price=202.0,
            allow_local_fallback=True, caller_source="BOT", quota_ledger_path=ledger,
        )
    )
    assert http_calls["count"] == 4
    assert "일일 한도" in d_cap.reason

    status = ai_decider.get_gemini_quota_status(ledger_path=ledger)
    assert status["daily_used"] == 4
    assert status["daily_remaining"] == 0
    assert status["cache_hits_today"] == 1
    assert status["daily_by_source"] == {"UI": 2, "BOT": 2}
