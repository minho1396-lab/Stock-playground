"""Synthetic safety & resilience verification tests for P0-P3 hardening."""

from __future__ import annotations

from datetime import date, datetime
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import requests

import kiwoom_market
import upbit_paper_trader
import us_paper_trader


KST = ZoneInfo("Asia/Seoul")
NY_TZ = ZoneInfo("America/New_York")


class _FakeResp:
    def __init__(self, status_code: int, payload: dict | list | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err


# ---------------------------------------------------------------------------
# P0 Tests: Operational Resilience & Stop-Loss Isolation
# ---------------------------------------------------------------------------


def test_p0_upbit_get_json_bounded_429_retry_and_no_400_retry(monkeypatch):
    monkeypatch.setattr(upbit_paper_trader.time, "sleep", lambda _s: None)

    calls = {"n": 0}

    class _FlakySession:
        def get(self, url, params=None, timeout=15):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeResp(429, headers={"Retry-After": "0.2"})
            return _FakeResp(200, [{"market": "KRW-BTC", "trade_price": 100_000_000}])

    api = upbit_paper_trader.UpbitPublicAPI(delay_seconds=0, session=_FlakySession())
    out = api._get_json("ticker", {"markets": "KRW-BTC"})
    assert calls["n"] == 2
    assert out[0]["market"] == "KRW-BTC"

    # Persistent 429 stops after 3 bounded attempts
    calls["n"] = 0

    class _Always429:
        def get(self, url, params=None, timeout=15):
            calls["n"] += 1
            return _FakeResp(429)

    api429 = upbit_paper_trader.UpbitPublicAPI(delay_seconds=0, session=_Always429())
    with pytest.raises(requests.HTTPError):
        api429._get_json("ticker")
    assert calls["n"] == 3

    # Non-retryable 400 fails immediately on attempt 1
    calls["n"] = 0

    class _Always400:
        def get(self, url, params=None, timeout=15):
            calls["n"] += 1
            return _FakeResp(400)

    api400 = upbit_paper_trader.UpbitPublicAPI(delay_seconds=0, session=_Always400())
    with pytest.raises(requests.HTTPError):
        api400._get_json("ticker")
    assert calls["n"] == 1


def test_p0_upbit_monitor_swing_runs_stoploss_despite_stale_coin_and_daily_bar_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setattr("live_executor.load_broker_ledger", lambda: {"kill_switch": False})

    ledger_path = tmp_path / "upbit_paper.json"
    acct = upbit_paper_trader.new_account()
    acct["last_updated_date"] = "20261231"
    acct["cash"] = 8_000_000.0
    acct["holdings"] = {
        "KRW-BTC": {
            "ticker": "KRW-BTC",
            "name": "비트코인",
            "buy_date": "20261230",
            "buy_price": 100_000_000.0,
            "shares": 0.01,
            "buy_fee": 500.0,
            "stop_price": 95_000_000.0,
            "target_price": 110_000_000.0,
            "current_price": 100_000_000.0,
        },
        "KRW-STALE": {
            "ticker": "KRW-STALE",
            "name": "지연코인",
            "buy_date": "20261230",
            "buy_price": 1_000.0,
            "shares": 1_000.0,
            "buy_fee": 500.0,
            "stop_price": 900.0,
            "target_price": 1_200.0,
            "current_price": 1_000.0,
        },
    }
    upbit_paper_trader._save_account(acct, ledger_path)

    # Fresh quote for KRW-BTC breaches stop_price; KRW-STALE is missing; daily scan fails!
    monkeypatch.setattr(
        upbit_paper_trader,
        "swing_quotes",
        lambda _ex, _syms: {"KRW-BTC": 94_000_000.0},
    )
    monkeypatch.setattr(
        upbit_paper_trader,
        "run_daily_update",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("업비트 최신 확정 일봉 누락")),
    )
    monkeypatch.setattr(upbit_paper_trader.lab, "archive", lambda *_a, **_kw: None)

    wall = datetime(2027, 1, 1, 10, 15, 0, tzinfo=KST)
    result = upbit_paper_trader.monitor_swing(data_path=ledger_path, api=object(), as_of=wall)

    # KRW-BTC stop-loss MUST have executed; KRW-STALE preserved untouched; scan error isolated
    assert "KRW-BTC" not in result["holdings"]
    assert "KRW-STALE" in result["holdings"]
    assert any(ev["ticker"] == "KRW-BTC" and ev["side"] == "손절" for ev in result["trade_logs"])
    assert result["session"].get("last_scan_error_at", 0) > 0
    assert "보호 감시 유지" in result["session"].get("scan_note", "")


def test_p0_us_earnings_lookup_respects_finite_timeout():
    def _hanging_lookup(_ticker: str):
        time.sleep(10.0)
        return date(2027, 1, 2)

    t0 = time.monotonic()
    blocked, reason = us_paper_trader.is_within_earnings_window(
        "AAPL",
        date(2027, 1, 1),
        earnings_lookup=_hanging_lookup,
        timeout=0.15,
    )
    elapsed = time.monotonic() - t0
    assert blocked is False
    assert reason == ""
    assert elapsed < 1.5


def test_p0_us_intraday_runs_holding_stoploss_when_spy_daily_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")

    ledger_path = tmp_path / "us_paper.json"
    acct = us_paper_trader.new_account()
    acct["last_updated_date"] = "20261231"
    acct["cash"] = 6_000.0
    acct["holdings"] = {
        "TSLA": {
            "ticker": "TSLA",
            "name": "테슬라",
            "buy_date": "20261230",
            "buy_price": 400.0,
            "shares": 5.0,
            "buy_fee": 1.4,
            "stop_price": 380.0,
            "target_price": 460.0,
            "current_price": 400.0,
        },
        "NVDA": {
            "ticker": "NVDA",
            "name": "엔비디아",
            "buy_date": "20261230",
            "buy_price": 140.0,
            "shares": 10.0,
            "buy_fee": 0.98,
            "stop_price": 130.0,
            "target_price": 170.0,
            "current_price": 140.0,
        },
    }
    us_paper_trader._save_account(acct, ledger_path)

    class _BrokenSpyAPI:
        def get_universe(self):
            return []

        def get_daily_ohlcv(self, ticker, period="6mo"):
            raise RuntimeError("SPY API outage")

    now_ny = datetime(2027, 1, 4, 11, 0, 0, tzinfo=NY_TZ)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now_ny.astimezone(tz) if tz else now_ny.replace(tzinfo=None)

    def _fake_quote(ticker):
        ts = now_ny.timestamp()
        if ticker == "SPY":
            return {"open": 590.0, "high": 591.0, "low": 589.0, "close": 590.0, "timestamp": ts}
        if ticker == "TSLA":
            return {"open": 375.0, "high": 376.0, "low": 374.0, "close": 375.0, "timestamp": ts}
        if ticker == "NVDA":
            return {"open": 145.0, "high": 146.0, "low": 144.0, "close": 145.0, "timestamp": ts}
        raise RuntimeError("no quote")

    monkeypatch.setattr(us_paper_trader, "datetime", _FixedDatetime)
    monkeypatch.setattr("session_watch.regular", lambda _m, _now: True)
    monkeypatch.setattr("kiwoom_market.market", lambda: SimpleNamespace(us_quote=_fake_quote))
    monkeypatch.setattr(us_paper_trader.lab, "archive", lambda *_a, **_kw: None)

    res = us_paper_trader.run_daily_update(
        data_path=ledger_path,
        api=_BrokenSpyAPI(),
        as_of=now_ny,
        intraday=True,
        strategy_mode="swing_daily",
    )
    assert "TSLA" not in res["holdings"]
    assert "NVDA" in res["holdings"]
    assert res["holdings"]["NVDA"]["current_price"] == pytest.approx(145.0)
    assert any(ev["ticker"] == "TSLA" and ev["side"] == "손절" for ev in res["trade_logs"])


def test_p0_kiwoom_market_wal_nonblocking_pace_401_reauth_and_sqlite_error(tmp_path, monkeypatch):
    monkeypatch.setenv("KIWOOM_APP_KEY", "dummy-key")
    monkeypatch.setenv("KIWOOM_APP_SECRET", "dummy-secret")
    monkeypatch.setenv("KIWOOM_IS_PAPER", "true")

    db_path = tmp_path / "market.sqlite3"
    token_calls = {"n": 0}
    post_calls = {"n": 0}
    lock_free_during_sleep = {"ok": False}

    class _FakeSession:
        def post(self, url, headers=None, json=None, timeout=None, allow_redirects=False):
            if url.endswith("/oauth2/token"):
                token_calls["n"] += 1
                return _FakeResp(200, {"token": f"tok-{token_calls['n']}", "expires_dt": "20991231235959"})
            post_calls["n"] += 1
            if post_calls["n"] == 1:
                return _FakeResp(401, {"return_code": "401", "return_msg": "unauthorized"})
            return _FakeResp(200, {"return_code": "0", "cur_prc": "10000"})

    m = kiwoom_market.Market(path=db_path)
    m._session = _FakeSession()
    m._auth.session = m._session

    # 1) Verify WAL journal mode enabled
    conn = sqlite3.connect(db_path)
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"

    # 2) Verify _pace sleeps OUTSIDE SQLite transaction (another writer can BEGIN IMMEDIATE during sleep)
    real_sleep = time.sleep

    def _check_unlocked_sleep(_sec):
        probe = sqlite3.connect(db_path, timeout=0.5, isolation_level=None)
        try:
            probe.execute("BEGIN IMMEDIATE")
            probe.execute("ROLLBACK")
            lock_free_during_sleep["ok"] = True
        finally:
            probe.close()

    monkeypatch.setattr(kiwoom_market.time, "sleep", _check_unlocked_sleep)
    m._pace()
    m._pace()
    assert lock_free_during_sleep["ok"] is True

    # 3) Verify HTTP 401 invalidates cached token and retries once with fresh token
    data, _ = m.request("ka10095", {"stk_cd": "005930"})
    assert data["return_code"] == "0"
    assert token_calls["n"] == 2
    assert post_calls["n"] == 2

    # 4) Verify sqlite3.OperationalError converts cleanly into QuoteError
    monkeypatch.setattr(m, "_db", lambda: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
    with pytest.raises(kiwoom_market.QuoteError):
        m.request("ka10095", {"stk_cd": "005930"})
    assert real_sleep is not None


def test_p0_deploy_cron_jobs_all_have_flock_and_timeout():
    deploy_text = (Path(__file__).resolve().parent / "deploy.ps1").read_text(encoding="utf-8")
    in_block = False
    cron_lines = []
    for line in deploy_text.splitlines():
        stripped = line.strip()
        if stripped.startswith('"# BEGIN MINHO_UPBIT_PAPER_BOT"'):
            in_block = True
            continue
        if in_block and stripped.startswith('"# END MINHO_UPBIT_PAPER_BOT"'):
            break
        if in_block and "flock -n" in stripped:
            cron_lines.append(stripped)
    assert len(cron_lines) >= 12
    for line in cron_lines:
        assert "timeout -k" in line, f"Missing timeout wrapper in cron line: {line}"
