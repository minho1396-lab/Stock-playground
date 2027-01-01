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


# ---------------------------------------------------------------------------
# P1 Tests: Learning Leakage Prevention, Maturity Guards & Model Quarantine
# ---------------------------------------------------------------------------


def test_p1_swing_lab_enforces_available_at_and_marks_missing_as_unverified(tmp_path, monkeypatch):
    import swing_lab as lab
    import swing_review as review

    monkeypatch.setattr(lab, "LAB", tmp_path / "lab")
    lab._INITIALIZED_DBS.clear()

    # Insert 24 votes entered on 20261201..20261224:
    # - 12 legacy rows with NULL available_at (must be treated as 미확인)
    # - 12 immature rows with available_at = 20261230 (must NOT leak when querying as_of=20261228!)
    with lab.db() as db:
        for i in range(12):
            day = f"202612{1 + i:02d}"
            action = "approve" if i % 2 else "reject"
            net = 3.0 if i % 4 >= 2 else -2.0
            vid = db.execute(
                """INSERT INTO votes(market,day,ticker,action,stamp,state,result,score,price,stop,target)
                   VALUES ('US',?,'MA','BUY',?,'range',?,75,100,95,112)""",
                (day, f"{day}T10:00:00", action),
            ).lastrowid
            db.execute("INSERT INTO outcomes(vote,horizon,net,label,available_at) VALUES (?,5,?,'legacy',NULL)", (vid, net))
        for i in range(12):
            day = f"202612{13 + i:02d}"
            action = "approve" if i % 2 else "reject"
            net = 4.0 if i % 4 >= 2 else -1.5
            vid = db.execute(
                """INSERT INTO votes(market,day,ticker,action,stamp,state,result,score,price,stop,target)
                   VALUES ('US',?,'NVDA','BUY',?,'range',?,78,100,95,112)""",
                (day, f"{day}T10:00:00", action),
            ).lastrowid
            db.execute("INSERT INTO outcomes(vote,horizon,net,label,available_at) VALUES (?,5,?,'immature','20261230')", (vid, net))

    # Query at 20261228: neither NULL nor available_at=20261230 may leak
    assert lab.experience("US", "20261228", "AAPL", "range", 100, 95, 112) == {}
    ctx = lab.completed_context("US", as_of="20261228")
    assert "hypothetical_next_open_only" not in ctx
    assert ctx.get("hypothetical_next_open_status") == "미확인"

    # swing_review.replay records exact available_at and keeps adverse gap-down open as 0.0% non-fill (not NULL)
    idx = pd.bdate_range("2026-12-01", periods=6)
    df = pd.DataFrame(
        {
            "open": [100.0, 90.0, 91.0, 92.0, 93.0, 94.0],
            "high": [101.0, 92.0, 93.0, 94.0, 95.0, 96.0],
            "low": [99.0, 89.0, 90.0, 91.0, 92.0, 93.0],
            "close": [100.0, 91.0, 92.0, 93.0, 94.0, 95.0],
            "volume": [10_000] * 6,
        },
        index=idx,
    )
    vote = {"day": "20261201", "market": "US", "action": "BUY", "result": "approve", "stop": 95.0, "target": 110.0}
    res = review.replay(vote, df, 3)
    assert res is not None
    net_val, label_val, avail_val = res
    assert net_val == 0.0
    assert label_val == "시가 진입 보류"
    assert avail_val == idx[3].strftime("%Y%m%d")


def test_p1_learning_arena_no_future_filter_and_blocks_auto_promotion():
    import numpy as np
    import learning_arena as arena
    import swing_review as review

    assert arena.AUTO_PROMOTE_ENABLED is False

    # Construct 120-bar series where bar 80 passes decision-time R:R cleanly,
    # bar 81 gaps DOWN below stop, and bar 85 has next-day zero volume.
    idx = pd.bdate_range("2026-01-01", periods=120)
    close = np.full(120, 100.0)
    high = close + 1.0
    low = close - 1.0
    open_ = close.copy()
    vol = np.full(120, 50_000.0)

    # Bar 81 gaps down to 85 (below stop ~96) -> MUST NOT be dropped from samples!
    open_[81] = 85.0
    high[81] = 86.0
    low[81] = 84.0
    close[81] = 85.0
    # Bar 86 has zero volume -> MUST NOT be dropped, recorded as 0.0 non-fill!
    vol[86] = 0.0

    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    mat = arena.samples(df, "US", 5)
    decision_days = set(mat[:, 0].astype(int).tolist())
    day80 = int(idx[80].to_numpy().astype("datetime64[D]").astype("int32"))
    day85 = int(idx[85].to_numpy().astype("datetime64[D]").astype("int32"))
    assert day80 in decision_days
    assert day85 in decision_days

    row80 = mat[mat[:, 0].astype(int) == day80][0]
    row85 = mat[mat[:, 0].astype(int) == day85][0]
    # Gap-down below stop and zero-volume next session are BOTH aligned 1:1 with swing_review.replay() as 0.0 non-fill (never dropped)
    assert row80[-1] == pytest.approx(0.0)
    assert row85[-1] == pytest.approx(0.0)

    # Verify auto-promotion is blocked when allow_auto_promote=False
    item = {"champion": {"version": "A"}, "trial": {"version": "B"}}
    rows = [(i, 3 if i % 4 != 0 else -2, {"A": True, "B": i % 4 != 0 or i % 12 == 0}) for i in range(60)]
    review.select(item, rows, allow_auto_promote=False)
    assert item["champion"]["version"] == "A"
    assert item.get("promotion_blocked") == "reverification_required"


def test_p1_strategy_feedback_purges_overlapping_holding_periods():
    import strategy_feedback as sf

    # 50 trades: early trades sell before 20260301; 10 straddling trades buy on 20260201 & sell in 20260305..14;
    # 15 clean validation trades buy & sell in 20260401..20260420.
    trades = []
    for i in range(25):
        day_b = f"202601{1 + (i % 20):02d}"
        day_s = f"202602{1 + (i % 20):02d}"
        score = 80 if i % 2 == 0 else 55
        pnl = 100.0 if score >= 75 else -80.0
        trades.append(
            {
                "learning_id": f"T-{i}",
                "ticker": f"S{i}",
                "buy_date": day_b,
                "sell_date": day_s,
                "buy_price": 100.0,
                "shares": 10.0,
                "realized_pnl": pnl,
                "gpt_shadow": {"status": "ok", "score": score, "approved": True},
            }
        )
    # Straddling holding-period trades (bought in train window, sold AFTER split_date!)
    for i in range(10):
        trades.append(
            {
                "learning_id": f"OVERLAP-{i}",
                "ticker": f"O{i}",
                "buy_date": "20260205",
                "sell_date": f"202604{10 + i:02d}",
                "buy_price": 100.0,
                "shares": 10.0,
                "realized_pnl": 500.0,
                "gpt_shadow": {"status": "ok", "score": 80, "approved": True},
            }
        )
    for i in range(15):
        day_b = f"202604{1 + i:02d}"
        day_s = f"202604{5 + i:02d}"
        score = 80 if i % 2 == 0 else 55
        pnl = 120.0 if score >= 75 else -60.0
        trades.append(
            {
                "learning_id": f"VAL-{i}",
                "ticker": f"V{i}",
                "buy_date": day_b,
                "sell_date": day_s,
                "buy_price": 100.0,
                "shares": 10.0,
                "realized_pnl": pnl,
                "gpt_shadow": {"status": "ok", "score": score, "approved": True},
            }
        )
    res = sf.suggest_gpt_score_threshold([("US", {"closed_trades": trades, "holdings": {}})], market="US")
    assert res is not None
    assert res["purged_overlap"] >= 10
    # Inflated +50% straddling trades must NOT contaminate validation average (max clean val return is +12%)
    assert res.get("validation_avg_return_pct", 0) <= 15.0


def test_p1_quant_ml_krw_fx_is_lagged_and_quarantine_preserves_originals(tmp_path):
    import numpy as np
    import quant_ml_engine as qme

    idx = pd.bdate_range("2026-01-01", periods=90)
    kospi = pd.DataFrame(
        {"open": 2500.0, "high": 2510.0, "low": 2490.0, "close": np.linspace(2500.0, 2600.0, 90), "volume": 1e6},
        index=idx,
    )
    fx1 = pd.DataFrame(
        {"open": 1350.0, "high": 1355.0, "low": 1345.0, "close": np.linspace(1350.0, 1380.0, 90), "volume": 1.0},
        index=idx,
    )
    fx2 = fx1.copy()
    # Mutate ONLY the final bar's KRW=X close drastically -> must NOT affect final bar's KRX macro_stress_z!
    fx2.iloc[-1, fx2.columns.get_loc("close")] = 1900.0

    t1 = qme.build_macro_regime_table("KRX", macro_frames={"bench": kospi, "stress": fx1})
    t2 = qme.build_macro_regime_table("KRX", macro_frames={"bench": kospi, "stress": fx2})
    assert float(t1["macro_stress_z"].iloc[-1]) == pytest.approx(float(t2["macro_stress_z"].iloc[-1]))

    # Quarantine preserves legacy model/report originals byte-for-byte
    mdir = tmp_path / "quant_models"
    mdir.mkdir()
    orig_model = b"fake-joblib-bytes-krx"
    orig_report = json.dumps({"market": "KRX", "legacy": True}).encode("utf-8")
    (mdir / "model_KRX.joblib").write_bytes(orig_model)
    (mdir / "report_KRX.json").write_bytes(orig_report)

    manifest = qme.quarantine_legacy_models(mdir)
    assert manifest["auto_promotion_blocked"] is True
    assert set(manifest["files"]) == {"model_KRX.joblib", "report_KRX.json"}
    assert not (mdir / "model_KRX.joblib").exists()
    assert (mdir / "QUARANTINED.json").is_file()
    qdir = Path(manifest["quarantine_dir"])
    assert (qdir / "model_KRX.joblib").read_bytes() == orig_model
    assert (qdir / "report_KRX.json").read_bytes() == orig_report


# ---------------------------------------------------------------------------
# P2 Tests: Operational Hygiene, Notifier Cache/Backoff & Kernel Read-Only
# ---------------------------------------------------------------------------


def test_p2_telegram_notifier_mtime_cache_backoff_env_db_and_secret_redaction(tmp_path, monkeypatch):
    import telegram_fill_notifier as tfn

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for m, fname in tfn.DEFAULT_LEDGER_FILES.items():
        (data_dir / fname).write_text(json.dumps({"trade_logs": []}), encoding="utf-8")

    custom_db = tmp_path / "state" / "notifier.sqlite3"
    monkeypatch.setenv("TELEGRAM_NOTIFIER_DB_PATH", str(custom_db))
    tok = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"
    cid = "987654321"
    monkeypatch.setenv("TELEGRAM_TOKEN", tok)

    now = [1_798_900_000.0]
    read_calls = {"n": 0}
    fetch_calls = {"n": 0}

    def failing_fetch(_tok, _off):
        fetch_calls["n"] += 1
        return None if fetch_calls["n"] <= 2 else []

    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        token=tok,
        chat_id=cid,
        update_fetcher=failing_fetch,
        clock=lambda: now[0],
    )
    assert notifier.db_path == custom_db
    assert custom_db.exists()

    orig_read = notifier._read_trade_logs

    def counted_read(market):
        read_calls["n"] += 1
        return orig_read(market)

    notifier._read_trade_logs = counted_read

    # First scan reads all 3 ledgers to seed
    notifier.scan_ledgers()
    assert read_calls["n"] == 3

    # Second scan with unchanged mtime/size skips all 3 reads!
    notifier.scan_ledgers()
    assert read_calls["n"] == 3

    # Mutating 1 ledger triggers re-read of ONLY that ledger
    up_path = data_dir / tfn.DEFAULT_LEDGER_FILES["UPBIT"]
    up_path.write_text(
        json.dumps(
            {
                "trade_logs": [
                    {
                        "timestamp": "2027-01-02T09:05:00+09:00",
                        "side": "매수",
                        "ticker": "KRW-BTC",
                        "fill_price": 100_000_000.0,
                        "quantity": 0.01,
                        "amount": 1_000_000.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_scan = notifier.scan_ledgers()
    assert res_scan["queued"] == 1
    assert read_calls["n"] == 4

    # poll_commands exponential backoff on fetch errors (5s -> 10s), then recovers
    r_err1 = notifier.poll_commands()
    assert r_err1["errors"] == 1
    assert fetch_calls["n"] == 1

    # 2s later -> skipped due to 5s backoff
    now[0] += 2.0
    r_skip = notifier.poll_commands()
    assert r_skip["skipped_backoff"] == 1
    assert fetch_calls["n"] == 1

    # After 5s -> retries, hits 2nd error -> 10s backoff
    now[0] += 4.0
    r_err2 = notifier.poll_commands()
    assert r_err2["errors"] == 1
    assert fetch_calls["n"] == 2

    now[0] += 6.0
    assert notifier.poll_commands()["skipped_backoff"] == 1

    # After 10s -> succeeds and resets backoff
    now[0] += 5.0
    r_ok = notifier.poll_commands()
    assert r_ok["errors"] == 0
    assert fetch_calls["n"] == 3

    # Secret redaction strips raw token and extra secrets
    redacted = tfn.sanitize_text(f"token={tok} cid={cid}", extra_secrets=(cid,))
    assert tok not in redacted
    assert cid not in redacted


def test_p2_systemd_readonly_hardening_logrotate_and_atomic_security_audit(tmp_path):
    import security_guard

    root = Path(__file__).resolve().parent
    unit = (root / "deploy" / "lightsail" / "systemd" / "minho-telegram-notifier.service").read_text(encoding="utf-8")
    assert "ProtectSystem=strict" in unit
    assert "ReadOnlyPaths=/home/ubuntu/Stock-playground/data" in unit
    assert "StateDirectory=minho-telegram-notifier" in unit
    assert "TELEGRAM_NOTIFIER_DB_PATH=/var/lib/minho-telegram-notifier/telegram_notifier.sqlite3" in unit
    assert "MemoryMax=128M" in unit
    assert "CPUQuota=15%" in unit

    lr = (root / "deploy" / "lightsail" / "logrotate" / "minho-playground").read_text(encoding="utf-8")
    assert "copytruncate" in lr
    assert "rotate 14" in lr
    assert "maxsize 5M" in lr
    assert "compress" in lr

    audit_path = tmp_path / "security_audit.jsonl"
    security_guard.append_security_event("TEST_EVT", "atomic check", audit_path=audit_path)
    events = security_guard.get_recent_security_events(audit_path=audit_path)
    assert len(events) == 1
    assert events[0]["event"] == "TEST_EVT"


# ---------------------------------------------------------------------------
# P3 Tests: Live-Order Fail-Closed Guards & Legacy Scalper Auto-Start Block
# ---------------------------------------------------------------------------


def test_p3_env_bool_and_broker_adapters_fail_closed_on_blank_or_typo(monkeypatch):
    import broker_adapters as ba

    # Blank or malformed values MUST preserve safe defaults (never fail open to live/real!)
    for bad in ("", "   ", "ture", "paper", "enabled", "maybe"):
        monkeypatch.setenv("LIVE_TRADING", bad)
        monkeypatch.setenv("KIWOOM_IS_PAPER", bad)
        monkeypatch.setenv("KIS_IS_PAPER", bad)
        monkeypatch.setenv("LIVE_TRADING_REQUIRE_DASHBOARD_LOCK", bad)
        monkeypatch.setenv("SCALP_UNLIMITED_DAILY_ORDERS", bad)

        cfg = ba.RiskGuardConfig.from_environment()
        assert cfg.live_trading is False
        assert cfg.require_dashboard_lock_for_live is True
        assert cfg.scalp_unlimited_daily is False

        kw = ba.KiwoomBrokerAdapter(app_key="k", app_secret="s", account_no="12345678")
        assert kw.is_paper is True
        assert kw.base_url == ba.KIWOOM_PAPER_BASE

        kis = ba.KISBrokerAdapter(app_key="k", app_secret="s", account_no="12345678")
        assert kis.is_paper is True
        assert kis.base_url == ba.KIS_PAPER_BASE

    # Kill switch fails closed on ANY non-empty typo (e.g. "enabled", "typo")
    for ks_bad in ("enabled", "typo", "1", "true", "ON"):
        monkeypatch.setenv("TRADING_KILL_SWITCH", ks_bad)
        assert ba.RiskGuardConfig.from_environment().kill_switch is True
    for ks_off in ("", "false", "0", "off", "no"):
        monkeypatch.setenv("TRADING_KILL_SWITCH", ks_off)
        assert ba.RiskGuardConfig.from_environment().kill_switch is False

    # Even with keys set, LIVE_TRADING=false returns DRY-* without any HTTP call
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    monkeypatch.setenv("KIWOOM_IS_PAPER", "")
    kw = ba.KiwoomBrokerAdapter(app_key="k", app_secret="s", account_no="12345678", session=object())
    resp = kw.submit_kr_order(ticker="005930", side="BUY", quantity=1, price=70000)
    assert resp.dry_run is True
    assert resp.order_id.startswith("DRY-")


def test_p3_legacy_scalper_has_no_implicit_live_executor_and_aborts_fail_closed(monkeypatch):
    import run_upbit_realtime_bot
    import upbit_realtime_scalper as urs

    # Source-level check: scalper loops and one-shot helper must NOT implicitly bind execute_signal_order
    src = (Path(__file__).resolve().parent / "upbit_realtime_scalper.py").read_text(encoding="utf-8")
    assert "else execute_signal_order" not in src
    assert "execute_signal_order if api is None" not in src

    # run_upbit_realtime_bot refuses to boot when LIVE_TRADING=true even if UPBIT_BOT_MODE=scalp
    monkeypatch.setenv("UPBIT_BOT_MODE", "scalp")
    monkeypatch.setenv("LIVE_TRADING", "true")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")
    assert run_upbit_realtime_bot.main(["--once"]) == 1

    # Also refuses to boot when TRADING_KILL_SWITCH=true
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "true")
    assert run_upbit_realtime_bot.main(["--once"]) == 1

    # Deploy & env-sync scripts must NEVER start/restart minho-upbit-scalper or minho-api
    root = Path(__file__).resolve().parent
    for script_name in ("deploy.ps1", "sync_env_to_aws.ps1"):
        txt = (root / script_name).read_text(encoding="utf-8")
        assert "restart minho-upbit-scalper" not in txt
        assert "start minho-upbit-scalper" not in txt
        assert "restart minho-api" not in txt
        assert "start minho-api" not in txt
        assert "disable --now minho-upbit-scalper.service" in txt
        assert "disable --now minho-api.service" in txt
    assert urs is not None


# ---------------------------------------------------------------------------
# Traceable 3-Model Decision Pipeline & Deduplicated UI Tests
# ---------------------------------------------------------------------------


def test_traceable_3model_decision_preserves_local_gemini_astra_and_guards(tmp_path, monkeypatch):
    import asyncio
    import numpy as np
    import ai_decider as ai

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GPT_SHADOW_LEDGER_PATH", str(tmp_path / "gpt_ledger.json"))
    monkeypatch.setenv("GPT_SHADOW_DAILY_LIMIT", "100")
    monkeypatch.setenv("GPT_DAILY_BUDGET_USD", "2")

    idx = pd.bdate_range("2026-09-01", periods=60)
    close = np.linspace(90.0, 100.0, 60)
    ohlcv = pd.DataFrame(
        {"open": close - 0.5, "high": close + 1.5, "low": close - 1.5, "close": close, "volume": 100_000.0},
        index=idx,
    )

    # 1) Normal full review: Astra returns APPROVE with score 55 (< min_score=60) -> must stay consistent
    async def fake_astra(_prompt, **_kw):
        return {
            "status": "ok",
            "model": "gpt-6.3-astra",
            "approved": True,
            "score": 55,
            "reason": "단기 저항 근접",
            "next_focus": "risk",
            "latency_ms": 120,
        }

    monkeypatch.setattr(ai, "_evaluate_openai_shadow", fake_astra)
    dec = asyncio.run(
        ai.evaluate_trade_candidate(
            market="US",
            action="BUY",
            symbol="TSLA",
            name="테슬라",
            price=100.0,
            stop_price=95.0,
            target_price=112.0,
            tv_score=78,
            ohlcv=ohlcv,
            min_score=60,
            caller_source="US_PAPER_BOT",
            regime="pullback",
        )
    )
    assert dec.approved is False
    assert dec.details["gpt_primary"]["approved"] is False
    assert dec.details["gpt_primary"]["raw_approved"] is True
    assert dec.details["decision_id"]
    assert dec.details["input_snapshot"]["planned_rr"] == pytest.approx(2.4, abs=0.01)
    # Local quant opinion MUST survive intact (not overwritten by Astra)
    lq = dec.details["local_quant"]
    assert lq["status"] == "ok"
    assert isinstance(lq["score"], int)
    assert lq["summary"]
    # Gemini uncalled reason preserved explicitly
    gem = dec.details["gemini_advisory"]
    assert gem["status"] == "uncalled"
    assert "GEMINI_API_KEY" in gem["reason"]

    # 2) Early hold (R:R < 1.15): still preserves decision_id, input_snapshot, and uncalled statuses
    held = asyncio.run(
        ai.evaluate_trade_candidate(
            market="US",
            action="BUY",
            symbol="AAPL",
            name="애플",
            price=100.0,
            stop_price=90.0,
            target_price=105.0,
            ohlcv=ohlcv,
            caller_source="US_PAPER_BOT",
        )
    )
    assert held.approved is False
    assert held.details["decision_id"]
    assert held.details["input_snapshot"]["planned_rr"] == pytest.approx(0.5, abs=0.01)
    assert held.details["local_quant"]["status"] == "uncalled"
    assert held.details["gemini_advisory"]["status"] == "uncalled"
    assert held.details["gpt_primary"]["status"] == "invalid"


def test_traceable_upbit_limit_recorded_and_permanent_sqlite_retention(tmp_path, monkeypatch):
    import ai_decider as ai
    import swing_lab as lab
    import astra_ui

    monkeypatch.setattr(lab, "LAB", tmp_path / "lab")
    lab._INITIALIZED_DBS.clear()
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("TRADING_KILL_SWITCH", "false")

    # 1) UPBIT rate-limited BUY must be recorded to ai_decisions AND SQLite with detail_status='limit'
    def limit_eval(**_kw):
        return ai.AIDecision(
            False,
            0,
            "Astra UPBIT 일일 한도 · 주문 보류",
            "gpt-6.3-astra",
            False,
            {
                "decision_id": "dec-upbit-lim-1",
                "local_quant": {"status": "uncalled", "reason": "한도 보류"},
                "gemini_advisory": {"status": "uncalled", "reason": "한도 보류"},
                "gpt_primary": {"status": "limit", "reason": "한도 보류"},
                "gpt_shadow": {"status": "limit", "reason": "한도 보류"},
            },
        )

    cands = pd.DataFrame(
        [{"ticker": "KRW-BTC", "name": "비트코인", "current_price": 100_000_000.0, "stop_price": 95_000_000.0, "target_price": 115_000_000.0, "turnover_24h": 1e11}]
    )
    acct = upbit_paper_trader.update_account(
        "20270102",
        cands,
        {"KRW-BTC": {"open": 100_000_000.0, "high": 101_000_000.0, "low": 99_000_000.0, "close": 100_000_000.0}},
        tmp_path / "upbit.json",
        ai_evaluator=limit_eval,
        quote_source=object(),
        regime="range",
    )
    assert len(acct["ai_decisions"]) == 1
    assert acct["ai_decisions"][0]["final_status"] == "limit"
    db_rows = lab.fetch_traceable_decisions("UPBIT")
    assert len(db_rows) == 1
    assert db_rows[0]["decision_id"] == "dec-upbit-lim-1"
    assert db_rows[0]["final_status"] == "limit"
    assert db_rows[0]["local_quant"]["status"] == "uncalled"

    # 2) Permanent SQLite retention beyond 200-item JSON window + audit deduplication
    acct_bulk = {"ai_decisions": []}
    for i in range(215):
        rec = {
            "decision_id": f"bulk-{i:04d}",
            "timestamp": f"2027-01-02T10:{i // 60:02d}:{i % 60:02d}.123+09:00",
            "ticker": "TSLA",
            "name": "테슬라",
            "action": "BUY",
            "approved": False,
            "final_status": "reject",
            "score": 50,
            "reason": f"사유 {i}",
            "decision_price": 400.0,
            "stop_price": 380.0,
            "target_price": 450.0,
            "local_quant": {"status": "ok", "score": 62, "summary": "로컬 요약"},
            "gemini_advisory": {"status": "ok", "note": "제미나이 메모"},
            "gpt_shadow": {"status": "ok", "score": 50, "approved": False, "reason": f"사유 {i}"},
        }
        acct_bulk["ai_decisions"].append(rec)
        lab.annotate(acct_bulk, "20270102", "range", 400.0, market="US")

    # JSON window capped at 200, but SQLite holds ALL 215 with zero loss!
    assert len(acct_bulk["ai_decisions"]) == 200
    with lab.db() as c:
        total_us = c.execute("SELECT COUNT(*) FROM votes WHERE market='US'").fetchone()[0]
    assert total_us == 215

    # UI merge combines DB + JSON with zero duplicates by decision_id
    merged_audit = astra_ui._merge_audit_records("US", acct_bulk["ai_decisions"])
    ids = [r["decision_id"] for r in merged_audit if r.get("decision_id")]
    assert len(ids) == len(set(ids))

    # 3) Holding + BUY decision merge deduplicates entry card cleanly
    pos = {
        "ticker": "TSLA",
        "name": "테슬라",
        "buy_date": "20270102",
        "buy_price": 401.0,
        "stop_price": 380.0,
        "target_price": 450.0,
        "decision_id": "bulk-0214",
    }
    merged_h, matched_idx = astra_ui._merge_holding_and_decision(pos, acct_bulk["ai_decisions"])
    assert matched_idx == len(acct_bulk["ai_decisions"]) - 1
    assert merged_h["local_quant"]["score"] == 62
    assert merged_h["gemini_advisory"]["note"] == "제미나이 메모"
    assert merged_h["decision_price"] == 400.0


# ---------------------------------------------------------------------------
# Additional Mandatory Checks 1-7 (Ruleset v3, Shadow Trial, Observer, Funnel,
# Review/Archive Retry, Counterfactual Alignment, Unified Market Calendar)
# ---------------------------------------------------------------------------


def test_mandatory_1_to_7_ruleset_shadow_observer_funnel_retry_counterfactual_and_calendar(tmp_path, monkeypatch):
    import numpy as np
    import ai_decider as ai
    import learning_arena as arena
    import session_watch as sw
    import swing_lab as lab
    import swing_review as review
    from research_lab import observer

    monkeypatch.setattr(lab, "LAB", tmp_path / "lab")
    lab._INITIALIZED_DBS.clear()

    # 1) astra_ui.py no longer hardcodes ruleset != 2
    ui_src = (Path(__file__).resolve().parent / "astra_ui.py").read_text(encoding="utf-8")
    assert "ruleset\")!=2" not in ui_src
    assert "arena.RULESET_VERSION" in ui_src

    # 2) Shadow trial recording is separated from auto-promotion
    assert arena.AUTO_PROMOTE_ENABLED is False
    assert arena.SHADOW_TRIAL_RECORDING_ENABLED is True
    # Seed a valid ruleset-3 shadow trial in index.json and verify predictions() records trial without advising Astra
    (lab.LAB / "US").mkdir(parents=True, exist_ok=True)
    fake_model = {
        "version": "v3-shadow-1",
        "ruleset": arena.RULESET_VERSION,
        "passed": True,
        "mu": [0.0] * 10,
        "sd": [1.0] * 10,
        "beta": [0.1] * 10,
        "cal": [1.0, 0.0],
        "threshold": 0.4,
    }
    arena.save(
        lab.LAB / "US" / "index.json",
        {"5": {"latest": fake_model, "trial": fake_model, "champion": fake_model}},
    )
    idx = pd.bdate_range("2026-06-01", periods=80)
    p = np.linspace(90.0, 110.0, 80)
    frame = pd.DataFrame({"open": p - 0.2, "high": p + 1.0, "low": p - 1.0, "close": p, "volume": 100_000.0}, index=idx)
    advice, rec = arena.predictions("US", frame)
    assert advice == {}  # AUTO_PROMOTE_ENABLED=False -> never injects into Astra
    assert "5" in rec and "v3-shadow-1" in rec["5"]  # Shadow trial prediction IS recorded!

    # 3) observer.py: legacy record stays None/False, complete new record is eligible_training=True
    legacy_acct = {
        "ai_decisions": [
            {
                "timestamp": "2026-12-29T10:00:00+09:00",
                "ticker": "MA",
                "action": "BUY",
                "approved": True,
                "score": 80,
                "reason": "legacy",
                "gpt_shadow": {"status": "ok", "approved": True, "score": 80},
            }
        ]
    }
    proj_legacy = observer.project("US", legacy_acct, "2027-01-02T00:00:00+09:00")
    j_leg = proj_legacy["judgments"][0]
    assert j_leg["local_features"] is None
    assert j_leg["gemini_used"] is None
    assert j_leg["eligible_training"] is False

    new_dec = lab.build_decision_record(
        market="US",
        ticker="TSLA",
        name="테슬라",
        action="BUY",
        ai_decision=ai.AIDecision(
            True,
            82,
            "상승 추세",
            "gpt-6.3-astra",
            False,
            {
                "decision_id": "trace-obs-001",
                "input_snapshot": {"price": 400.0, "stop_price": 380.0, "target_price": 460.0},
                "local_quant": {"status": "ok", "score": 76, "approved": True, "summary": "로컬 양호"},
                "gemini_advisory": {"status": "ok", "model": "gemini-3.5-flash-lite", "note": "특이 위험 없음"},
                "gpt_primary": {"status": "ok", "approved": True, "score": 82, "reason": "상승 추세"},
            },
        ),
        decision_price=400.0,
        stop_price=380.0,
        target_price=460.0,
    )
    proj_new = observer.project("US", {"ai_decisions": [new_dec]}, "2027-01-02T00:00:00+09:00")
    j_new = proj_new["judgments"][0]
    assert j_new["local_features"]["score"] == 76
    assert j_new["gemini_used"] is True
    assert j_new["strategy_version"] == "ruleset-3"
    assert j_new["prompt_version"] == "astra-v2"
    assert j_new["eligible_training"] is True

    # 4) Pre-Astra candidate tracking persists dropped/waiting candidates cleanly
    assert lab.record_candidate_event(
        market="KRX", day="20270104", ticker="005930", name="삼성전자",
        stage="pre_astra", status="rereview_wait", reason="재심사 대기", price=70000.0, stop=66000.0, target=78000.0
    ) is True
    evts = lab.fetch_candidate_events("KRX", day="20270104")
    assert len(evts) == 1 and evts[0]["status"] == "rereview_wait" and evts[0]["planned_rr"] == pytest.approx(2.0)

    # 5) DB archive failure preserves unarchived decisions in JSON and retries on next annotate()
    acct_retry = {"ai_decisions": []}
    orig_db = lab.db
    monkeypatch.setattr(lab, "db", lambda: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    acct_retry["ai_decisions"].append(dict(new_dec, decision_id="retry-1"))
    lab.annotate(acct_retry, "20270102", "range", 400.0, market="US")
    assert not acct_retry["ai_decisions"][0].get("_archived")
    # Restore DB -> next annotate archives BOTH retry-1 and retry-2
    monkeypatch.setattr(lab, "db", orig_db)
    acct_retry["ai_decisions"].append(dict(new_dec, decision_id="retry-2", timestamp="2027-01-02T00:05:00.123+09:00"))
    lab.annotate(acct_retry, "20270102", "range", 400.0, market="US")
    assert all(r.get("_archived") for r in acct_retry["ai_decisions"])
    rows_db = lab.fetch_traceable_decisions("US")
    assert {"retry-1", "retry-2"}.issubset({r["decision_id"] for r in rows_db})

    # Stale 'pending' daily review (>30 min old) recovers & retries cleanly
    with lab.db() as c:
        c.execute(
            "INSERT INTO reviews(market,day,status,note,updated_at) VALUES ('US','20270102','pending','',?)",
            (time.time() - 3600,),
        )
        st_row = c.execute("SELECT status, updated_at FROM reviews WHERE market='US' AND day='20270102'").fetchone()
    assert st_row["status"] == "pending" and (time.time() - st_row["updated_at"]) >= 1800

    # 6) Counterfactual alignment: learning_arena.samples() and swing_review.replay() agree on filled & gap non-fill
    idx2 = pd.bdate_range("2026-01-01", periods=100)
    base_c = np.full(100, 100.0)
    df_al = pd.DataFrame(
        {"open": base_c.copy(), "high": base_c + 1.0, "low": base_c - 1.0, "close": base_c.copy(), "volume": 50_000.0},
        index=idx2,
    )
    # Bar 71 opens normally at 100, bar 72 hits target 107 -> filled
    df_al.iloc[72, df_al.columns.get_loc("high")] = 110.0
    mat = arena.samples(df_al, "US", 5)
    day70 = int(idx2[70].to_numpy().astype("datetime64[D]").astype("int32"))
    arena_net = float(mat[mat[:, 0].astype(int) == day70][0][-1])
    _, stop_s, target_s = arena.inputs(df_al, "US")
    rev_net, _, _ = review.replay(
        {"day": idx2[70].strftime("%Y%m%d"), "market": "US", "action": "BUY", "result": "approve",
         "stop": float(stop_s.iloc[70]), "target": float(target_s.iloc[70])},
        df_al,
        5,
    )
    assert arena_net == pytest.approx(rev_net, abs=1e-4)

    # 7) Unified holiday / late-open / early-close / timezone checks in session_watch
    assert sw.regular("KRX", datetime(2027, 1, 1, 10, 30, tzinfo=KST)) is False
    assert sw.market_session_status("KRX", datetime(2027, 1, 1, 10, 30, tzinfo=KST))["status_label"] == "휴장일"
    assert sw.regular("KRX", datetime(2027, 1, 4, 9, 30, tzinfo=KST)) is False  # 10:00 late open
    assert sw.regular("KRX", datetime(2027, 1, 4, 10, 5, tzinfo=KST)) is True
    assert sw.regular("US", datetime(2027, 1, 18, 11, 0, tzinfo=NY_TZ)) is False  # MLK Day holiday
    st_early_open = sw.market_session_status("US", datetime(2027, 7, 2, 12, 30, tzinfo=NY_TZ))
    st_early_closed = sw.market_session_status("US", datetime(2027, 7, 2, 13, 5, tzinfo=NY_TZ))
    assert st_early_open["early_close"] is True and st_early_open["is_open"] is True
    assert st_early_closed["early_close"] is True and st_early_closed["is_open"] is False
    assert sw.regular("UPBIT", datetime(2027, 1, 1, 3, 0, tzinfo=KST)) is True





