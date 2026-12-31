import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from upbit_paper_trader import (
    INITIAL_CAPITAL,
    START_DATE,
    closed_daily_candles,
    find_candidate,
    load_account,
    new_account,
    update_account,
)

TRADE_DATE = "20261214"
KST = ZoneInfo("Asia/Seoul")


def candidate(ticker="KRW-ETH"):
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "name": "이더리움",
                "current_price": 12345,
                "stop_price": 12000,
                "target_price": 13000,
                "turnover_24h": 100_000,
            }
        ]
    )


def bar(opening=12345, high=12400, low=12200, close=12345):
    return {"open": opening, "high": high, "low": low, "close": close}


def make_signal_frame():
    closes = np.geomspace(100, 550, 120)
    closes[-6:] = [520, 475, 440, 410, 385, 400]
    frame = pd.DataFrame(
        {
            "open": closes * 0.99,
            "high": closes * 1.01,
            "low": closes * 0.98,
            "close": closes,
            "volume": np.full(len(closes), 100.0),
        }
    )
    frame.loc[frame.index[-1], "volume"] = 200
    return frame


def test_candidate_requires_bullish_btc_filter_and_valid_bounce():
    frame = make_signal_frame()

    candidate_row = find_candidate("KRW-ETH", "이더리움", frame, True, 1000)

    assert candidate_row is not None
    assert candidate_row["stop_price"] < candidate_row["current_price"]
    assert candidate_row["current_price"] < candidate_row["target_price"]
    assert (
        find_candidate("KRW-ETH", "이더리움", frame, False, 1000)
        is None
    )
    low_volume_frame = frame.copy()
    low_volume_frame.iloc[-1, low_volume_frame.columns.get_loc("volume")] = 149
    assert (
        find_candidate("KRW-ETH", "이더리움", low_volume_frame, True, 1000)
        is None
    )


def test_incomplete_daily_candle_is_not_used():
    index = pd.DatetimeIndex(
        [
            datetime(2026, 12, 12, 9, tzinfo=KST),
            datetime(2026, 12, 13, 9, tzinfo=KST),
        ]
    )
    frame = pd.DataFrame(
        {"close": [100, 110]},
        index=index,
    )

    confirmed = closed_daily_candles(
        frame,
        as_of=datetime(2026, 12, 13, 12, tzinfo=KST),
    )

    assert len(confirmed) == 1
    assert confirmed["close"].iloc[-1] == 100


def test_only_top_thirty_krw_markets_are_sorted_by_24h_value(monkeypatch):
    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    class FakeSession:
        def get(self, url, **kwargs):
            if url.endswith("/market/all"):
                return FakeResponse(
                    [
                        {
                            "market": f"KRW-C{index:02d}",
                            "korean_name": f"코인{index}",
                        }
                        for index in range(35)
                    ]
                    + [{"market": "BTC-USDT", "korean_name": "비트코인"}]
                )
            return FakeResponse(
                [
                    {
                        "market": f"KRW-C{index:02d}",
                        "acc_trade_price_24h": index,
                    }
                    for index in range(35)
                ]
            )

    sleeps = []
    monkeypatch.setattr("upbit_paper_trader.time.sleep", sleeps.append)
    from upbit_paper_trader import UpbitPublicAPI

    markets = UpbitPublicAPI(
        delay_seconds=0.1,
        session=FakeSession(),
    ).get_top_markets()

    assert len(markets) == 30
    assert markets[0]["ticker"] == "KRW-C34"
    assert markets[-1]["ticker"] == "KRW-C05"
    assert sleeps == [0.1, 0.1]


@pytest.mark.parametrize("trade_date", ["20251230", "20251231"])
def test_crypto_start_date_is_strictly_after_baseline(tmp_path, trade_date):
    path = tmp_path / "upbit_paper.json"

    account = update_account(trade_date, candidate(), {}, path)

    assert account["cash"] == INITIAL_CAPITAL
    assert account["history"] == []
    assert not path.exists()


def test_new_account_uses_the_current_start_date():
    assert new_account()["start_date"] == START_DATE.isoformat()


def test_empty_legacy_account_start_date_is_migrated_and_saved(tmp_path):
    path = tmp_path / "upbit_paper.json"
    legacy = {
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "holdings": {},
        "history": [],
        "closed_trades": [],
        "trade_logs": [],
        "last_updated_date": None,
        "start_date": "2026-12-13",
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")

    account = load_account(path)
    persisted = json.loads(path.read_text(encoding="utf-8"))

    assert account["start_date"] == "2026-01-01"
    assert persisted["start_date"] == "2026-01-01"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("holdings", {"KRW-BTC": {"shares": 0.1}}),
        ("closed_trades", [{"ticker": "KRW-BTC"}]),
        ("history", [{"date": "20261213", "equity": INITIAL_CAPITAL}]),
        ("trade_logs", [{"ticker": "KRW-BTC", "side": "매수"}]),
    ],
)
def test_active_legacy_account_start_date_is_preserved(
    tmp_path,
    field,
    value,
):
    path = tmp_path / "upbit_paper.json"
    legacy = {
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "holdings": {},
        "history": [],
        "closed_trades": [],
        "trade_logs": [],
        "last_updated_date": None,
        "start_date": "2026-12-13",
    }
    legacy[field] = value
    path.write_text(json.dumps(legacy), encoding="utf-8")

    account = load_account(path)

    assert account["start_date"] == "2026-12-13"


def test_active_legacy_account_without_start_date_keeps_legacy_baseline(tmp_path):
    path = tmp_path / "upbit_paper.json"
    legacy = {
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "holdings": {},
        "history": [{"date": "20261213", "equity": INITIAL_CAPITAL}],
        "closed_trades": [],
        "trade_logs": [],
        "last_updated_date": "20261213",
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")

    account = load_account(path)

    assert account["start_date"] == "2026-12-13"


def test_december_13_is_first_eligible_date_after_new_baseline(tmp_path):
    path = tmp_path / "upbit_paper.json"

    account = update_account("20260101", candidate(), {}, path)

    assert account["last_updated_date"] == "20260101"
    assert len(account["history"]) == 1


def test_entry_supports_fractional_quantity_and_persists_buy_log(tmp_path):
    path = tmp_path / "upbit_paper.json"

    account = update_account(TRADE_DATE, candidate(), {}, path)

    holding = account["holdings"]["KRW-ETH"]
    assert holding["shares"] > 0
    assert holding["shares"] != int(holding["shares"])
    assert holding["shares"] * holding["buy_price"] <= INITIAL_CAPITAL * 0.2
    assert holding["buy_fee"] > 0
    assert account["trade_logs"][0]["fee_tax"] == pytest.approx(holding["buy_fee"])
    assert len(account["trade_logs"]) == 1
    assert account["trade_logs"][0]["side"] == "매수"
    assert account["trade_logs"][0]["reason"] == "스캔 통과 진입 · AI 88점 (fixture)"
    assert load_account(path)["trade_logs"] == account["trade_logs"]


@pytest.mark.parametrize(
    ("daily_bar", "expected_price", "expected_reason"),
    [
        (bar(opening=12300, high=12400, low=11900), 12000, "손절"),
        (bar(opening=13100, high=13300, low=12500), 13100, "목표익절"),
        (bar(opening=11900, high=12300, low=11800), 11900, "손절"),
        (bar(opening=12345, high=13500, low=11900), 12000, "손절"),
    ],
)
def test_stop_and_target_exits_append_closed_trade_and_log(
    tmp_path,
    daily_bar,
    expected_price,
    expected_reason,
):
    path = tmp_path / "upbit_paper.json"
    update_account(TRADE_DATE, candidate(), {}, path)

    account = update_account(
        "20261215",
        pd.DataFrame(),
        {"KRW-ETH": daily_bar},
        path,
    )

    assert "KRW-ETH" not in account["holdings"]
    assert account["closed_trades"][-1]["sell_price"] == expected_price
    assert account["closed_trades"][-1]["reason"] == expected_reason
    assert account["trade_logs"][-1]["side"] == expected_reason
    assert account["trade_logs"][-1]["realized_pnl"] is not None
    assert len(account["trade_logs"]) == 2
    assert account["trade_logs"][0]["timestamp"] < account["trade_logs"][1]["timestamp"]


def test_same_date_update_does_not_duplicate_buy_or_snapshot(tmp_path):
    path = tmp_path / "upbit_paper.json"
    first = update_account(TRADE_DATE, candidate(), {}, path)

    repeated = update_account(
        TRADE_DATE,
        candidate("KRW-SOL"),
        {},
        path,
    )

    assert repeated == first
    assert "KRW-SOL" not in repeated["holdings"]
    assert len(repeated["history"]) == 1
    assert len(repeated["trade_logs"]) == 1


@pytest.mark.parametrize("wall,expected", [
    ("2026-12-31T23:59:59+09:00","20261231"),
    ("2027-01-01T00:00:00+09:00","20261231"),
    ("2027-01-01T08:59:59+09:00","20261231"),
    ("2027-01-01T09:00:00+09:00","20270101"),
    ("2027-01-01T00:00:00+00:00","20270101"),
    ("2027-01-01T00:05:00","20261231"),
])
def test_upbit_swing_rescan_uses_exchange_day(tmp_path,monkeypatch,wall,expected):
    import upbit_paper_trader as bot
    monkeypatch.setenv("LIVE_TRADING","false")
    monkeypatch.setenv("TRADING_KILL_SWITCH","false")
    bars=make_signal_frame()
    bars.index=pd.date_range(end="2027-01-01 09:00",periods=len(bars),tz=KST)
    class Quotes:
        def get_daily_ohlcv(self,ticker):
            return bars
        def get_top_markets(self,limit):
            return []
    monkeypatch.setattr(bot,"UpbitPublicAPI",Quotes)
    monkeypatch.setattr(bot,"update_account",lambda day,*args,**kw: day.strftime("%Y%m%d"))
    assert bot.run_daily_update(data_path=tmp_path/"paper.json",
                                as_of=datetime.fromisoformat(wall),force_rescan=True)==expected
    bars.drop(bars.index[-2],inplace=True)
    if expected=="20270101":
        with pytest.raises(RuntimeError,match="최신 확정 일봉 누락"):
            bot.run_daily_update(data_path=tmp_path/"paper.json",as_of=datetime.fromisoformat(wall),
                                 force_rescan=True)


def test_run_daily_update_skips_broken_coin_ohlcv_without_crashing(tmp_path):
    from upbit_paper_trader import run_daily_update

    path = tmp_path / "upbit_paper.json"
    dates = pd.date_range("2026-08-20 09:00:00+09:00", periods=120, freq="D")
    valid_frame = make_signal_frame()
    valid_frame.index = dates

    class FlakyExchange:
        def get_top_markets(self, limit=30):
            return [
                {"ticker": "KRW-BTC", "name": "비트코인", "turnover_24h": 500_000},
                {"ticker": "KRW-USDS", "name": "유에스디에스", "turnover_24h": 300_000},
                {"ticker": "KRW-ETH", "name": "이더리움", "turnover_24h": 200_000},
            ]

        def get_daily_ohlcv(self, ticker, count=120):
            if ticker == "KRW-USDS":
                raise RuntimeError("KRW-USDS 일봉 응답이 비어 있습니다.")
            return valid_frame

    account = run_daily_update(
        api=FlakyExchange(),
        data_path=path,
        as_of=datetime(2026, 12, 18, 12, tzinfo=KST),
        strategy_mode="classic",
    )
    assert account["last_updated_date"] == "20261218"
    assert len(account["history"]) == 1


def _make_scalp_15m_frame(n: int = 80, *, surge: bool = True, overbought: bool = False) -> pd.DataFrame:
    idx = pd.date_range("2026-12-26 00:00:00+09:00", periods=n, freq="15min")
    # Realistic oscillating micro-uptrend with short pullback before breakout on last bar
    t = np.arange(n, dtype=float)
    base = 1000.0 + 0.55 * t + 4.5 * np.sin(t * 0.65)
    if overbought:
        base[-12:] = np.linspace(base[-13], base[-13] * 1.07, 12)
    else:
        anchor = float(base[-6])
        base[-5:-1] = [anchor - 3.0, anchor - 6.0, anchor - 8.5, anchor - 5.0]
        base[-1] = (anchor + 2.5) if surge else (anchor - 10.0)
    opens = base * (0.996 if surge else 1.004)
    highs = np.maximum(opens, base) * 1.002
    lows = np.minimum(opens, base) * 0.998
    vols = np.full(n, 100.0)
    vols[-1] = 240.0 if surge else 80.0
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": base, "volume": vols},
        index=idx,
    )


def test_closed_minute_candles_excludes_forming_15m_bar():
    from upbit_paper_trader import closed_minute_candles

    idx = pd.DatetimeIndex(
        [
            datetime(2026, 12, 27, 11, 0, tzinfo=KST),
            datetime(2026, 12, 27, 11, 15, tzinfo=KST),
        ]
    )
    df = pd.DataFrame({"close": [100.0, 102.0]}, index=idx)
    closed = closed_minute_candles(df, minutes=15, as_of=datetime(2026, 12, 27, 11, 20, tzinfo=KST))
    assert len(closed) == 1
    assert closed["close"].iloc[-1] == 100.0


def test_find_scalp_candidate_and_tight_brackets():
    from upbit_paper_trader import find_scalp_candidate

    bull_df = _make_scalp_15m_frame(surge=True)
    cand = find_scalp_candidate("KRW-SOL", "솔라나", bull_df, btc_regime_ok=True, turnover_24h=5e10)
    assert cand is not None
    assert cand["mode"] == "scalp"
    sl_pct = (1.0 - cand["stop_price"] / cand["current_price"]) * 100.0
    tp_pct = (cand["target_price"] / cand["current_price"] - 1.0) * 100.0
    assert 0.99 <= sl_pct <= 2.21
    assert 1.59 <= tp_pct <= 4.21
    assert (cand["target_price"] - cand["current_price"]) / (cand["current_price"] - cand["stop_price"]) >= 1.7

    # Blocked if BTC crash guard triggers, coin is a stablecoin, spread > 0.25%, or candle is bearish/low volume
    assert find_scalp_candidate("KRW-SOL", "솔라나", bull_df, btc_regime_ok=False) is None
    assert find_scalp_candidate("KRW-USDT", "테더", bull_df, btc_regime_ok=True) is None
    assert find_scalp_candidate("KRW-SOL", "솔라나", bull_df, btc_regime_ok=True, spread_pct=0.45) is None
    tight_cand = find_scalp_candidate("KRW-SOL", "솔라나", bull_df, btc_regime_ok=True, spread_pct=0.05)
    assert tight_cand is not None and tight_cand["spread_pct"] == 0.05
    bear_df = _make_scalp_15m_frame(surge=False)
    assert find_scalp_candidate("KRW-SOL", "솔라나", bear_df, btc_regime_ok=True) is None


def test_scalp_trailing_stop_overbought_exit_and_time_stop():
    from upbit_paper_trader import evaluate_scalp_exit

    # 1. Trailing stop ratchets up to breakeven+fees when peak >= +1.5%
    df_up = _make_scalp_15m_frame(surge=True, overbought=True)
    last_c = float(df_up["close"].iloc[-1])
    pos = {
        "buy_price": last_c * 0.98,  # +2.0% profit
        "stop_price": last_c * 0.965,
        "entry_ts": datetime(2026, 12, 27, 10, 0, tzinfo=KST).isoformat(timespec="seconds"),
    }
    should_exit, reason, new_stop = evaluate_scalp_exit(
        pos, df_up, now_ts=datetime(2026, 12, 27, 10, 45, tzinfo=KST)
    )
    assert new_stop is not None and new_stop > pos["buy_price"]
    assert should_exit is True and "과열 익절" in reason

    # 2. Time-stop fires after >= 4 hours (240 minutes)
    df_flat = _make_scalp_15m_frame(surge=True, overbought=False)
    pos_old = {
        "buy_price": float(df_flat["close"].iloc[-1]),
        "stop_price": float(df_flat["close"].iloc[-1]) * 0.985,
        "entry_ts": datetime(2026, 12, 27, 6, 0, tzinfo=KST).isoformat(timespec="seconds"),
    }
    ex_time, r_time, _ = evaluate_scalp_exit(
        pos_old, df_flat, now_ts=datetime(2026, 12, 27, 10, 15, tzinfo=KST)
    )
    assert ex_time is True and "시간청산" in r_time


def test_scalp_intraday_multiple_cycles_same_day_cooldown_and_broker(tmp_path):
    from upbit_paper_trader import update_scalp_account

    path = tmp_path / "upbit_scalp.json"
    orders: list[dict] = []

    def _fake_broker(**kwargs):
        orders.append(kwargs)
        return {"accepted": True, **kwargs}

    t1 = datetime(2026, 12, 27, 10, 0, tzinfo=KST)
    cands1 = pd.DataFrame(
        [
            {
                "ticker": "KRW-SOL",
                "name": "솔라나",
                "current_price": 200_000.0,
                "stop_price": 197_600.0,
                "target_price": 204_000.0,
                "turnover_24h": 5e10,
                "tv_score": 82,
                "tv_tags": "EMA9>21 돌파, VWAP 안착",
            }
        ]
    )
    a1 = update_scalp_account(
        t1, cands1, {}, data_path=path, ai_evaluator=None, broker_executor=_fake_broker
    )
    assert "KRW-SOL" in a1["holdings"]
    assert a1["holdings"]["KRW-SOL"]["mode"] == "scalp"
    assert len(orders) == 1 and orders[0]["side"] == "BUY"

    # 15 minutes later on the SAME day -> hits fast scalp TP (+2.0%) and exits!
    t2 = datetime(2026, 12, 27, 10, 15, tzinfo=KST)
    a2 = update_scalp_account(
        t2,
        cands1,  # same coin still in candidates -> cooldown must prevent immediate re-entry!
        {"KRW-SOL": {"open": 201_000.0, "high": 205_000.0, "low": 200_500.0, "close": 204_500.0}},
        data_path=path,
        ai_evaluator=None,
        broker_executor=_fake_broker,
    )
    assert "KRW-SOL" not in a2["holdings"]
    assert len(a2["closed_trades"]) == 1
    assert a2["closed_trades"][0]["reason"] == "목표익절"
    assert len(a2["history"]) == 1  # single daily equity snapshot updated cleanly in-place
    assert len(orders) == 2 and orders[1]["side"] == "SELL"
    assert orders[0]["idempotency_key"] != orders[1]["idempotency_key"]


def test_scalp_low_volatility_sleep_and_3_loss_circuit_breaker(tmp_path):
    from upbit_paper_trader import find_scalp_candidate, new_account, update_scalp_account, _save_account

    # 1. Flat ultra-low-volatility coin (ATR% < 0.28%) must sleep (return None)
    idx = pd.date_range("2026-12-26 00:00:00+09:00", periods=80, freq="15min")
    flat_c = np.linspace(1000.0, 1001.5, 80)
    flat_df = pd.DataFrame(
        {
            "open": flat_c * 0.9999,
            "high": flat_c * 1.0003,
            "low": flat_c * 0.9997,
            "close": flat_c,
            "volume": np.concatenate([np.full(79, 100.0), [300.0]]),
        },
        index=idx,
    )
    assert find_scalp_candidate("KRW-FLAT", "플랫", flat_df, btc_regime_ok=True, spread_pct=0.05) is None

    # 2. 3 consecutive losing exits trigger 2-hour circuit breaker pausing NEW entries
    from datetime import timedelta
    path = tmp_path / "circuit.json"
    acct = new_account()
    t_now = datetime(2026, 12, 27, 12, 0, tzinfo=KST)
    acct["trade_logs"] = [
        {"timestamp": (t_now - timedelta(minutes=90)).isoformat(), "side": "손절", "ticker": "KRW-A", "realized_pnl": -15000.0},
        {"timestamp": (t_now - timedelta(minutes=60)).isoformat(), "side": "손절", "ticker": "KRW-B", "realized_pnl": -12000.0},
        {"timestamp": (t_now - timedelta(minutes=30)).isoformat(), "side": "손절", "ticker": "KRW-C", "realized_pnl": -18000.0},
    ]
    _save_account(acct, path)

    fresh_cand = pd.DataFrame(
        [
            {
                "ticker": "KRW-SOL",
                "name": "솔라나",
                "current_price": 200_000.0,
                "stop_price": 197_500.0,
                "target_price": 204_500.0,
                "turnover_24h": 5e10,
                "tv_score": 85,
                "tv_tags": "15m 스캘핑",
            }
        ]
    )
    paused = update_scalp_account(
        t_now, fresh_cand, {}, data_path=path, ai_evaluator=None
    )
    assert "KRW-SOL" not in paused["holdings"]
    assert paused.get("scalp_circuit_until") is not None

    # After 2+ hours pass -> circuit breaker clears and new entries resume cleanly!
    t_later = datetime(2026, 12, 27, 14, 15, tzinfo=KST)
    resumed = update_scalp_account(
        t_later, fresh_cand, {}, data_path=path, ai_evaluator=None
    )
    assert "KRW-SOL" in resumed["holdings"]
    assert resumed.get("scalp_circuit_until") is None


def test_reset_all_bots_resets_three_accounts_to_2026_01_01_and_preserves_kill_switch(tmp_path):
    from live_executor import load_broker_ledger
    from paper_trader import INITIAL_CAPITAL as KR_CAP, load_account as load_kr
    from reset_all_bots import reset_all_bot_accounts
    from us_paper_trader import INITIAL_CAPITAL as US_CAP, load_account as load_us

    kr_p = tmp_path / "kr.json"
    us_p = tmp_path / "us.json"
    up_p = tmp_path / "upbit.json"
    lg_p = tmp_path / "ledger.json"

    up_p.write_text(
        json.dumps(
            {
                "initial_capital": INITIAL_CAPITAL,
                "start_date": "2026-12-12",
                "cash": 5_000_000,
                "holdings": {"KRW-BTC": {"shares": 0.05}},
                "history": [{"date": "20261227", "equity": 9_900_000}],
                "closed_trades": [{"ticker": "KRW-XRP"}],
                "trade_logs": [{"side": "매수"}],
                "last_updated_date": "20261227",
                "scalp_circuit_until": "2026-12-27T23:21:00+09:00",
                "scalp_ai_mode": "per_trade",
            }
        ),
        encoding="utf-8",
    )
    lg_p.write_text(
        json.dumps({"kill_switch": True, "daily_counts": {"20261227": 4}, "orders": [{"id": 1}]}),
        encoding="utf-8",
    )

    summary = reset_all_bot_accounts(kr_path=kr_p, us_path=us_p, upbit_path=up_p, ledger_path=lg_p)

    assert summary["kr"] == {"start_date": "2026-01-01", "cash": KR_CAP, "holdings": 0}
    assert summary["us"] == {"start_date": "2026-01-01", "cash": US_CAP, "holdings": 0}
    assert summary["upbit"] == {
        "start_date": "2026-01-01",
        "cash": INITIAL_CAPITAL,
        "holdings": 0,
        "ai_mode": "per_trade",
    }
    assert load_kr(kr_p)["start_date"] == "2026-01-01"
    assert load_us(us_p)["start_date"] == "2026-01-01"
    up_reset = load_account(up_p)
    assert up_reset["start_date"] == "2026-01-01"
    assert up_reset["holdings"] == {}
    assert up_reset.get("scalp_circuit_until") is None
    assert up_reset.get("scalp_ai_mode") == "per_trade"

    lg = load_broker_ledger(lg_p)
    assert lg["kill_switch"] is True
    assert lg["orders"] == []
    assert lg["daily_counts"] == {}

@pytest.fixture(autouse=True)
def simulated_approval(monkeypatch):
    """These tests check accounting, fees and order sequencing after a valid decision."""
    import upbit_paper_trader as paper
    from ai_decider import AIDecision
    def approve(**kw):
        verdict = dict(status="ok",approved=True,score=88)
        return AIDecision(True,88,"fixture","mock-astra",False,dict(gpt_primary=verdict,gpt_shadow=verdict))
    monkeypatch.setattr(paper,"evaluate_trade_candidate_sync",approve)
    monkeypatch.setattr(paper,"evaluate_gpt_exit_candidate_sync",approve)
