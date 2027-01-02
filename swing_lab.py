"""Independent paper-only controls. Never imports a brokerage or sends an order."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import logging
import math
import os
import sqlite3
import time

DATA = Path(__file__).resolve().parent / "data"
LAB = DATA / "swing_lab"
HORIZONS = {"KRX": (3, 5, 10), "US": (3, 5, 10), "UPBIT": (3, 5, 10)}
WEIGHT = {"KRX": .40, "US": .50, "UPBIT": .10}
FILES = {"KRX":"minhobot_paper.json","US":"us_paper.json","UPBIT":"upbit_paper.json"}
# Buy fee, sell fee + tax, estimated one-way execution friction for paper fills.
COST = {"KRX": (.00015,.00195,.0007), "US": (.0007,.0007,.0005), "UPBIT": (.0005,.0005,.001)}
STYLES = {"breakout":"돌파", "pullback":"눌림목", "range":"평균회귀", "weak":"축소",
          "crash":"진입 중지", "unknown":"데이터 대기"}
LOG = logging.getLogger(__name__)


def session_day(market, now=None):
    tz = ZoneInfo("America/New_York" if market == "US" else "Asia/Seoul")
    wall = now.astimezone(tz) if now else datetime.now(tz)
    if market == "UPBIT":
        wall -= timedelta(hours=9)
    return wall.date()


def paper_only():
    if any(os.getenv(key,"false").strip().lower() != "false" for key in ("LIVE_TRADING","TRADING_KILL_SWITCH")):
        raise RuntimeError("모의투자 전용 작업 중지")


def regime(frame):
    if frame is None or len(frame) < 50:
        return "unknown"
    x = frame["close"].astype(float).tail(50)
    if not all(math.isfinite(v) and v>0 for v in x):
        return "unknown"
    p = x.iloc[-1]
    if p/x.iloc[-2] < .96 or p/x.iloc[-6] < .92:
        return "crash"
    if p < x.mean()*.98 and p < x.tail(20).mean():
        return "weak"
    if p > x.tail(20).mean() > x.mean():
        return "breakout" if p/x.iloc[-21] > 1.05 else "pullback"
    return "range"


def preference(frame, state):
    if frame is None or len(frame)<21:
        return -1
    x = frame["close"].tail(21)
    p = x.iloc[-1]
    avg = x.tail(20).mean()
    if state == "breakout":
        return float(p/x.iloc[:-1].max())
    if state == "pullback":
        return float(-abs(p/avg-1))
    if state == "range":
        return float((p>x.iloc[-2]) + avg/p)
    return float(p/x.iloc[-21])


def _is_inverse_candidate(ticker: str, row_asset_type: Any = None, row_leverage: Any = None) -> bool:
    if str(row_asset_type or "") == "inverse_etf":
        return True
    try:
        if row_leverage is not None and int(row_leverage) < 0:
            return True
    except (TypeError, ValueError):
        pass
    try:
        from us_universe import is_inverse_etf
        return is_inverse_etf(str(ticker))
    except Exception:
        return False


def _is_leveraged_bull_candidate(ticker: str, row_asset_type: Any = None, row_leverage: Any = None) -> bool:
    if str(row_asset_type or "") == "leveraged_etf":
        return True
    try:
        if row_leverage is not None and int(row_leverage) >= 2:
            return True
    except (TypeError, ValueError):
        pass
    try:
        from us_universe import is_leveraged_bull_etf
        return is_leveraged_bull_etf(str(ticker))
    except Exception:
        return False


def rank(candidates, frames, state, col="ticker"):
    if candidates.empty or state == "unknown":
        return candidates.head(0)
    df = candidates.copy()
    asset_types = df["asset_type"].tolist() if "asset_type" in df.columns else [None] * len(df)
    leverages = df["leverage"].tolist() if "leverage" in df.columns else [None] * len(df)
    is_inv_list = [
        _is_inverse_candidate(t, at, lv) if col == "ticker" else False
        for t, at, lv in zip(df[col], asset_types, leverages)
    ]
    is_lev_bull_list = [
        _is_leveraged_bull_candidate(t, at, lv) if col == "ticker" else False
        for t, at, lv in zip(df[col], asset_types, leverages)
    ]
    if state == "crash":
        if not any(is_inv_list):
            return candidates.head(0)
        df = df.loc[is_inv_list].copy()
        is_inv_list = [True] * len(df)
        is_lev_bull_list = [False] * len(df)

    styles: list[float] = []
    scales: list[float] = []
    for t, is_inv, is_lev_bull in zip(df[col], is_inv_list, is_lev_bull_list):
        key = str(t).zfill(6) if col == "티커" else t
        frame = frames.get(key)
        if is_inv:
            if frame is None or len(frame) < 21:
                styles.append(-1.0)
                scales.append(0.0)
                continue
            x = frame["close"].tail(21)
            price = float(x.iloc[-1])
            avg = float(x.tail(20).mean())
            bounce = price > float(x.iloc[-2])
            styles.append(float(price / max(avg, 1e-9)) + (0.5 if bounce else 0.0))
            if state in {"crash", "weak"}:
                scales.append(1.0 if (price >= avg and bounce) else (0.65 if bounce else 0.0))
            elif state == "range":
                scales.append(0.65 if (price >= avg and bounce) else 0.0)
            else:
                scales.append(0.0)
        elif is_lev_bull:
            if frame is None or len(frame) < 21:
                styles.append(-1.0)
                scales.append(0.0)
                continue
            x = frame["close"].tail(21)
            price = float(x.iloc[-1])
            avg = float(x.tail(20).mean())
            bounce = price > float(x.iloc[-2])
            styles.append(float(price / max(avg, 1e-9)) + (0.5 if bounce else 0.0))
            # +2/+3 leveraged bull ETFs allowed ONLY in confirmed uptrend (breakout/pullback); blocked in range/weak/crash
            if state in {"breakout", "pullback"}:
                scales.append(1.0 if (price >= avg and bounce) else (0.65 if bounce else 0.0))
            else:
                scales.append(0.0)
        else:
            styles.append(preference(frame, state))
            if frame is None or len(frame) < 21:
                scales.append(0.0)
                continue
            x = frame["close"].tail(21)
            price = float(x.iloc[-1])
            avg = float(x.tail(20).mean())
            bounce = price > x.iloc[-2]
            if state == "breakout":
                scales.append(1.0 if price >= x.iloc[:-1].max() * 0.99 else 0.5)
            elif state == "pullback":
                scales.append(1.0 if bounce and abs(price / avg - 1) < 0.035 else 0.5)
            elif state == "range":
                scales.append(1.0 if bounce and price <= avg else 0.35)
            else:
                scales.append(1.0 if bounce else 0.0)
    df["_style"] = styles
    df["_risk_scale"] = scales
    return df[df["_risk_scale"] > 0].sort_values(["_risk_scale", "_style"], ascending=False, kind="stable")


def equity(account):
    return float(account["cash"]) + sum(p["current_price"]*p["shares"] for p in account["holdings"].values())


def drawdown(account):
    peak = float(account["initial_capital"])
    worst = 0.
    for row in account["history"] + [{"equity":equity(account)}]:
        val = float(row["equity"])
        peak = max(peak,val)
        if peak>0:
            worst = max(worst,1-val/peak)
    return peak,max(worst,account.get("max_drawdown",0))


def mark(account):
    peak,worst = drawdown(account)
    account["equity_peak"] = max(account.get("equity_peak",0),peak)
    account["max_drawdown"] = max(worst,1-equity(account)/account["equity_peak"])


def allowance(account, market, day, ticker, price, stop, slot, state, group="", *, leverage=1, single_stock=None):
    """Weights use independent normalized sleeves, never combine USD with KRW."""
    paper_only()
    eff_lev = int(leverage) if leverage is not None else 1
    is_inverse = market == "US" and eff_lev < 0
    is_lev_bull = market == "US" and eff_lev >= 2
    if state not in STYLES or state == "unknown" or not 0 < stop < price:
        return 0
    if state == "crash" and not is_inverse:
        return 0
    lev_profile = None
    if market == "US":
        from us_universe import check_position_exposure_limits, get_instrument_meta, get_risk_profile
        meta = get_instrument_meta(ticker)
        # Enforce base-stock <-> single-stock ETF & index <-> leveraged/inverse ETF overlap limits for ALL US entries
        exp_ok, _ = check_position_exposure_limits(account.get("holdings", {}), ticker)
        if not exp_ok:
            return 0
        if is_inverse or is_lev_bull or meta.asset_type in {"leveraged_etf", "inverse_etf"}:
            eff_ss = meta.single_stock if single_stock is None else bool(single_stock)
            eff_lev = meta.leverage if (leverage == 1 and meta.leverage != 1) else eff_lev
            is_inverse = eff_lev < 0
            is_lev_bull = eff_lev >= 2
            lev_profile = get_risk_profile(eff_lev, single_stock=eff_ss)
            if is_inverse:
                if state in {"breakout", "pullback"}:
                    return 0
                if state == "range" and not lev_profile.allow_in_range:
                    return 0
            elif is_lev_bull:
                if state not in {"breakout", "pullback"}:
                    return 0
    rows = account.get("trade_logs",[])
    if any(r["ticker"]==ticker and r.get("trade_date")==day for r in rows):
        return 0
    positions = list(account["holdings"].values())
    if group and sum((p.get("risk_group") or group_for(market,p.get("ticker",""),{}))==group for p in positions) >= 2:
        return 0
    nav = equity(account)
    peak = max(account.get("equity_peak",0),drawdown(account)[0])
    prior = next((r["equity"] for r in reversed(account["history"]) if r["date"]<day),account["initial_capital"])
    if account.get("risk_halt_day")==day:
        return 0
    if not math.isfinite(nav) or nav <= max(.98*prior,.9*peak):
        account["risk_halt_day"] = day
        return 0
    # 10% cash reserve, <= 1% risk per entry (strictly scaled lower for +2/+3, -1/-2/-3 & single-stock ETFs), <= 4% risk to stops.
    buy,sell,base_slip = COST[market]
    slip = lev_profile.est_slippage if lev_profile is not None else base_slip
    risk = 1-stop/price+buy+sell+2*slip+.003
    used = sum(max(0,p["current_price"]-p["stop_price"]*(1-sell-float(p.get("paper_slip",base_slip))))*p["shares"] for p in positions)
    if lev_profile is not None:
        if is_inverse:
            scale = {"weak":1.0, "crash":1.0, "range":0.65}.get(state, 0.0)
        else:
            scale = {"breakout":1.0, "pullback":0.85}.get(state, 0.0)
        maximum = min(lev_profile.max_weight_nav*nav, lev_profile.max_risk_per_trade_nav*nav/risk, (.04*nav-used)/risk)
    else:
        scale = {"weak":.25, "range":.65}.get(state,1.)
        maximum = min(.20*nav,.01*nav/risk,(.04*nav-used)/risk)
    return max(0,min(slot,account["cash"]-.10*nav,scale*maximum))


def quote_fill(market, quote, side, slot=0, *, slippage_override=None):
    """No filling against zero volume. A thin quote may fill only a part of the requested buy."""
    if not quote or not 0 <= time.time()-quote.get("timestamp",0) <= (180 if market=="US" else 90):
        return None,0
    price = float(quote["close"])
    if not math.isfinite(price) or price <= 0:
        return None,0
    slip = float(slippage_override) if slippage_override is not None else COST[market][2]
    if side=="SELL":
        return price*(1-slip),0
    depth = quote.get("depth",0)
    if not math.isfinite(depth) or depth<=0 or quote.get("spread",0)>.003:
        return None,0
    return price*(1+slip),min(slot,price*depth)


def readiness(market, account):
    from strategy_feedback import completed_legs
    closed = {}
    for t in completed_legs(account):
        key = t.get("learning_id")
        entry = t.get("gpt_shadow") or {}
        if (not key or entry.get("status")!="ok" or not entry.get("approved")
                or (market=="UPBIT" and t.get("strategy")!="swing")):
            continue
        if t.get("realized_pnl") is None:
            continue
        closed[key] = closed.get(key,0)+float(t["realized_pnl"])
    n = len(closed)
    gains = sum(max(0,v) for v in closed.values())
    losses = sum(max(0,-v) for v in closed.values())
    pf = gains/losses if losses else (float("inf") if gains > 0 else None)
    win = 100*sum(v>0 for v in closed.values())/n if n else None
    mean = (gains-losses)/n if n else None
    _,dd = drawdown(account)
    buys = [
        (t.get("trade_date"), t["ticker"])
        for t in account.get("trade_logs", [])
        if t.get("side") in {"매수", "BUY"}
        and t.get("trade_date")
        and (market != "UPBIT" or "스캘" not in str(t.get("reason", "")))
    ]
    dup = len(buys)-len(set(buys))
    hist = account["history"]
    days = 0
    if buys and hist:
        try:
            days = (datetime.strptime(hist[-1]["date"],"%Y%m%d")-datetime.strptime(buys[0][0],"%Y%m%d")).days
        except (TypeError,ValueError):
            pass
    pf_ok = (pf is not None and pf >= 1.3)
    ready = bool(n>=100 and days>=90 and win is not None and win>=55 and pf_ok and mean is not None and mean>0 and dd<=.10 and not dup)
    return dict(n=n,win=win,pf=None if (pf is not None and not math.isfinite(pf)) else pf,mean=mean,dd=100*dd,days=days,dup=dup,paper_criteria=ready,sync="미검증")


_INITIALIZED_DBS: set[str] = set()


@contextmanager
def db():
    if os.getenv("PYTEST_CURRENT_TEST") and LAB.resolve() == (DATA / "swing_lab").resolve():
        raise RuntimeError("pytest 실행 중 운영 swing_lab DB 쓰기 차단")
    LAB.mkdir(mode=0o700,parents=True,exist_ok=True)
    db_file = LAB/"paper.sqlite3"
    conn = sqlite3.connect(db_file,timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        key = str(db_file.resolve())
        if key not in _INITIALIZED_DBS:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                conn.executescript("""
                CREATE TABLE IF NOT EXISTS votes(
                  id INTEGER PRIMARY KEY, market TEXT, day TEXT, ticker TEXT, action TEXT,
                  stamp TEXT, state TEXT, result TEXT, score INTEGER, price REAL, stop REAL, target REAL,
                  models TEXT, reason TEXT, UNIQUE(market,stamp,ticker,action));
                CREATE INDEX IF NOT EXISTS vote_days ON votes(market,day);
                CREATE TABLE IF NOT EXISTS outcomes(
                  vote INTEGER, horizon INTEGER, net REAL, label TEXT, available_at TEXT,
                  PRIMARY KEY(vote,horizon));
                CREATE TABLE IF NOT EXISTS reviews(
                  market TEXT, day TEXT, status TEXT, note TEXT, updated_at REAL, PRIMARY KEY(market,day));
                CREATE TABLE IF NOT EXISTS candidates(
                  id INTEGER PRIMARY KEY, market TEXT, day TEXT, stamp TEXT, ticker TEXT, name TEXT,
                  stage TEXT, status TEXT, reason TEXT, price REAL, stop REAL, target REAL,
                  planned_rr REAL, details_json TEXT,
                  UNIQUE(market,day,ticker,stage,status));
                CREATE INDEX IF NOT EXISTS candidate_days ON candidates(market,day);
                """)
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(outcomes)").fetchall()}
                if "available_at" not in cols:
                    conn.execute("ALTER TABLE outcomes ADD COLUMN available_at TEXT")
                rcols = {r["name"] for r in conn.execute("PRAGMA table_info(reviews)").fetchall()}
                if "updated_at" not in rcols:
                    conn.execute("ALTER TABLE reviews ADD COLUMN updated_at REAL")
                vcols = {r["name"] for r in conn.execute("PRAGMA table_info(votes)").fetchall()}
                for col_name, col_type in (
                    ("decision_id", "TEXT"),
                    ("learning_id", "TEXT"),
                    ("name", "TEXT"),
                    ("detail_status", "TEXT"),
                    ("input_json", "TEXT"),
                    ("local_json", "TEXT"),
                    ("gemini_json", "TEXT"),
                    ("astra_json", "TEXT"),
                    ("execution_json", "TEXT"),
                    ("realized_json", "TEXT"),
                ):
                    if col_name not in vcols:
                        conn.execute(f"ALTER TABLE votes ADD COLUMN {col_name} {col_type}")
                conn.execute("CREATE INDEX IF NOT EXISTS vote_decision_id ON votes(decision_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS vote_learning_id ON votes(learning_id)")
            _INITIALIZED_DBS.add(key)
        with conn:
            yield conn
    finally:
        conn.close()


def build_decision_record(
    *,
    market: str,
    ticker: str,
    name: str,
    action: str,
    ai_decision: Any,
    decision_price: float | None = None,
    entry_price: float | None = None,
    stop_price: float | None = None,
    target_price: float | None = None,
    lab_day: str | None = None,
    regime: str | None = None,
    approved_override: bool | None = None,
    reason_override: str | None = None,
    final_status_override: str | None = None,
    learning_id: str | None = None,
    tv_score: int | None = None,
    tv_tags: str | None = None,
    ml_win_prob: float | None = None,
    extra_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a unified, traceable decision record preserving local quant, Gemini, Astra, and inputs."""
    import hashlib
    details = dict(getattr(ai_decision, "details", None) or {})
    gpt = dict(details.get("gpt_primary") or details.get("gpt_shadow") or {})
    local_q = dict(details.get("local_quant") or {})
    if not local_q and details.get("local_score") is not None:
        local_q = {
            "status": "ok",
            "score": details.get("local_score"),
            "summary": details.get("summary") or "",
        }
    if tv_score is not None and local_q.get("tv_score") is None:
        local_q["tv_score"] = tv_score
    if tv_tags and not local_q.get("tv_tags"):
        local_q["tv_tags"] = tv_tags
    if ml_win_prob is not None and local_q.get("ml_win_prob_pct") is None:
        local_q["ml_win_prob_pct"] = ml_win_prob

    gemini_adv = details.get("gemini_advisory")
    if not isinstance(gemini_adv, dict):
        g_st = gpt.get("gemini_status")
        gemini_adv = {"status": g_st or "uncalled", "model": "", "note": "", "reason": ""}

    now_kst = datetime.now(ZoneInfo("Asia/Seoul"))
    ts = now_kst.isoformat(timespec="milliseconds")
    eff_approved = bool(getattr(ai_decision, "approved", False)) if approved_override is None else bool(approved_override)
    eff_reason = str(reason_override if reason_override is not None else getattr(ai_decision, "reason", "") or "")
    gpt_status = str(gpt.get("status") or ("skipped" if getattr(ai_decision, "skipped", False) else "unavailable"))
    if final_status_override:
        eff_status = final_status_override
    elif getattr(ai_decision, "skipped", False):
        eff_status = "skipped"
    elif gpt_status == "ok":
        if eff_approved:
            eff_status = "approve"
        elif "미체결" in eff_reason:
            eff_status = "no_fill"
        else:
            eff_status = "reject"
    else:
        eff_status = gpt_status  # limit / error / invalid / unavailable / uncalled

    eff_dec_price = decision_price if decision_price is not None else entry_price
    eff_entry = entry_price if entry_price is not None else decision_price
    planned_rr = None
    if (
        isinstance(eff_dec_price, (int, float))
        and isinstance(stop_price, (int, float))
        and isinstance(target_price, (int, float))
        and 0 < stop_price < eff_dec_price < target_price
    ):
        planned_rr = round((target_price - eff_dec_price) / (eff_dec_price - stop_price), 3)

    dec_id = str(details.get("decision_id") or "")
    if not dec_id:
        raw_sig = f"{market}:{ts}:{ticker}:{action}"
        dec_id = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]

    input_snap = dict(details.get("input_snapshot") or {})
    input_snap.setdefault("market", market)
    input_snap.setdefault("action", action.upper())
    input_snap.setdefault("ticker", ticker)
    input_snap.setdefault("decision_price", eff_dec_price)
    input_snap.setdefault("stop_price", stop_price)
    input_snap.setdefault("target_price", target_price)
    input_snap.setdefault("planned_rr", planned_rr)
    if regime:
        input_snap["regime"] = regime
    if tv_score is not None:
        input_snap["tv_score"] = tv_score
    if tv_tags:
        input_snap["tv_tags"] = tv_tags
    if isinstance(extra_input, dict):
        for k, v in extra_input.items():
            if v is not None:
                input_snap[k] = v

    return {
        "decision_id": dec_id,
        "learning_id": learning_id,
        "timestamp": ts,
        "lab_day": lab_day or session_day(market, now_kst).strftime("%Y%m%d"),
        "regime": regime or "unknown",
        "market": market,
        "ticker": ticker,
        "name": name or ticker,
        "action": action.upper(),
        "approved": eff_approved,
        "final_status": eff_status,
        "score": int(getattr(ai_decision, "score", 0) or 0),
        "reason": eff_reason,
        "model": str(getattr(ai_decision, "model", "") or ""),
        "decision_price": eff_dec_price,
        "entry_price": eff_entry,
        "stop_price": stop_price,
        "target_price": target_price,
        "planned_rr": planned_rr,
        "tv_score": tv_score if tv_score is not None else local_q.get("tv_score"),
        "tv_tags": tv_tags or local_q.get("tv_tags"),
        "ml_win_prob": ml_win_prob if ml_win_prob is not None else local_q.get("ml_win_prob_pct"),
        "local_quant": local_q,
        "gemini_advisory": gemini_adv,
        "gpt_shadow": gpt,
        "input_snapshot": input_snap,
        "strategy_version": "ruleset-3",
        "prompt_version": "astra-v2",
    }


def _safe_json_dump(obj: Any) -> str | None:
    if obj is None or obj == {} or obj == []:
        return None
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return None


def archive(market, account, day=None, *, import_old=False):
    """Persist all recent account decisions idempotently with full 3-model traceability."""
    try:
        with db() as c:
            for row in account.get("ai_decisions", []):
                ts = row.get("timestamp")
                if not ts:
                    continue
                if not row.get("lab_day"):
                    if not import_old:
                        continue
                    wall = datetime.fromisoformat(ts)
                    row = dict(row, lab_day=session_day(market, wall).strftime("%Y%m%d"), regime=row.get("regime") or "legacy")
                    if market == "UPBIT":
                        row["action"] = "LEGACY"
                v = row.get("gpt_shadow") or {}
                reason_txt = str(row.get("reason") or "")
                status = str(v.get("status") or row.get("final_status") or "unavailable")
                # Keep votes.result backwards-compatible while storing granular detail_status
                result = "unavailable"
                detail_status = str(row.get("final_status") or status)
                if status == "ok":
                    if row.get("approved"):
                        result = "approve"
                        detail_status = "approve"
                    elif "미체결" in reason_txt or detail_status == "no_fill":
                        result = "no_fill"
                        detail_status = "no_fill"
                    else:
                        result = "reject"
                        detail_status = "reject"
                elif detail_status == "no_fill":
                    result = "no_fill"

                dec_id = row.get("decision_id")
                learn_id = row.get("learning_id")
                local_j = _safe_json_dump(row.get("local_quant"))
                gemini_j = _safe_json_dump(row.get("gemini_advisory"))
                astra_j = _safe_json_dump(v)
                input_j = _safe_json_dump(row.get("input_snapshot"))
                exec_j = _safe_json_dump(row.get("execution"))
                real_j = _safe_json_dump(row.get("realized"))

                c.execute(
                    """INSERT OR IGNORE INTO votes(
                        market,day,ticker,action,stamp,state,result,score,
                        price,stop,target,models,reason,
                        decision_id,learning_id,name,detail_status,
                        input_json,local_json,gemini_json,astra_json,execution_json,realized_json
                       ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        market,
                        row["lab_day"],
                        row["ticker"],
                        row["action"],
                        ts,
                        row.get("regime", "unknown"),
                        result,
                        row.get("score"),
                        row.get("decision_price") if row.get("decision_price") is not None else row.get("entry_price"),
                        row.get("stop_price"),
                        row.get("target_price"),
                        json.dumps(v.get("trial", {})),
                        reason_txt[:350],
                        dec_id,
                        learn_id,
                        row.get("name"),
                        detail_status,
                        input_j,
                        local_j,
                        gemini_j,
                        astra_j,
                        exec_j,
                        real_j,
                    ),
                )
                # Backfill execution/learning_id links if row already existed by decision_id
                if dec_id and (learn_id or exec_j or real_j):
                    c.execute(
                        """UPDATE votes SET
                            learning_id = COALESCE(learning_id, ?),
                            execution_json = COALESCE(?, execution_json),
                            realized_json = COALESCE(?, realized_json)
                           WHERE decision_id = ?""",
                        (learn_id, exec_j, real_j, dec_id),
                    )
                if isinstance(row, dict) and not import_old:
                    row["_archived"] = True
        return True
    except Exception:
        LOG.exception("모의 판정 보관 지연")
        if import_old:
            raise
        return False


def record_candidate_event(
    *,
    market: str,
    day: str,
    ticker: str,
    name: str = "",
    stage: str = "pre_astra",
    status: str = "dropped",
    reason: str = "",
    price: float | None = None,
    stop: float | None = None,
    target: float | None = None,
    details: dict[str, Any] | None = None,
) -> bool:
    """Persist pre-Astra candidate drops, re-review waits, limit blocks, and data errors for opportunity tracking."""
    try:
        ts = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="milliseconds")
        rr = (
            round((target - price) / (price - stop), 3)
            if (isinstance(price, (int, float)) and isinstance(stop, (int, float)) and isinstance(target, (int, float)) and 0 < stop < price < target)
            else None
        )
        with db() as c:
            c.execute(
                """INSERT OR REPLACE INTO candidates(
                    market, day, stamp, ticker, name, stage, status, reason,
                    price, stop, target, planned_rr, details_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    market,
                    str(day),
                    ts,
                    str(ticker),
                    str(name or ticker),
                    str(stage),
                    str(status),
                    str(reason or "")[:300],
                    price,
                    stop,
                    target,
                    rr,
                    _safe_json_dump(details),
                ),
            )
        return True
    except Exception:
        LOG.warning("후보 탈락 기록 보류(%s %s)", market, ticker)
        return False


def fetch_candidate_events(market: str, *, day: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    """Read recorded pre-Astra candidate drop/wait/error events from SQLite."""
    if not (LAB / "paper.sqlite3").is_file():
        return []
    try:
        with db() as c:
            if day:
                rows = c.execute(
                    "SELECT * FROM candidates WHERE market=? AND day=? ORDER BY stamp DESC LIMIT ?",
                    (market, str(day), int(limit)),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM candidates WHERE market=? ORDER BY stamp DESC LIMIT ?",
                    (market, int(limit)),
                ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def link_fill(market: str, decision_id: str | None, learning_id: str | None, execution: dict[str, Any]) -> None:
    """Attach confirmed paper fill details directly to the originating vote record in SQLite."""
    if not decision_id and not learning_id:
        return
    try:
        exec_j = _safe_json_dump(execution)
        with db() as c:
            if decision_id:
                c.execute(
                    """UPDATE votes SET learning_id=COALESCE(?, learning_id), execution_json=?
                       WHERE market=? AND decision_id=?""",
                    (learning_id, exec_j, market, decision_id),
                )
            elif learning_id:
                c.execute(
                    """UPDATE votes SET execution_json=?
                       WHERE market=? AND learning_id=?""",
                    (exec_j, market, learning_id),
                )
    except Exception:
        LOG.warning("체결 연결 기록 보류(%s)", market)


def link_closed_trade(market: str, learning_id: str | None, realized: dict[str, Any]) -> None:
    """Attach realized closed-trade P&L back to the originating BUY vote record."""
    if not learning_id:
        return
    try:
        real_j = _safe_json_dump(realized)
        with db() as c:
            c.execute(
                """UPDATE votes SET realized_json=?
                   WHERE market=? AND learning_id=? AND action='BUY'""",
                (real_j, market, learning_id),
            )
    except Exception:
        LOG.warning("청산 성과 연결 기록 보류(%s)", market)


def fetch_traceable_decisions(market: str, *, ticker: str | None = None, limit: int = 150) -> list[dict[str, Any]]:
    """Read permanent, non-truncated traceable decisions (with counterfactual outcomes) from SQLite."""
    if not (LAB / "paper.sqlite3").is_file():
        return []
    try:
        with db() as c:
            params: list[Any] = [market]
            where = "WHERE v.market = ?"
            if ticker:
                where += " AND v.ticker = ?"
                params.append(ticker)
            params.append(int(limit))
            rows = c.execute(
                f"""SELECT v.*,
                    (SELECT json_group_array(json_object('horizon', o.horizon, 'net', o.net, 'label', o.label, 'available_at', o.available_at))
                     FROM outcomes o WHERE o.vote = v.id) AS outcomes_json
                    FROM votes v {where}
                    ORDER BY v.stamp DESC, v.id DESC LIMIT ?""",
                tuple(params),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            def _load(k):
                raw = d.get(k)
                if not raw:
                    return None
                try:
                    return json.loads(raw)
                except Exception:
                    return None
            astra = _load("astra_json") or {}
            gemini = _load("gemini_json") or {}
            local_q = _load("local_json") or {}
            inp = _load("input_json") or {}
            exec_info = _load("execution_json")
            real_info = _load("realized_json")
            outcomes = _load("outcomes_json") or []
            det_status = d.get("detail_status") or d.get("result") or "unavailable"
            out.append(
                {
                    "vote_id": d["id"],
                    "decision_id": d.get("decision_id"),
                    "learning_id": d.get("learning_id"),
                    "timestamp": d.get("stamp"),
                    "lab_day": d.get("day"),
                    "regime": d.get("state"),
                    "market": d.get("market"),
                    "ticker": d.get("ticker"),
                    "name": d.get("name") or d.get("ticker"),
                    "action": d.get("action"),
                    "approved": det_status == "approve" or d.get("result") == "approve",
                    "final_status": det_status,
                    "score": d.get("score"),
                    "reason": d.get("reason") or "",
                    "decision_price": d.get("price"),
                    "entry_price": d.get("price"),
                    "stop_price": d.get("stop"),
                    "target_price": d.get("target"),
                    "planned_rr": inp.get("planned_rr"),
                    "local_quant": local_q,
                    "gemini_advisory": gemini,
                    "gpt_shadow": astra,
                    "input_snapshot": inp,
                    "execution": exec_info,
                    "realized": real_info,
                    "outcomes": [o for o in outcomes if isinstance(o, dict) and o.get("horizon") is not None],
                }
            )
        return out
    except Exception:
        return []


def annotate(account, day, state, price, *, market=None):
    row = account["ai_decisions"][-1]
    row.update(lab_day=day, regime=state)
    row.setdefault("decision_price", price)
    row.setdefault("entry_price", price)
    if market:
        # Retry any previously unarchived decisions together with the newest row
        pending = [r for r in account["ai_decisions"] if not r.get("_archived")]
        archive(market, {"ai_decisions": pending}, day)
    # Never evict unarchived records from JSON if SQLite transiently failed
    unarchived = [r for r in account["ai_decisions"] if not r.get("_archived")]
    archived = [r for r in account["ai_decisions"] if r.get("_archived")]
    if len(archived) > 200:
        keep_ids = {id(r) for r in archived[-200:]} | {id(r) for r in unarchived}
        account["ai_decisions"] = [r for r in account["ai_decisions"] if id(r) in keep_ids]
    elif not market and len(account["ai_decisions"]) > 200:
        account["ai_decisions"] = account["ai_decisions"][-200:]

def group_for(market,ticker,row):
    if market=="UPBIT":
        return "major" if ticker in ("KRW-BTC","KRW-ETH") else "alt"
    if market=="KRX":
        from kr_fast_scanner import KR_LEADER_UNIVERSE
        return next((r[3] for r in KR_LEADER_UNIVERSE if r[0]==ticker),str(row.get("섹터","기타")))
    try:
        from us_universe import get_instrument_meta
        return get_instrument_meta(ticker).risk_group
    except Exception:
        for basket in ("NVDA AMD AVGO MU QCOM", "MSFT CRM ADBE ORCL PLTR CRWD PANW",
                       "BAC JPM V MA","LLY JNJ UNH","AMZN HD COST WMT","META GOOGL NFLX"):
            if ticker in basket.split():
                return basket.split()[0]
        return ticker

def archive_scan(market,ticker,metrics,result):
    if result.get("cached"):
        return
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    row = dict(timestamp=now.isoformat(),lab_day=session_day(market,now).strftime("%Y%m%d"),
               action="SCAN",ticker=ticker,regime="screen",gpt_shadow=result,
               approved=result.get("approved") is True and (result.get("score") or 0)>=65,
               score=result.get("score"),reason=result.get("reason",""),entry_price=metrics.get("price"),
               stop_price=metrics.get("stop"),target_price=metrics.get("target"))
    archive(market,{"ai_decisions":[row]})


def completed_context(market, as_of=None):
    """Report sufficiently populated, maturity-verified hypothetical cells separately from filled P&L.

    Rows lacking available_at (legacy/unverified) or maturing on/after as_of are excluded
    (treated as '미확인') so future outcomes can never leak into Astra prompts.
    """
    if not (LAB/"paper.sqlite3").is_file():
        return {}
    cutoff = str(as_of or session_day(market).strftime("%Y%m%d"))
    with db() as c:
        rows = c.execute("""SELECT state,result,COUNT(*) AS n,round(avg(net),2) AS avg_net_pct FROM votes v
            JOIN outcomes o ON v.id=o.vote WHERE v.market=? AND action='BUY' AND net IS NOT NULL
            AND o.available_at IS NOT NULL AND o.available_at < ?
            AND horizon=? AND state!='legacy' GROUP BY state,result HAVING COUNT(*)>=10 ORDER BY n DESC LIMIT 6""",
            (market,cutoff,HORIZONS[market][1])).fetchall()
        missing_n = c.execute("""SELECT COUNT(*) FROM votes v JOIN outcomes o ON v.id=o.vote
            WHERE v.market=? AND action='BUY' AND horizon=? AND (o.available_at IS NULL OR o.available_at='')""",
            (market,HORIZONS[market][1])).fetchone()[0]
    out = {}
    if rows:
        out["hypothetical_next_open_only"] = [dict(r) for r in rows]
    elif missing_n:
        out["hypothetical_next_open_status"] = "미확인"
    return out


def experience(market, day, ticker, state, price, stop, target):
    """Find mature comparable cases strictly requiring outcome maturity available_at < day."""
    if not (LAB/"paper.sqlite3").is_file() or not 0 < stop < price < target:
        return {}
    risk = (price-stop)/price
    reward_risk = (target-price)/(price-stop)
    with db() as c:
        rows = c.execute("""SELECT v.day,v.ticker,v.result,v.score,v.price,v.stop,v.target,o.net,o.label,o.available_at
            FROM votes v JOIN outcomes o ON o.vote=v.id
            WHERE v.market=? AND v.day<? AND o.available_at IS NOT NULL AND o.available_at < ?
            AND v.action='BUY' AND v.state=?
            AND v.result IN ('approve','reject') AND o.horizon=5 AND o.net IS NOT NULL
            AND COALESCE(o.label,'') NOT IN ('시가 진입 보류','익일 거래없음 미체결')
            AND v.price>v.stop AND v.target>v.price
            ORDER BY v.day DESC,v.id DESC LIMIT 500""",(market,day,day,state)).fetchall()
    groups = {}
    seen = set()
    for row in rows:
        key = (row["day"],row["ticker"])
        if key in seen:
            continue
        seen.add(key)
        case_risk = (row["price"]-row["stop"])/row["price"]
        case_rr = (row["target"]-row["price"])/(row["price"]-row["stop"])
        distance = abs(case_risk-risk)/.025+abs(case_rr-reward_risk)/.65
        if distance>1.5:
            continue
        group = ("approved" if row["result"]=="approve" else "rejected") + ("_gain" if row["net"]>0 else "_loss")
        groups.setdefault(group,[]).append((distance,round(row["net"],2)))
    if len(groups)<4 or sum(map(len,groups.values()))<20 or min(map(len,groups.values()))<2:
        return {}
    return {"sessions":5,"kind":"simulated_next_open_net_pct",
            "groups":{k:{"n":len(rows),"examples":[n for _,n in sorted(rows)[:2]]} for k,rows in groups.items()}}
