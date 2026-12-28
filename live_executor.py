"""Persistent, idempotent, risk-guarded broker execution engine for 3 bots, chart signals, and webhooks.

Bridges BUY/SELL signals from:
  - KR Stock Bot (paper_trader.py) -> KiwoomBrokerAdapter (default) or KISBrokerAdapter (KRX)
  - US Stock Bot (us_paper_trader.py) -> KiwoomBrokerAdapter (default) or KISBrokerAdapter (US)
  - Coin Bot (upbit_paper_trader.py) -> UpbitBrokerAdapter (UPBIT)
  - Tab 1 Chart 1-Click Signal Order -> Kiwoom / KIS / Upbit
  - TradingView /webhook/tradingview -> Kiwoom / KIS / Upbit

Safety guarantees:
  1. Persistent Kill Switch (env TRADING_KILL_SWITCH=true OR UI toggle saved to disk).
  2. Persistent Daily Order Counter across restarts & cron runs.
  3. Deterministic Idempotency Key (prevents duplicate buys/sells on reruns).
  4. Automatic Per-Order Notional Cap scaling (MAX_ORDER_KRW / MAX_ORDER_USD).
  5. Safe DRY RUN default whenever LIVE_TRADING=false; clear key check when LIVE_TRADING=true.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Generator
from zoneinfo import ZoneInfo

import pandas as pd

from broker_adapters import (
    BrokerOrderResponse,
    KISBrokerAdapter,
    KiwoomBrokerAdapter,
    OrderGuard,
    RiskGuardConfig,
    UpbitBrokerAdapter,
    resolve_stock_broker,
)
from security_guard import DEFAULT_SECURITY_AUDIT_PATH, append_security_event


def _audit_path_for_ledger(ledger_path: Path) -> Path:
    return DEFAULT_SECURITY_AUDIT_PATH if Path(ledger_path) == DEFAULT_LEDGER_PATH else Path(ledger_path).parent / "security_audit.jsonl"

LOGGER = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")
DEFAULT_LEDGER_PATH = Path(__file__).resolve().parent / "data" / "broker_order_ledger.json"


def _empty_ledger() -> dict[str, Any]:
    return {
        "kill_switch": False,
        "daily_counts": {},
        "scalp_daily_counts": {},
        "daily_notional_krw": {},
        "daily_notional_usd": {},
        "recent_accepted_ts": [],
        "consecutive_errors": 0,
        "idempotency_keys": [],
        "orders": [],
    }


@contextmanager
def _ledger_lock(path: Path) -> Generator[None, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def load_broker_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    path = Path(ledger_path)
    if not path.exists():
        return _empty_ledger()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _empty_ledger()
    except Exception:
        return _empty_ledger()
    data.setdefault("kill_switch", False)
    data.setdefault("daily_counts", {})
    data.setdefault("scalp_daily_counts", {})
    data.setdefault("daily_notional_krw", {})
    data.setdefault("daily_notional_usd", {})
    data.setdefault("recent_accepted_ts", [])
    data.setdefault("consecutive_errors", 0)
    data.setdefault("idempotency_keys", [])
    data.setdefault("orders", [])
    return data


def _save_broker_ledger(ledger: dict[str, Any], ledger_path: Path) -> None:
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            temp_path = tmp.name
            json.dump(ledger, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        if os.name != "nt":
            try:
                os.chmod(temp_path, 0o600)
            except OSError:
                pass
        os.replace(temp_path, path)
        if os.name != "nt":
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def set_ui_kill_switch(enabled: bool, *, ledger_path: Path = DEFAULT_LEDGER_PATH) -> bool:
    """Persist emergency kill-switch state across restarts and cron jobs."""
    path = Path(ledger_path)
    with _ledger_lock(path):
        ledger = load_broker_ledger(path)
        ledger["kill_switch"] = bool(enabled)
        if not enabled:
            ledger["consecutive_errors"] = 0
        _save_broker_ledger(ledger, path)
    try:
        append_security_event(
            "KILL_SWITCH_ON" if enabled else "KILL_SWITCH_OFF",
            "UI 킬스위치가 활성화되었습니다 (모든 브로커 주문 차단)."
            if enabled
            else "UI 킬스위치가 해제되었습니다 (주문 허용).",
            severity="WARNING" if enabled else "INFO",
            audit_path=_audit_path_for_ledger(path),
        )
    except Exception:
        pass
    return bool(enabled)


def _is_dashboard_lock_ready() -> bool:
    return (
        len(os.getenv("APP_ACCESS_PASSWORD", "").strip()) >= 8
        and len(os.getenv("APP_ADMIN_PIN", "").strip()) >= 4
    )


def get_execution_status(*, ledger_path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Return full live-execution readiness & safety status for UI banners."""
    cfg = RiskGuardConfig.from_environment()
    ledger = load_broker_ledger(ledger_path)
    today_key = datetime.now(KST).strftime("%Y%m%d")
    now_epoch = time.time()
    upbit = UpbitBrokerAdapter(guard=OrderGuard(cfg))
    kiwoom = KiwoomBrokerAdapter(guard=OrderGuard(cfg))
    kis = KISBrokerAdapter(guard=OrderGuard(cfg))
    stock_broker = resolve_stock_broker()
    kill_active = bool(cfg.kill_switch or ledger.get("kill_switch", False))
    daily_used = int((ledger.get("daily_counts") or {}).get(today_key, 0))
    scalp_used = int((ledger.get("scalp_daily_counts") or {}).get(today_key, 0))
    daily_notional_krw_used = float((ledger.get("daily_notional_krw") or {}).get(today_key, 0.0))
    daily_notional_usd_used = float((ledger.get("daily_notional_usd") or {}).get(today_key, 0.0))
    recent_10m = [float(t) for t in (ledger.get("recent_accepted_ts") or []) if now_epoch - float(t) <= 600.0]
    return {
        "live_trading": bool(cfg.live_trading),
        "kill_switch": kill_active,
        "ui_kill_switch": bool(ledger.get("kill_switch", False)),
        "env_kill_switch": bool(cfg.kill_switch),
        "stock_broker": stock_broker,
        "upbit_configured": upbit.is_configured,
        "kiwoom_configured": kiwoom.is_configured,
        "kiwoom_is_paper": kiwoom.is_paper,
        "kis_configured": kis.is_configured,
        "kis_is_paper": kis.is_paper,
        "stock_broker_configured": kiwoom.is_configured if stock_broker == "KIWOOM" else kis.is_configured,
        "stock_broker_is_paper": kiwoom.is_paper if stock_broker == "KIWOOM" else kis.is_paper,
        "max_order_krw": cfg.max_order_krw,
        "max_order_usd": cfg.max_order_usd,
        "daily_max_orders": cfg.daily_max_orders,
        "daily_orders_used": daily_used,
        "daily_max_notional_krw": cfg.daily_max_notional_krw,
        "daily_notional_krw_used": daily_notional_krw_used,
        "daily_max_notional_usd": cfg.daily_max_notional_usd,
        "daily_notional_usd_used": daily_notional_usd_used,
        "max_orders_per_10min": cfg.max_orders_per_10min,
        "orders_last_10min": len(recent_10m),
        "consecutive_errors": int(ledger.get("consecutive_errors", 0)),
        "max_consecutive_order_errors": cfg.max_consecutive_order_errors,
        "require_dashboard_lock_for_live": bool(cfg.require_dashboard_lock_for_live),
        "dashboard_lock_ready": _is_dashboard_lock_ready(),
        "scalp_unlimited_daily": bool(cfg.scalp_unlimited_daily),
        "scalp_orders_used": scalp_used,
        "recent_orders": list(reversed((ledger.get("orders") or [])[-50:])),
    }


def evaluate_chart_sell_signal(frame: pd.DataFrame) -> tuple[bool, str]:
    """Check if the latest bar fires a verified RSI·MACD·SuperTrend SELL exit signal."""
    if frame is None or len(frame) < 40:
        return False, ""
    try:
        from tv_strategies import analyze_tv_strategies, extract_numbered_trade_points

        tv_res = analyze_tv_strategies(frame)
        pts, assess = extract_numbered_trade_points(tv_res.enriched)
        last_ts = tv_res.enriched.index[-1]
        sell_score = int(assess.get("sell_score", 0))
        rsi14 = float(assess.get("rsi14", 50.0))
        macd_state = str(assess.get("macd_state", ""))

        # 1. Explicit numbered SELL point on the latest bar
        for p in pts:
            if p.side == "SELL" and p.timestamp == last_ts:
                return True, f"차트 {p.label} 시그널 매도 ({p.grade} · RSI {rsi14:.0f} · MACD {macd_state})"

        # 2. Strong bearish regime flip (SuperTrend bearish + MACD negative/dead-cross + high sell score)
        if tv_res.supertrend_direction == -1 and sell_score >= 68 and macd_state in {"데드크로스", "하락 가속", "둔화"}:
            return True, f"추세 이탈 시그널 매도 (SuperTrend 하락 · RSI {rsi14:.0f} · MACD {macd_state})"
    except Exception as exc:
        LOGGER.warning("차트 매도 시그널 판정 생략: %s", exc)
    return False, ""


def execute_signal_order(
    *,
    market: str,
    symbol: str,
    name: str,
    side: str,
    price: float,
    quantity: float = 0.0,
    krw_amount: float | None = None,
    source: str = "BOT",
    signal_reason: str = "",
    idempotency_key: str | None = None,
    auto_scale_to_cap: bool = True,
    bypass_daily_limit: bool = False,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    upbit_adapter: UpbitBrokerAdapter | None = None,
    kiwoom_adapter: KiwoomBrokerAdapter | None = None,
    kis_adapter: KISBrokerAdapter | None = None,
) -> dict[str, Any]:
    """Execute (or safely DRY-RUN verify) a BUY/SELL order through Upbit/Kiwoom/KIS with persistent guards."""
    mkt = market.strip().upper()
    if mkt == "KR":
        mkt = "KRX"
    side_up = side.strip().upper()
    sym = str(symbol).strip()
    if mkt == "KRX":
        sym = sym.zfill(6)
    elif mkt in {"US", "UPBIT"}:
        sym = sym.upper()

    cfg = RiskGuardConfig.from_environment()
    today_key = datetime.now(KST).strftime("%Y%m%d")
    now_iso = datetime.now(KST).isoformat(timespec="seconds")
    currency = "USD" if mkt == "US" else "KRW"
    path = Path(ledger_path)

    is_scalp_exempt = bool(
        bypass_daily_limit
        or (cfg.scalp_unlimited_daily and source.strip().upper() == "UPBIT_SCALP_BOT")
    )

    with _ledger_lock(path):
        ledger = load_broker_ledger(path)
        daily_counts = ledger.setdefault("daily_counts", {})
        scalp_daily_counts = ledger.setdefault("scalp_daily_counts", {})
        daily_notional_krw = ledger.setdefault("daily_notional_krw", {})
        daily_notional_usd = ledger.setdefault("daily_notional_usd", {})
        now_epoch = time.time()
        recent_accepted_ts = [
            float(t) for t in ledger.setdefault("recent_accepted_ts", []) if now_epoch - float(t) <= 600.0
        ]
        ledger["recent_accepted_ts"] = recent_accepted_ts
        used_today = int(daily_counts.get(today_key, 0))
        scalp_used_today = int(scalp_daily_counts.get(today_key, 0))
        used_notional_krw = float(daily_notional_krw.get(today_key, 0.0))
        used_notional_usd = float(daily_notional_usd.get(today_key, 0.0))
        idem_keys: list[str] = ledger.setdefault("idempotency_keys", [])

        def _record_and_return(
            resp: BrokerOrderResponse,
            eff_qty: float,
            eff_notional: float,
            *,
            is_live_api_error: bool = False,
        ) -> dict[str, Any]:
            rec = {
                "timestamp": now_iso,
                "source": source,
                "broker": resp.broker,
                "market": mkt,
                "symbol": sym,
                "name": name,
                "side": side_up,
                "price": round(float(price), 4),
                "quantity": round(float(eff_qty), 8),
                "notional": round(float(eff_notional), 2),
                "currency": currency,
                "accepted": bool(resp.accepted),
                "dry_run": bool(resp.dry_run),
                "paper_account": bool(resp.paper_account),
                "order_id": resp.order_id,
                "message": resp.message,
                "signal_reason": signal_reason,
                "idempotency_key": idempotency_key,
            }
            if resp.accepted:
                ledger["consecutive_errors"] = 0
                recent_accepted_ts.append(now_epoch)
                ledger["recent_accepted_ts"] = recent_accepted_ts[-100:]
                if currency == "USD":
                    daily_notional_usd[today_key] = round(used_notional_usd + float(eff_notional), 2)
                    for old_k in sorted(daily_notional_usd.keys())[:-14]:
                        daily_notional_usd.pop(old_k, None)
                else:
                    daily_notional_krw[today_key] = round(used_notional_krw + float(eff_notional), 2)
                    for old_k in sorted(daily_notional_krw.keys())[:-14]:
                        daily_notional_krw.pop(old_k, None)
                if is_scalp_exempt:
                    scalp_daily_counts[today_key] = scalp_used_today + 1
                    for old_k in sorted(scalp_daily_counts.keys())[:-14]:
                        scalp_daily_counts.pop(old_k, None)
                else:
                    daily_counts[today_key] = used_today + 1
                    # Keep only last 14 days of daily counters
                    for old_k in sorted(daily_counts.keys())[:-14]:
                        daily_counts.pop(old_k, None)
                if idempotency_key and idempotency_key not in idem_keys:
                    idem_keys.append(idempotency_key)
                    ledger["idempotency_keys"] = idem_keys[-500:]
            elif is_live_api_error and cfg.live_trading:
                err_cnt = int(ledger.get("consecutive_errors", 0)) + 1
                ledger["consecutive_errors"] = err_cnt
                if cfg.max_consecutive_order_errors > 0 and err_cnt >= cfg.max_consecutive_order_errors:
                    ledger["kill_switch"] = True
                    rec["auto_kill_triggered"] = True
                    rec["message"] = (
                        f"{rec['message']} [자동 안전장치: 연속 브로커 오류 {err_cnt}회로 킬스위치가 자동 활성화되었습니다]"
                    )
                    LOGGER.critical("연속 브로커 주문 오류 %d회 발생 — 킬스위치 자동 활성화", err_cnt)
                    try:
                        append_security_event(
                            "AUTO_KILL_CONSECUTIVE_ERRORS",
                            f"{resp.broker} 실주문 연속 오류 {err_cnt}회({sym})로 킬스위치 자동 ON",
                            severity="CRITICAL",
                            audit_path=_audit_path_for_ledger(path),
                        )
                    except Exception:
                        pass
            ledger.setdefault("orders", []).append(rec)
            ledger["orders"] = ledger["orders"][-200:]
            _save_broker_ledger(ledger, path)
            return rec

        active_stock_broker = (
            "KIS"
            if (kis_adapter is not None and kiwoom_adapter is None)
            else ("KIWOOM" if kiwoom_adapter is not None else resolve_stock_broker())
        )
        effective_broker = "UPBIT" if mkt == "UPBIT" else active_stock_broker

        # 1. Persistent Kill Switch check
        if cfg.kill_switch or bool(ledger.get("kill_switch", False)):
            resp = BrokerOrderResponse(
                broker=effective_broker,
                market=mkt,
                symbol=sym,
                side=side_up,
                accepted=False,
                dry_run=not cfg.live_trading,
                paper_account=False,
                order_id=None,
                message="킬스위치가 활성화되어 브로커 주문이 차단되었습니다.",
            )
            return _record_and_return(resp, quantity, 0.0)

        # 1b. Fail-Safe Dashboard Lock Guard for Live Manual UI Orders
        if (
            cfg.live_trading
            and cfg.require_dashboard_lock_for_live
            and source.strip().upper() == "CHART_SIGNAL"
            and not _is_dashboard_lock_ready()
        ):
            try:
                append_security_event(
                    "LIVE_ORDER_BLOCKED_NO_LOCK",
                    f"대시보드 비밀번호/PIN 미설정 상태에서 {sym} {side_up} 수동 실주문 차단",
                    severity="WARNING",
                    audit_path=_audit_path_for_ledger(path),
                )
            except Exception:
                pass
            resp = BrokerOrderResponse(
                broker=effective_broker,
                market=mkt,
                symbol=sym,
                side=side_up,
                accepted=False,
                dry_run=False,
                paper_account=False,
                order_id=None,
                message="보안 잠금 미설정: 실주문 모드에서 수동 주문을 실행하려면 .env에 APP_ACCESS_PASSWORD(8자+)와 APP_ADMIN_PIN(4자+)을 먼저 설정하세요.",
            )
            return _record_and_return(resp, quantity, 0.0)

        # 2. Idempotency check (no duplicate orders on reruns)
        if idempotency_key and idempotency_key in idem_keys:
            return {
                "timestamp": now_iso,
                "source": source,
                "broker": effective_broker,
                "market": mkt,
                "symbol": sym,
                "name": name,
                "side": side_up,
                "price": round(float(price), 4),
                "quantity": round(float(quantity), 8),
                "notional": 0.0,
                "currency": currency,
                "accepted": False,
                "dry_run": not cfg.live_trading,
                "paper_account": False,
                "order_id": None,
                "message": f"중복 주문 방지({idempotency_key}) — 이미 처리된 시그널입니다.",
                "signal_reason": signal_reason,
                "duplicate": True,
            }

        # 2b. Rolling 10-Minute Burst Circuit Breaker (stops infinite order loops)
        if cfg.max_orders_per_10min > 0 and len(recent_accepted_ts) >= cfg.max_orders_per_10min:
            resp = BrokerOrderResponse(
                broker=effective_broker,
                market=mkt,
                symbol=sym,
                side=side_up,
                accepted=False,
                dry_run=not cfg.live_trading,
                paper_account=False,
                order_id=None,
                message=(
                    f"10분 폭주 방지 서킷브레이커 발동: 최근 10분 내 주문 {len(recent_accepted_ts)}/{cfg.max_orders_per_10min}회에 도달해 차단했습니다."
                ),
            )
            return _record_and_return(resp, quantity, 0.0)

        def _check_daily_notional(eff_notional: float, broker_name: str, paper_flag: bool) -> dict[str, Any] | None:
            if currency == "USD" and cfg.daily_max_notional_usd > 0:
                if used_notional_usd + eff_notional > cfg.daily_max_notional_usd:
                    blocked = BrokerOrderResponse(
                        broker=broker_name,
                        market=mkt,
                        symbol=sym,
                        side=side_up,
                        accepted=False,
                        dry_run=not cfg.live_trading,
                        paper_account=paper_flag,
                        order_id=None,
                        message=(
                            f"일일 누적 달러 주문 한도 초과: 오늘 ${used_notional_usd:,.2f} + 요청 ${eff_notional:,.2f} > 상한 ${cfg.daily_max_notional_usd:,.2f}"
                        ),
                    )
                    return _record_and_return(blocked, 0.0, 0.0)
            elif currency == "KRW" and cfg.daily_max_notional_krw > 0:
                if used_notional_krw + eff_notional > cfg.daily_max_notional_krw:
                    blocked = BrokerOrderResponse(
                        broker=broker_name,
                        market=mkt,
                        symbol=sym,
                        side=side_up,
                        accepted=False,
                        dry_run=not cfg.live_trading,
                        paper_account=paper_flag,
                        order_id=None,
                        message=(
                            f"일일 누적 원화 주문 한도 초과: 오늘 ₩{used_notional_krw:,.0f} + 요청 ₩{eff_notional:,.0f} > 상한 ₩{cfg.daily_max_notional_krw:,.0f}"
                        ),
                    )
                    return _record_and_return(blocked, 0.0, 0.0)
            return None

        # 3. Persistent Daily Order Cap check (exempt for scalping mode when configured)
        eff_cfg = replace(cfg, daily_max_orders=0) if is_scalp_exempt else cfg
        guard = OrderGuard(eff_cfg)
        guard.daily_count = 0 if is_scalp_exempt else used_today

        # 4. Dispatch & auto-scale notional cleanly within MAX_ORDER_KRW / MAX_ORDER_USD
        if mkt == "UPBIT":
            adapter = upbit_adapter or UpbitBrokerAdapter(guard=guard)
            if upbit_adapter is not None:
                adapter.guard = guard
            if side_up == "BUY":
                raw_amt = float(krw_amount) if krw_amount is not None else float(quantity) * float(price)
                eff_amt = min(raw_amt, cfg.max_order_krw) if auto_scale_to_cap else raw_amt
                eff_amt = max(0.0, math.floor(eff_amt))
                eff_qty = (eff_amt / price) if price > 0 else 0.0
                notional_block = _check_daily_notional(eff_amt, "UPBIT", False)
                if notional_block is not None:
                    return notional_block
                api_err = False
                try:
                    resp = adapter.submit_market_order(
                        market=sym,
                        side="BUY",
                        krw_amount=eff_amt,
                        estimated_price=price,
                    )
                    api_err = (not resp.dry_run) and (not resp.accepted)
                except Exception as exc:
                    api_err = True
                    resp = BrokerOrderResponse("UPBIT", "CRYPTO", sym, "BUY", False, not cfg.live_trading, False, None, f"업비트 주문 API 오류: {exc}")
                return _record_and_return(resp, eff_qty, eff_amt, is_live_api_error=api_err)
            else:
                eff_qty = float(quantity)
                est_notional = eff_qty * float(price)
                if auto_scale_to_cap and est_notional > cfg.max_order_krw and price > 0:
                    eff_qty = math.floor((cfg.max_order_krw / price) * 1e8) / 1e8
                    est_notional = eff_qty * float(price)
                notional_block = _check_daily_notional(est_notional, "UPBIT", False)
                if notional_block is not None:
                    return notional_block
                api_err = False
                try:
                    resp = adapter.submit_market_order(
                        market=sym,
                        side="SELL",
                        volume=eff_qty,
                        estimated_price=price,
                    )
                    api_err = (not resp.dry_run) and (not resp.accepted)
                except Exception as exc:
                    api_err = True
                    resp = BrokerOrderResponse("UPBIT", "CRYPTO", sym, "SELL", False, not cfg.live_trading, False, None, f"업비트 매도 API 오류: {exc}")
                return _record_and_return(resp, eff_qty, est_notional, is_live_api_error=api_err)

        # Equity broker dispatch: Kiwoom REST API (default) or KIS fallback
        if active_stock_broker == "KIS":
            stock_adapter: Any = kis_adapter or KISBrokerAdapter(guard=guard)
            broker_label = "KIS"
        else:
            stock_adapter = kiwoom_adapter or KiwoomBrokerAdapter(guard=guard)
            broker_label = "KIWOOM"
        stock_adapter.guard = guard

        if mkt == "KRX":
            eff_shares = int(max(0, math.floor(float(quantity))))
            if auto_scale_to_cap and price > 0 and eff_shares * price > cfg.max_order_krw:
                eff_shares = int(math.floor(cfg.max_order_krw / price))
            if eff_shares < 1:
                if price > cfg.max_order_krw:
                    msg = f"1주 가격(₩{price:,.0f})이 1회 최대 주문한도(₩{cfg.max_order_krw:,.0f})를 초과합니다."
                else:
                    msg = "주문 가능 수량이 1주 미만입니다."
                resp = BrokerOrderResponse(broker_label, "KRX", sym, side_up, False, not cfg.live_trading, stock_adapter.is_paper, None, msg)
                return _record_and_return(resp, 0, 0.0)
            notional_block = _check_daily_notional(eff_shares * price, broker_label, stock_adapter.is_paper)
            if notional_block is not None:
                return notional_block
            api_err = False
            try:
                resp = stock_adapter.submit_kr_order(
                    ticker=sym,
                    side=side_up,
                    quantity=eff_shares,
                    price=float(round(price)),
                    reference_price=price,
                )
                api_err = (not resp.dry_run) and (not resp.accepted)
            except Exception as exc:
                api_err = True
                resp = BrokerOrderResponse(broker_label, "KRX", sym, side_up, False, not cfg.live_trading, stock_adapter.is_paper, None, f"{broker_label} 국내주문 API 오류: {exc}")
            return _record_and_return(resp, eff_shares, eff_shares * price, is_live_api_error=api_err)

        # US market via Kiwoom REST (default) or KIS Overseas
        eff_shares = int(max(0, math.floor(float(quantity))))
        if eff_shares < 1 and float(quantity) > 0 and price > 0 and price <= cfg.max_order_usd:
            eff_shares = 1
        if auto_scale_to_cap and price > 0 and eff_shares * price > cfg.max_order_usd:
            eff_shares = int(math.floor(cfg.max_order_usd / price))
        if eff_shares < 1:
            if price > cfg.max_order_usd:
                msg = f"1주 가격(${price:,.2f})이 1회 최대 주문한도(${cfg.max_order_usd:,.0f})를 초과합니다."
            else:
                msg = f"{broker_label} 미국주식은 정수 1주 이상만 주문 가능합니다."
            resp = BrokerOrderResponse(broker_label, "US", sym, side_up, False, not cfg.live_trading, stock_adapter.is_paper, None, msg)
            return _record_and_return(resp, 0, 0.0)
        notional_block = _check_daily_notional(eff_shares * price, broker_label, stock_adapter.is_paper)
        if notional_block is not None:
            return notional_block
        api_err = False
        try:
            resp = stock_adapter.submit_us_order(
                ticker=sym,
                side=side_up,
                quantity=eff_shares,
                price=round(float(price), 2),
            )
            api_err = (not resp.dry_run) and (not resp.accepted)
        except Exception as exc:
            api_err = True
            resp = BrokerOrderResponse(broker_label, "US", sym, side_up, False, not cfg.live_trading, stock_adapter.is_paper, None, f"{broker_label} 미국주문 API 오류: {exc}")
        return _record_and_return(resp, eff_shares, eff_shares * price, is_live_api_error=api_err)
