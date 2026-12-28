"""GPT Astra primary trade authority with Gemini and local-quant advisory analysis."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Generator
from zoneinfo import ZoneInfo

import httpx

LOGGER = logging.getLogger(__name__)

PT_TZ = ZoneInfo("America/Los_Angeles")
KST_TZ = ZoneInfo("Asia/Seoul")
DEFAULT_QUOTA_LEDGER_PATH = Path(__file__).resolve().parent / "data" / "gemini_quota_ledger.json"

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEEP_GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
)
FREE_TIER_SAFE_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
)
PAID_ONLY_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.1-pro-preview",
        "gemini-3.1-pro-preview-customtools",
        "gemini-2.5-pro",
        "gemini-pro-latest",
    }
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(float(raw.strip())))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@dataclass(frozen=True)
class GeminiQuotaConfig:
    free_tier_mode: bool = True
    daily_limit: int = 80
    bot_reserve: int = 20
    rpm_limit: int = 6
    min_interval_sec: float = 4.5
    cache_ttl_seconds: int = 1800

    @classmethod
    def from_environment(cls) -> "GeminiQuotaConfig":
        daily = _env_int("GEMINI_DAILY_LIMIT", 80, minimum=1)
        reserve = min(daily, _env_int("GEMINI_BOT_RESERVE", 20, minimum=0))
        return cls(
            free_tier_mode=_env_bool("GEMINI_FREE_TIER_MODE", True),
            daily_limit=daily,
            bot_reserve=reserve,
            rpm_limit=_env_int("GEMINI_RPM_LIMIT", 6, minimum=1),
            min_interval_sec=_env_float("GEMINI_MIN_INTERVAL_SEC", 4.5, minimum=0.0),
            cache_ttl_seconds=_env_int("GEMINI_CACHE_TTL_SECONDS", 1800, minimum=0),
        )


def _resolve_quota_ledger_path(ledger_path: str | Path | None = None) -> Path | None:
    if ledger_path is not None:
        return Path(ledger_path)
    env_path = os.getenv("GEMINI_QUOTA_LEDGER_PATH", "").strip()
    if env_path:
        return Path(env_path)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    return DEFAULT_QUOTA_LEDGER_PATH


def _pt_today_and_next_reset() -> tuple[str, str, float]:
    now_pt = datetime.now(PT_TZ)
    pt_date = now_pt.strftime("%Y-%m-%d")
    next_midnight_pt = (now_pt + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    next_reset_kst = next_midnight_pt.astimezone(KST_TZ).strftime("%m/%d %H:%M KST")
    return pt_date, next_reset_kst, next_midnight_pt.timestamp()


@contextmanager
def _quota_lock(path: Path) -> Generator[None, None, None]:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            if lock_file.read(1) == b"":
                lock_file.write(b"\0")
                lock_file.flush()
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


def _new_quota_ledger(pt_date: str) -> dict[str, Any]:
    return {
        "pt_date": pt_date,
        "daily_calls": 0,
        "daily_by_source": {},
        "daily_by_model": {},
        "recent_timestamps": [],
        "cache_hits_today": 0,
        "rate_limited_until": 0.0,
        "rate_limit_reason": "",
        "response_cache": {},
    }


def _load_quota_ledger_unlocked(path: Path, pt_date: str) -> dict[str, Any]:
    if not path.exists():
        return _new_quota_ledger(pt_date)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _new_quota_ledger(pt_date)
    except (OSError, json.JSONDecodeError):
        return _new_quota_ledger(pt_date)
    if data.get("pt_date") != pt_date:
        # Roll over cleanly at midnight PT while preserving only unexpired short-term cache entries
        fresh = _new_quota_ledger(pt_date)
        fresh["response_cache"] = data.get("response_cache") if isinstance(data.get("response_cache"), dict) else {}
        return fresh
    data.setdefault("daily_calls", 0)
    data.setdefault("daily_by_source", {})
    data.setdefault("daily_by_model", {})
    data.setdefault("recent_timestamps", [])
    data.setdefault("cache_hits_today", 0)
    data.setdefault("rate_limited_until", 0.0)
    data.setdefault("rate_limit_reason", "")
    data.setdefault("response_cache", {})
    return data


def _save_quota_ledger_unlocked(data: dict[str, Any], path: Path) -> None:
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
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def _make_cache_key(
    *,
    api_key: str,
    model: str,
    market: str,
    action: str,
    symbol: str,
    price: float,
    stop_price: float | None,
    target_price: float | None,
    min_score: int,
    deep_analysis: bool,
) -> str:
    key_fp = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:8]
    raw = (
        f"{key_fp}|{model}|{market.upper()}|{action.upper()}|{symbol.upper()}|"
        f"{round(float(price), 2)}|{round(float(stop_price), 2) if stop_price else 0}|"
        f"{round(float(target_price), 2) if target_price else 0}|{min_score}|{int(deep_analysis)}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _quota_lookup_cache(
    ledger_path: Path | None,
    cache_key: str,
    ttl_seconds: int,
) -> dict[str, Any] | None:
    if ledger_path is None or ttl_seconds <= 0:
        return None
    pt_date, _, _ = _pt_today_and_next_reset()
    now = time.time()
    with _quota_lock(ledger_path):
        data = _load_quota_ledger_unlocked(ledger_path, pt_date)
        cache = data.get("response_cache") or {}
        entry = cache.get(cache_key)
        if not isinstance(entry, dict):
            return None
        ts = float(entry.get("ts", 0.0))
        if (now - ts) > ttl_seconds:
            cache.pop(cache_key, None)
            _save_quota_ledger_unlocked(data, ledger_path)
            return None
        data["cache_hits_today"] = int(data.get("cache_hits_today", 0)) + 1
        _save_quota_ledger_unlocked(data, ledger_path)
        return dict(entry)


def _quota_store_cache(
    ledger_path: Path | None,
    cache_key: str,
    payload: dict[str, Any],
    ttl_seconds: int,
) -> None:
    if ledger_path is None or ttl_seconds <= 0:
        return
    pt_date, _, _ = _pt_today_and_next_reset()
    now = time.time()
    with _quota_lock(ledger_path):
        data = _load_quota_ledger_unlocked(ledger_path, pt_date)
        cache = data.get("response_cache")
        if not isinstance(cache, dict):
            cache = {}
        # Prune expired entries and cap at 40 entries
        fresh_cache = {
            k: v
            for k, v in cache.items()
            if isinstance(v, dict) and (now - float(v.get("ts", 0.0))) <= ttl_seconds
        }
        fresh_cache[cache_key] = {**payload, "ts": now}
        if len(fresh_cache) > 40:
            ordered = sorted(fresh_cache.items(), key=lambda kv: float(kv[1].get("ts", 0.0)), reverse=True)
            fresh_cache = dict(ordered[:40])
        data["response_cache"] = fresh_cache
        _save_quota_ledger_unlocked(data, ledger_path)


def _quota_try_acquire(
    ledger_path: Path | None,
    cfg: GeminiQuotaConfig,
    *,
    caller_source: str,
    model: str,
) -> tuple[bool, float, str]:
    """Check free-tier daily/bot-reserve/RPM limits and atomically reserve one call slot."""
    if ledger_path is None:
        return True, 0.0, ""
    pt_date, next_reset_kst, _ = _pt_today_and_next_reset()
    now = time.time()
    src = caller_source.strip().upper() or "BOT"
    with _quota_lock(ledger_path):
        data = _load_quota_ledger_unlocked(ledger_path, pt_date)
        cooldown_until = float(data.get("rate_limited_until", 0.0))
        if cooldown_until > now:
            rem_sec = int(max(1, cooldown_until - now))
            reason = data.get("rate_limit_reason") or f"API 429 쿨다운({rem_sec}초 남음)"
            return False, 0.0, reason

        daily_calls = int(data.get("daily_calls", 0))
        if daily_calls >= cfg.daily_limit:
            return (
                False,
                0.0,
                f"무료 API 일일 한도 도달({daily_calls}/{cfg.daily_limit}회 · 초기화 {next_reset_kst})",
            )

        remaining = cfg.daily_limit - daily_calls
        if src == "UI" and cfg.bot_reserve > 0 and remaining <= cfg.bot_reserve:
            return (
                False,
                0.0,
                f"자동매매 봇 전용 예약 한도({cfg.bot_reserve}회) 보호 중 — 자체 퀀트 ML 심사",
            )

        recent = [float(t) for t in (data.get("recent_timestamps") or []) if (now - float(t)) < 60.0]
        if len(recent) >= cfg.rpm_limit:
            return (
                False,
                0.0,
                f"분당 무료 한도({cfg.rpm_limit} RPM) 보호 — 자체 퀀트 ML 대체",
            )

        wait_sec = 0.0
        if recent and cfg.min_interval_sec > 0:
            elapsed = now - max(recent)
            if elapsed < cfg.min_interval_sec:
                wait_sec = round(cfg.min_interval_sec - elapsed, 2)

        slot_ts = now + wait_sec
        recent.append(slot_ts)
        data["recent_timestamps"] = recent[-30:]
        data["daily_calls"] = daily_calls + 1
        by_src = data.get("daily_by_source") or {}
        by_src[src] = int(by_src.get(src, 0)) + 1
        data["daily_by_source"] = by_src
        by_mod = data.get("daily_by_model") or {}
        by_mod[model] = int(by_mod.get(model, 0)) + 1
        data["daily_by_model"] = by_mod
        _save_quota_ledger_unlocked(data, ledger_path)
        return True, wait_sec, ""


def _quota_record_rate_limit(
    ledger_path: Path | None,
    *,
    is_daily_exhausted: bool = False,
) -> None:
    if ledger_path is None:
        return
    pt_date, next_reset_kst, next_midnight_ts = _pt_today_and_next_reset()
    now = time.time()
    with _quota_lock(ledger_path):
        data = _load_quota_ledger_unlocked(ledger_path, pt_date)
        if is_daily_exhausted:
            data["rate_limited_until"] = next_midnight_ts
            data["rate_limit_reason"] = f"Google 무료 일일 쿼터 소진(초기화 {next_reset_kst})"
        else:
            data["rate_limited_until"] = now + 65.0
            data["rate_limit_reason"] = "Google 무료 분당 한도(429) 감지 — 65초 보호 쿨다운"
        _save_quota_ledger_unlocked(data, ledger_path)


async def _evaluate_openai_shadow(
    prompt: str,
    *,
    caller_source: str,
    enabled_override: bool = False,
    instructions_override: str | None = None,
) -> dict[str, Any] | None:
    """Get a GPT Astra verdict; deep-consensus callers may make it authoritative."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or (not enabled_override and not _env_bool("GPT_SHADOW_COMPARE", False)):
        return None

    model = os.getenv("GPT_SHADOW_MODEL", "gpt-6.3-astra").strip() or "gpt-6.3-astra"
    daily_limit = _env_int("GPT_SHADOW_DAILY_LIMIT", 15, minimum=1)
    rpm_limit = _env_int("GPT_SHADOW_RPM_LIMIT", 6, minimum=1)
    cache_ttl = _env_int("GPT_SHADOW_CACHE_TTL_SECONDS", 86400, minimum=0)
    ledger_path = Path(
        os.getenv(
            "GPT_SHADOW_LEDGER_PATH",
            str(Path(__file__).resolve().parent / "data" / "gpt_shadow_quota_ledger.json"),
        )
    )
    instruction_text = instructions_override or (
        "Review this exact trade candidate independently. Do not copy another model's decision. "
        "Use conservative risk criteria. Return only the requested JSON."
    )
    fingerprint = hashlib.sha256(f"{model}|{instruction_text}|{prompt}".encode("utf-8")).hexdigest()[:24]
    cached = _quota_lookup_cache(ledger_path, fingerprint, cache_ttl)
    if cached is not None and not deep_analysis:
        return {**cached, "cached": True}

    quota = GeminiQuotaConfig(
        free_tier_mode=False,
        daily_limit=daily_limit,
        bot_reserve=0,
        rpm_limit=rpm_limit,
        min_interval_sec=0.0,
        cache_ttl_seconds=cache_ttl,
    )
    allowed, _, block_reason = _quota_try_acquire(
        ledger_path, quota, caller_source=caller_source, model=model
    )
    if not allowed:
        return {"status": "limit", "model": model, "reason": block_reason}

    schema = {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["APPROVE", "REJECT"]},
            "score": {"type": "integer", "minimum": 0, "maximum": 100},
            "reason": {"type": "string"},
        },
        "required": ["decision", "score", "reason"],
        "additionalProperties": False,
    }
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/responses",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "instructions": instruction_text,
                    "input": prompt,
                    "reasoning": {"effort": "low"},
                    "max_output_tokens": 180,
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "swing_trade_review",
                            "strict": True,
                            "schema": schema,
                        }
                    },
                },
            )
        if response.status_code >= 400:
            LOGGER.warning("GPT shadow call failed: HTTP %s", response.status_code)
            return {"status": "error", "model": model, "reason": f"OpenAI HTTP {response.status_code}"}
        try:
            payload = response.json()
        except ValueError:
            LOGGER.warning("GPT response body was not valid JSON (HTTP %s)", response.status_code)
            return {
                "status": "error",
                "model": model,
                "reason": f"OpenAI 응답 형식 오류(HTTP {response.status_code})",
            }
        raw_text = str(payload.get("output_text", "") or "").strip()
        if not raw_text:
            chunks: list[str] = []
            for item in payload.get("output", []):
                if not isinstance(item, dict):
                    continue
                for part in item.get("content", []):
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        chunks.append(str(part.get("text", "")))
            raw_text = "".join(chunks).strip()
        parsed = _extract_json_object(raw_text)
        decision = str(parsed.get("decision", "")).strip().upper()
        if decision not in {"APPROVE", "REJECT"}:
            raise ValueError("invalid decision")
        score = max(0, min(100, int(round(float(parsed.get("score", 0))))))
        usage = payload.get("usage") or {}
        result = {
            "status": "ok",
            "model": model,
            "approved": decision == "APPROVE",
            "score": score,
            "reason": str(parsed.get("reason", ""))[:160],
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "input_tokens": int(usage.get("input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0),
            "cached": False,
        }
        _quota_store_cache(ledger_path, fingerprint, result, cache_ttl)
        return result
    except Exception as exc:
        LOGGER.warning("GPT shadow comparison failed (%s)", type(exc).__name__)
        return {"status": "error", "model": model, "reason": f"GPT 호출 실패({type(exc).__name__})"}


async def _evaluate_gpt_primary_trade(
    *,
    market: str,
    action: str,
    symbol: str,
    name: str,
    price: float,
    stop_price: float | None,
    target_price: float | None,
    tv_score: int | None,
    min_score: int,
    caller_source: str,
    quant_decision: AIDecision | None,
    extra_context: str,
    gemini_advisory: dict[str, Any] | None = None,
) -> AIDecision:
    """Astra owns the final order decision; Gemini and local quant only contribute evidence."""
    quant_details = dict((quant_decision.details or {}) if quant_decision else {})
    advisory = {
        "gemini": gemini_advisory or {"status": "unavailable", "note": "Gemini 의견 없음"},
        "local_quant": {
            "score": quant_decision.score if quant_decision else None,
            "reason": quant_decision.reason if quant_decision else "퀀트 의견 없음",
            "details": quant_details,
        },
    }
    prompt = (
        "Audit the analysis structure and make the final decision for this bot order. "
        "Local quant owns numerical indicator, volatility, risk/reward, and trained-model calculations; "
        "Gemini provides a separate advisory interpretation. Neither has order authority. "
        "First check whether the supplied evidence is complete enough, directionally consistent, and internally coherent. "
        "Flag missing or contradictory data and do not invent values or claim a probability from a setup score. "
        "Then make the final ruling: for BUY, APPROVE authorizes entry; for SELL, APPROVE authorizes discretionary exit; "
        "REJECT means do not place that order. You have final authority. "
        "Use supplied evidence only and state the key audit finding and concrete risks in concise Korean. "
        f"Market={market}; action={action.upper()}; symbol={symbol}; name={name}; price={price}; "
        f"stop={stop_price}; target={target_price}; technical_score={tv_score}; "
        f"extra_context={extra_context or 'none'}\nAdvisory evidence: "
        f"{json.dumps(advisory, ensure_ascii=False, default=str)[:14000]}"
    )
    result = await _evaluate_openai_shadow(
        prompt,
        caller_source=f"{caller_source}_ASTRA_PRIMARY",
        enabled_override=True,
        instructions_override=(
            "You are GPT Astra, the analysis-structure auditor and final authority for every bot order. "
            "Local quant calculates indicators, volatility, risk/reward, and historical ML estimates; Gemini advises. "
            "Audit input completeness, data consistency, risk-level direction, and whether adviser conclusions follow from the supplied evidence. "
            "Do not redo numerical indicator work, invent facts, or blindly follow adviser votes. "
            "Approve BUY only when setup quality and risk are acceptable. Approve SELL when the provided exit signal is valid. "
            "The score is setup quality, not win probability. Return a concise Korean audit finding and the required JSON only."
        ),
    )
    if not isinstance(result, dict) or result.get("status") != "ok":
        fail_reason = str((result or {}).get("reason") or "GPT Astra 응답 없음")
        details = quant_details
        details.update({
            "gpt_primary": result or {"status": "unavailable"},
            "final_authority": "GPT Astra · 응답 실패로 주문 보류",
            "decision": "REJECT",
            "score": 0,
            "gemini_advisory": gemini_advisory,
        })
        return AIDecision(False, 0, f"Astra 최종심사 실패 · 주문 보류: {fail_reason}", str((result or {}).get("model") or os.getenv("GPT_SHADOW_MODEL", "gpt-6.3-astra")), False, details)

    score = int(result.get("score", 0))
    approved = bool(result.get("approved")) and score >= min_score
    reason = str(result.get("reason") or "Astra 최종 판단")
    if bool(result.get("approved")) and not approved:
        reason = f"Astra 점수 미달({score}<{min_score}) · {reason}"
    details = quant_details
    details.update({
        "gpt_primary": result,
        "gpt_shadow": result,
        "gemini_advisory": gemini_advisory,
        "final_authority": "GPT Astra · Gemini/로컬 퀀트는 자문",
        "decision": "APPROVE" if approved else "REJECT",
        "score": score,
        "summary": reason,
        "action": action.upper(),
    })
    return AIDecision(
        approved=approved,
        score=score,
        reason=reason,
        model=str(result.get("model") or os.getenv("GPT_SHADOW_MODEL", "gpt-6.3-astra")),
        skipped=False,
        details=details,
    )


async def evaluate_gpt_swing_screener_candidate(
    *, market: str, ticker: str, name: str, metrics: dict[str, Any], holding_days: int = 3,
    primary: bool = False,
) -> dict[str, Any] | None:
    """Score a swing candidate; primary mode makes Astra the screener's final candidate judge."""
    safe_metrics = {str(k): v for k, v in metrics.items() if v is not None}
    prompt = (
        "Evaluate this stock screener candidate for a swing trade lasting 3 to 10 trading days. "
        "Use only the supplied metrics. Treat missing facts as unknown, avoid making up news or fundamentals, "
        "and reject weak or contradictory setups. "
        f"{'You are the final candidate judge: APPROVE means this candidate passes the screener AI decision gate. ' if primary else 'APPROVE means worth further human review, never a buy order. '}"
        f"Requested holding horizon: {max(3, min(10, int(holding_days)))} trading days.\n"
        f"Market: {market}\nTicker: {ticker}\nName: {name}\nMetrics: {json.dumps(safe_metrics, ensure_ascii=False, default=str)}"
    )
    return await _evaluate_openai_shadow(
        prompt,
        caller_source="SCREENER_PRIMARY" if primary else "SCREENER",
        enabled_override=primary,
        instructions_override=(
            "You are GPT Astra, the primary final judge for a stock swing screener. "
            "Independently assess trend quality, liquidity, setup, and risk/reward from supplied data. "
            "Score is setup quality from 0 to 100, not win probability. Use a consistent decision rule: APPROVE when score is 65 or higher and there is no explicit hard blocker (poor risk/reward, severe overextension, illiquidity, or contradictory evidence); otherwise REJECT. "
            "If score is 65 or higher but you reject, name the concrete hard blocker. Do not invent missing data; treat unavailable facts as unknown. "
            "Write the reason in concise Korean. Return only the required JSON."
            if primary else None
        ),
    )


def evaluate_gpt_swing_screener_candidate_sync(**kwargs: Any) -> dict[str, Any] | None:
    """Synchronous wrapper for Streamlit's explicit GPT shortlist review button."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(evaluate_gpt_swing_screener_candidate(**kwargs))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(evaluate_gpt_swing_screener_candidate(**kwargs))).result()


def get_gemini_quota_status(ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Return live free-tier daily/RPM quota status for UI & operational monitoring."""
    cfg = GeminiQuotaConfig.from_environment()
    pt_date, next_reset_kst, _ = _pt_today_and_next_reset()
    path = Path(ledger_path) if ledger_path is not None else (
        Path(os.getenv("GEMINI_QUOTA_LEDGER_PATH", "").strip())
        if os.getenv("GEMINI_QUOTA_LEDGER_PATH", "").strip()
        else DEFAULT_QUOTA_LEDGER_PATH
    )
    now = time.time()
    data = _load_quota_ledger_unlocked(path, pt_date)
    daily_used = int(data.get("daily_calls", 0))
    daily_remaining = max(0, cfg.daily_limit - daily_used)
    ui_remaining = max(0, daily_remaining - cfg.bot_reserve)
    recent = [float(t) for t in (data.get("recent_timestamps") or []) if (now - float(t)) < 60.0]
    cooldown_sec = max(0, int(float(data.get("rate_limited_until", 0.0)) - now))
    return {
        "free_tier_mode": cfg.free_tier_mode,
        "primary_model": resolve_gemini_model(deep_analysis=False),
        "deep_model": resolve_gemini_model(deep_analysis=True),
        "daily_used": daily_used,
        "daily_limit": cfg.daily_limit,
        "daily_remaining": daily_remaining,
        "bot_reserve": cfg.bot_reserve,
        "ui_remaining": ui_remaining,
        "rpm_used": len(recent),
        "rpm_limit": cfg.rpm_limit,
        "min_interval_sec": cfg.min_interval_sec,
        "cache_ttl_minutes": round(cfg.cache_ttl_seconds / 60.0, 1),
        "cache_hits_today": int(data.get("cache_hits_today", 0)),
        "pt_date": pt_date,
        "next_reset_kst": next_reset_kst,
        "cooldown_sec": cooldown_sec,
        "rate_limit_reason": str(data.get("rate_limit_reason") or "") if cooldown_sec > 0 else "",
        "daily_by_source": dict(data.get("daily_by_source") or {}),
        "daily_by_model": dict(data.get("daily_by_model") or {}),
    }


def get_gpt_quota_status(ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Return GPT Astra daily call usage without exposing API credentials."""
    daily_limit = _env_int("GPT_SHADOW_DAILY_LIMIT", 15, minimum=1)
    rpm_limit = _env_int("GPT_SHADOW_RPM_LIMIT", 6, minimum=1)
    path = Path(ledger_path) if ledger_path is not None else Path(
        os.getenv(
            "GPT_SHADOW_LEDGER_PATH",
            str(Path(__file__).resolve().parent / "data" / "gpt_shadow_quota_ledger.json"),
        )
    )
    pt_date, next_reset_kst, _ = _pt_today_and_next_reset()
    now = time.time()
    with _quota_lock(path):
        data = _load_quota_ledger_unlocked(path, pt_date)
    daily_used = int(data.get("daily_calls", 0))
    recent = [float(ts) for ts in (data.get("recent_timestamps") or []) if (now - float(ts)) < 60.0]
    return {
        "daily_used": daily_used,
        "daily_limit": daily_limit,
        "daily_remaining": max(0, daily_limit - daily_used),
        "rpm_used": len(recent),
        "rpm_limit": rpm_limit,
        "cache_hits_today": int(data.get("cache_hits_today", 0)),
        "next_reset_kst": next_reset_kst,
        "daily_by_source": dict(data.get("daily_by_source") or {}),
        "daily_by_model": dict(data.get("daily_by_model") or {}),
    }


def _gemini_generate_url(model: str, api_key: str) -> str:
    """Build Gemini Developer API generateContent URL (supports both AIza* and AQ.* keys)."""
    del api_key
    base = os.getenv(
        "GEMINI_API_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/models",
    ).strip().rstrip("/")
    return f"{base}/{model}:generateContent"


def resolve_gemini_model(*, deep_analysis: bool = False) -> str:
    """Resolve the active Gemini model (enforces free-tier-safe models when GEMINI_FREE_TIER_MODE=true)."""
    free_tier = _env_bool("GEMINI_FREE_TIER_MODE", True)
    if deep_analysis:
        chosen = os.getenv("GEMINI_DEEP_MODEL", DEEP_GEMINI_MODEL).strip() or DEEP_GEMINI_MODEL
        if free_tier and chosen in PAID_ONLY_MODELS:
            return DEEP_GEMINI_MODEL
        return chosen
    chosen = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    if free_tier and chosen in PAID_ONLY_MODELS:
        return DEFAULT_GEMINI_MODEL
    return chosen


def _candidate_gemini_models(primary_model: str, *, free_tier_mode: bool | None = None) -> list[str]:
    is_free = _env_bool("GEMINI_FREE_TIER_MODE", True) if free_tier_mode is None else free_tier_mode
    pool = FREE_TIER_SAFE_MODELS if is_free else GEMINI_FALLBACK_MODELS
    candidates = [primary_model]
    for fallback in pool:
        if fallback not in candidates:
            candidates.append(fallback)
    # In free-tier mode, cap retries to at most 2 models per decision to conserve RPD
    return candidates[:2] if is_free else candidates


def _parse_agent_consensus(raw_agents: Any) -> list[dict[str, str]]:
    """Normalize optional TradingAgents-style 3-role consensus (technical/risk/macro)."""
    role_meta = (
        ("technical", "기술적 분석 에이전트"),
        ("risk", "리스크 관리 에이전트"),
        ("macro", "거시·수급 에이전트"),
    )
    out: list[dict[str, str]] = []
    if isinstance(raw_agents, dict):
        for key, label in role_meta:
            val = raw_agents.get(key)
            if isinstance(val, dict):
                verdict = str(val.get("verdict", "CAUTION")).strip().upper()
                if verdict not in {"APPROVE", "CAUTION", "REJECT"}:
                    verdict = "CAUTION"
                note = str(val.get("note", "")).strip()
                out.append({"role": label, "key": key, "verdict": verdict, "note": note or verdict})
            elif isinstance(val, str) and val.strip():
                out.append({"role": label, "key": key, "verdict": "CAUTION", "note": val.strip()})
    elif isinstance(raw_agents, list):
        for idx, item in enumerate(raw_agents[:3]):
            if isinstance(item, dict):
                verdict = str(item.get("verdict", "CAUTION")).strip().upper()
                if verdict not in {"APPROVE", "CAUTION", "REJECT"}:
                    verdict = "CAUTION"
                role_lbl = str(item.get("role") or role_meta[idx][1])
                note = str(item.get("note", "")).strip()
                out.append({"role": role_lbl, "key": role_meta[idx][0], "verdict": verdict, "note": note or verdict})
    return out


@dataclass(frozen=True)
class AIDecision:
    approved: bool
    score: int | None
    reason: str
    model: str
    skipped: bool = False
    details: dict[str, Any] | None = None


def is_ai_enabled() -> bool:
    return os.getenv("AI_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _join_response_parts(parts: list[dict[str, Any]]) -> str:
    """Join non-thought text parts from a Gemini response, falling back to all text parts."""
    non_thought = [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("text"), str)
        and not part.get("thought")
    ]
    chosen = non_thought or [
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    return " ".join(chosen).strip()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            # Retry from the last balanced top-level JSON object if prefix noise contained braces
            decoder = json.JSONDecoder()
            parsed = None
            for idx in range(len(repaired) - 1, -1, -1):
                if repaired[idx] != "{":
                    continue
                try:
                    obj, _ = decoder.raw_decode(repaired[idx:])
                    if isinstance(obj, dict):
                        parsed = obj
                        break
                except json.JSONDecodeError:
                    continue
            if parsed is None:
                raise
    if not isinstance(parsed, dict):
        raise ValueError("AI 응답이 JSON 객체가 아닙니다.")
    return parsed


async def should_execute(
    action: str,
    symbol: str,
    price: float | None,
    *,
    caller_source: str = "WEBHOOK",
    quota_ledger_path: str | Path | None = None,
) -> tuple[bool, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    primary_model = resolve_gemini_model()

    if not api_key:
        return False, "AI is enabled but GEMINI_API_KEY is not configured"

    q_cfg = GeminiQuotaConfig.from_environment()
    q_path = _resolve_quota_ledger_path(quota_ledger_path)
    allowed, wait_sec, block_reason = _quota_try_acquire(
        q_path, q_cfg, caller_source=caller_source, model=primary_model
    )
    if not allowed:
        return False, f"Gemini quota guard: {block_reason}"
    if wait_sec > 0:
        await asyncio.sleep(min(wait_sec, 6.0))

    prompt = (
        "You are a conservative filter for a US stock trading signal, not a financial adviser. "
        "Reply with exactly one word: APPROVE or REJECT. "
        "Reject if any required information is missing or uncertain. "
        f"Signal action={action}; symbol={symbol}; current price={price or 'unknown'}."
    )

    last_exc: Exception | None = None
    cand_models = _candidate_gemini_models(primary_model, free_tier_mode=q_cfg.free_tier_mode)
    async with httpx.AsyncClient(timeout=15.0) as client:
        for idx, candidate_model in enumerate(cand_models):
            url = _gemini_generate_url(candidate_model, api_key)
            try:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0, "maxOutputTokens": 64},
                    },
                )
                status_code = getattr(response, "status_code", 200)
                if status_code == 429:
                    body_txt = str(getattr(response, "text", "") or "").lower()
                    _quota_record_rate_limit(
                        q_path,
                        is_daily_exhausted=("perday" in body_txt or "daily" in body_txt),
                    )
                if status_code in {400, 404, 429, 503} and idx < len(cand_models) - 1:
                    LOGGER.warning("Gemini 모델 %s 사용 불가(HTTP %s) — 폴백 시도", candidate_model, status_code)
                    continue
                response.raise_for_status()
                candidates = response.json().get("candidates", [])
                if not candidates:
                    return False, "Gemini returned no candidate"
                parts = candidates[0].get("content", {}).get("parts", [])
                content = " ".join(
                    part["text"] for part in parts if isinstance(part.get("text"), str)
                ).strip().upper()
                if content not in {"APPROVE", "REJECT"}:
                    return False, "Gemini returned an invalid decision"
                return content == "APPROVE", f"Gemini returned {content}"
            except httpx.HTTPError as exc:
                last_exc = exc
                if idx == len(cand_models) - 1:
                    raise
    if last_exc is not None:
        raise last_exc
    return False, "Gemini returned no candidate"


def evaluate_quant_ai_structured(
    *,
    market: str,
    action: str,
    symbol: str,
    name: str,
    price: float,
    stop_price: float | None = None,
    target_price: float | None = None,
    tv_score: int | None = None,
    ohlcv: Any | None = None,
    min_score: int = 60,
    budget: float | None = None,
    model_dir: Any | None = None,
) -> AIDecision:
    """Verified Quant + Trained AFML/Qlib ML structured evaluator (works with or without Gemini)."""
    act = action.strip().upper()
    is_buy = act == "BUY"
    checklist: list[dict[str, Any]] = []
    total_score = 0
    invalid_levels = False

    # 1. Price & Risk/Reward Structure Audit (25 pts)
    rr_ratio: float | None = None
    stop_pct: float | None = None
    target_pct: float | None = None
    if price <= 0:
        invalid_levels = True
        checklist.append({"item": "손익비 · 가격 구조", "status": "⛔ 거절", "points": "0/25", "detail": "현재가가 0 이하로 유효하지 않습니다."})
    elif stop_price and target_price and stop_price > 0 and target_price > 0:
        if is_buy:
            risk = price - stop_price
            reward = target_price - price
        else:
            risk = stop_price - price
            reward = price - target_price
        if risk <= 0 or reward <= 0:
            invalid_levels = True
            checklist.append({
                "item": "손익비 · 가격 구조",
                "status": "⛔ 거절",
                "points": "0/25",
                "detail": "매수 기준 손절가 < 현재가 < 목표가(매도는 반대) 구조가 맞지 않습니다.",
            })
        else:
            rr_ratio = round(reward / risk, 2)
            stop_pct = round((stop_price / price - 1.0) * 100.0, 2)
            target_pct = round((target_price / price - 1.0) * 100.0, 2)
            if rr_ratio >= 2.0:
                pts_rr, st_rr = 25, "✅ 통과"
            elif rr_ratio >= 1.5:
                pts_rr, st_rr = 21, "✅ 통과"
            elif rr_ratio >= 1.2:
                pts_rr, st_rr = 14, "⚠️ 주의"
            else:
                pts_rr, st_rr = 5, "⛔ 거절"
            total_score += pts_rr
            checklist.append({
                "item": "손익비 · 가격 구조",
                "status": st_rr,
                "points": f"{pts_rr}/25",
                "detail": f"손익비 {rr_ratio:.2f}:1 · 손절 {stop_pct:+.2f}% / 목표 {target_pct:+.2f}%",
            })
    else:
        total_score += 12
        checklist.append({
            "item": "손익비 · 가격 구조",
            "status": "⚠️ 주의",
            "points": "12/25",
            "detail": "손절가/목표가 미입력 — 동적 손절·목표 설정을 권장합니다.",
        })

    # Live technical / swing axes (75 pts total)
    rsi14_val: float | None = None
    macd_state = "미조회"
    st_dir_label = "미조회"
    swing_score: int | None = None
    confluence_score: int | None = tv_score
    buy_suitability: int | None = None
    rec_stop: float | None = None
    rec_target: float | None = None
    live_close: float | None = None
    ml_pred: dict[str, Any] | None = None

    if ohlcv is not None and len(ohlcv) >= 35:
        from quant_ml_engine import DEFAULT_MODEL_DIR, predict_symbol_ml
        from swing_3day_engine import evaluate_3day_swing
        from tv_strategies import analyze_tv_strategies, extract_numbered_trade_points

        tv_res = analyze_tv_strategies(ohlcv)
        _pts, assess = extract_numbered_trade_points(tv_res.enriched)
        sw_res = evaluate_3day_swing(ohlcv, market="KR" if market == "KRX" else ("US" if market == "US" else "AUTO"))
        try:
            ml_pred = predict_symbol_ml(
                market=market,
                frame=ohlcv,
                rr_ratio=rr_ratio,
                budget=budget,
                entry_price=price if price > 0 else float(tv_res.close),
                model_dir=model_dir or DEFAULT_MODEL_DIR,
            )
        except Exception as exc:
            LOGGER.warning("퀀트 ML 추론 건너뜀(%s): %s", symbol, exc)
            ml_pred = None

        live_close = float(tv_res.close)
        rec_stop = float(tv_res.dynamic_stop)
        rec_target = float(tv_res.dynamic_target)
        rsi14_val = float(assess["rsi14"])
        macd_state = str(assess["macd_state"])
        st_bull = tv_res.supertrend_direction == 1
        st_dir_label = "상승 추세" if st_bull else "하락 추세"
        swing_score = int(sw_res.score)
        confluence_score = int(tv_res.confluence_score)
        buy_suitability = int(assess["buy_score"])
        last_bar = tv_res.enriched.iloc[-1]
        atr14 = float(last_bar["atr14"]) if last_bar["atr14"] == last_bar["atr14"] and last_bar["atr14"] > 0 else live_close * 0.02
        above_vwap = live_close > float(last_bar["vwap20"])
        ema_bull = bool(float(last_bar["ema21"]) >= float(last_bar["ema55"]))
        rvol_val = float(sw_res.rvol)

        # 2. RSI & MACD Momentum (20 pts)
        if is_buy:
            pts_mom = 0
            if 32.0 <= rsi14_val <= 65.0:
                pts_mom += 10
            elif rsi14_val < 32.0:
                pts_mom += 8
            elif rsi14_val <= 72.0:
                pts_mom += 5
            if macd_state in {"골든크로스", "상승 가속", "반등 전환"}:
                pts_mom += 10
            elif macd_state == "중립":
                pts_mom += 5
        else:
            pts_mom = 0
            if rsi14_val >= 65.0:
                pts_mom += 10
            elif rsi14_val >= 52.0:
                pts_mom += 6
            if macd_state in {"데드크로스", "하락 가속", "둔화"}:
                pts_mom += 10
            elif macd_state == "중립":
                pts_mom += 5
        total_score += pts_mom
        checklist.append({
            "item": "RSI · MACD 모멘텀",
            "status": "✅ 통과" if pts_mom >= 14 else ("⚠️ 주의" if pts_mom >= 8 else "⛔ 거절"),
            "points": f"{pts_mom}/20",
            "detail": f"RSI(14) {rsi14_val:.1f} · MACD {macd_state}",
        })

        # 3. Trend Alignment: SuperTrend + VWAP + EMA (20 pts)
        if is_buy:
            pts_trend = (9 if st_bull else 2) + (6 if above_vwap else 1) + (5 if ema_bull else 1)
        else:
            pts_trend = (9 if not st_bull else 2) + (6 if not above_vwap else 1) + (5 if not ema_bull else 1)
        total_score += pts_trend
        checklist.append({
            "item": "추세 정렬 (SuperTrend·VWAP·EMA)",
            "status": "✅ 통과" if pts_trend >= 14 else ("⚠️ 주의" if pts_trend >= 8 else "⛔ 거절"),
            "points": f"{pts_trend}/20",
            "detail": f"SuperTrend {st_dir_label} · VWAP {'상회' if above_vwap else '하회'} · EMA {'정배열' if ema_bull else '역배열'}",
        })

        # 4. 3-Day Swing & Confluence Suitability (15 pts)
        ref_score = (
            int(round(0.5 * swing_score + 0.5 * confluence_score))
            if is_buy
            else int(assess["sell_score"])
        )
        pts_sw = min(15, max(2, int(round(ref_score * 0.15))))
        total_score += pts_sw
        checklist.append({
            "item": "3일 스윙 · 컨플루언스",
            "status": "✅ 통과" if pts_sw >= 10 else ("⚠️ 주의" if pts_sw >= 6 else "⛔ 거절"),
            "points": f"{pts_sw}/15",
            "detail": f"3일 스윙 {swing_score}점 ({sw_res.setup_type}) · 컨플루언스 {confluence_score}점",
        })

        # 5. Volatility / ATR Stop Sanity (10 pts)
        if stop_price and stop_price > 0 and price > 0:
            stop_atr = abs(price - stop_price) / max(atr14, 1e-9)
            if 0.8 <= stop_atr <= 3.0:
                pts_atr, st_atr = 10, "✅ 통과"
                atr_msg = f"손절폭 {stop_atr:.2f} ATR (변동성 대비 적정)"
            elif 0.5 <= stop_atr <= 4.0:
                pts_atr, st_atr = 6, "⚠️ 주의"
                atr_msg = f"손절폭 {stop_atr:.2f} ATR ({'다소 타이트' if stop_atr < 0.8 else '다소 넓음'})"
            else:
                pts_atr, st_atr = 2, "⛔ 거절"
                atr_msg = f"손절폭 {stop_atr:.2f} ATR ({'노이즈 손절 위험' if stop_atr < 0.5 else '과도한 손실폭'})"
        else:
            pts_atr, st_atr, atr_msg = 6, "⚠️ 주의", f"ATR(14) {atr14:,.2f} 기준 손절 설정 권장"
        total_score += pts_atr
        checklist.append({"item": "변동성 대비 손절 적정성", "status": st_atr, "points": f"{pts_atr}/10", "detail": atr_msg})

        # 6. Volume / RVOL Confirmation (10 pts)
        pts_vol = 10 if rvol_val >= 1.2 else (7 if rvol_val >= 0.75 else 4)
        total_score += pts_vol
        checklist.append({
            "item": "거래량 · 수급 활력 (RVOL)",
            "status": "✅ 통과" if pts_vol >= 7 else "⚠️ 주의",
            "points": f"{pts_vol}/10",
            "detail": f"실효 RVOL {rvol_val:.2f}x · 3일 기대폭 ±{sw_res.expected_3d_move_pct:.1f}%",
        })

        # 7. Verified Institutional Criteria (Minervini SEPA + Connors RSI-2) & Trained AFML/Qlib ML
        if ml_pred is not None:
            sepa = ml_pred.get("minervini_sepa") or {}
            conn = ml_pred.get("connors_rsi2") or {}
            sepa_passed = int(sepa.get("passed", 0))
            sepa_total = int(sepa.get("total", 8))
            sepa_status = "✅ 통과" if sepa_passed >= 6 else ("⚠️ 주의" if sepa_passed >= 4 else "⛔ 거절")
            checklist.append({
                "item": "검증 기준 (Minervini SEPA · Connors RSI2)",
                "status": sepa_status,
                "points": f"{sepa_passed}/{sepa_total}",
                "detail": f"SEPA {sepa_passed}/{sepa_total} ({sepa.get('grade', '-')}) · RSI(2) {conn.get('rsi2', '-')} ({conn.get('signal', '-')})",
            })

            if ml_pred.get("model_loaded"):
                raw_p = float(ml_pred["win_prob"])
                eff_p = raw_p if is_buy else (1.0 - raw_p)
                thresh = float(ml_pred.get("threshold") or 0.52)
                di_val = float(ml_pred.get("freqai_di") or 0.0)
                is_ood = bool(ml_pred.get("is_ood_anomaly"))
                oos_auc_val = ml_pred.get("oos_roc_auc")
                # AFML Out-of-Sample Model Governance Gate:
                # Only grant full ML weight when Purged-CV OOS AUC confirms real edge.
                if oos_auc_val is not None and float(oos_auc_val) >= 0.52:
                    ml_weight, gov_label = 0.35, "OOS 검증 통과(35% 반영)"
                elif oos_auc_val is not None and float(oos_auc_val) >= 0.50:
                    ml_weight, gov_label = 0.20, "OOS 경계(20% 보조반영)"
                else:
                    ml_weight, gov_label = 0.0, "OOS 미달(참고 전용 · 퀀트 기준 우선)"
                ml_score_100 = max(10, min(98, int(round(50.0 + (eff_p - thresh) * 260.0 + 18.0))))
                if is_ood:
                    ml_score_100 = max(15, ml_score_100 - 12)
                if ml_weight > 0.0:
                    total_score = int(round((1.0 - ml_weight) * total_score + ml_weight * ml_score_100))
                ml_st = "⚠️ 참고" if ml_weight == 0.0 else ("⚠️ 주의" if is_ood else ("✅ 통과" if eff_p >= thresh else "⛔ 거절"))
                di_label = f"이상치(DI {di_val:.2f})" if is_ood else f"정상(DI {di_val:.2f})"
                checklist.append({
                    "item": "학습 ML 메타승률 (AFML · Qlib)",
                    "status": ml_st,
                    "points": f"{eff_p * 100:.1f}%",
                    "detail": (
                        f"예측 {eff_p * 100:.1f}% (기준 {thresh * 100:.1f}%) · "
                        f"OOS AUC {oos_auc_val or '-'} · {gov_label} · FreqAI {di_label}"
                    ),
                })
    else:
        # Pure price/level structured check when OHLCV unavailable
        base_extra = int(round((tv_score or 60) * 0.55))
        total_score = min(100, total_score + base_extra)
        checklist.append({
            "item": "실시간 차트 데이터",
            "status": "⚠️ 주의",
            "points": f"{base_extra}/75",
            "detail": "실시간 봉 조회 불가 — 입력 가격·손익비 기준 구조화 평가",
        })

    if invalid_levels:
        total_score = min(total_score, 25)
    total_score = max(0, min(100, int(total_score)))
    approved = (not invalid_levels) and (rr_ratio is None or rr_ratio >= 1.15) and total_score >= min_score
    risk_grade = "LOW (안정)" if (total_score >= 75 and not invalid_levels) else ("MEDIUM (보통)" if total_score >= 55 else "HIGH (주의)")

    ml_loaded = bool(ml_pred and ml_pred.get("model_loaded"))
    engine_code = "quant-ml-v3" if ml_loaded else "quant-ai-v2"
    engine_label = (
        "quant-ml-v3 (AFML Purged-CV + Qlib Alpha30 + 6축 퀀트)"
        if ml_loaded
        else "quant-ai-v2 (실시간 6축 퀀트 · SEPA/Connors)"
    )

    if invalid_levels:
        summary = "손절가·목표가 가격 구조 오류로 진입 거절"
    elif approved:
        ml_part = f" / ML승률 {ml_pred['win_prob_pct']:.1f}%" if ml_loaded else ""
        summary = f"{act} 승인 · 손익비 {rr_ratio or '-'}{ml_part} / RSI {rsi14_val or '-'} / {st_dir_label}"
    elif rr_ratio is not None and rr_ratio < 1.15:
        summary = f"손익비 부족({rr_ratio:.2f}:1 < 1.2:1)으로 안전 보류"
    else:
        ml_part = f" · ML승률 {ml_pred['win_prob_pct']:.1f}%" if ml_loaded else ""
        summary = f"종합 점수 미달({total_score}<{min_score}){ml_part} · {st_dir_label} / MACD {macd_state}"

    details: dict[str, Any] = {
        "engine": engine_label,
        "decision": "APPROVE" if approved else "REJECT",
        "score": total_score,
        "min_score": min_score,
        "risk_grade": risk_grade,
        "market": market,
        "action": act,
        "symbol": symbol,
        "name": name,
        "input_price": price,
        "live_price": live_close,
        "rr_ratio": rr_ratio,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "rsi14": rsi14_val,
        "macd_state": macd_state,
        "supertrend": st_dir_label,
        "swing_3d_score": swing_score,
        "confluence_score": confluence_score,
        "buy_suitability": buy_suitability,
        "recommended_stop": rec_stop,
        "recommended_target": rec_target,
        "ml_model_loaded": ml_loaded,
        "ml_win_prob_pct": ml_pred.get("win_prob_pct") if ml_pred else None,
        "ml_threshold_pct": ml_pred.get("threshold_pct") if ml_pred else None,
        "ml_oos_auc": ml_pred.get("oos_roc_auc") if ml_pred else None,
        "ml_trained_at": ml_pred.get("trained_at") if ml_pred else None,
        "freqai_di": ml_pred.get("freqai_di") if ml_pred else None,
        "is_ood_anomaly": ml_pred.get("is_ood_anomaly", False) if ml_pred else False,
        "ml_top_drivers": ml_pred.get("top_drivers", []) if ml_pred else [],
        "minervini_sepa": ml_pred.get("minervini_sepa") if ml_pred else None,
        "connors_rsi2": ml_pred.get("connors_rsi2") if ml_pred else None,
        "kelly_sizing": ml_pred.get("kelly_sizing") if ml_pred else None,
        "summary": summary,
        "checklist": checklist,
    }
    return AIDecision(
        approved=approved,
        score=total_score,
        reason=summary,
        model=engine_code,
        skipped=False,
        details=details,
    )


async def evaluate_trade_candidate(
    *,
    market: str,
    action: str,
    symbol: str,
    name: str,
    price: float,
    stop_price: float | None = None,
    target_price: float | None = None,
    tv_score: int | None = None,
    extra_context: str = "",
    min_score: int = 60,
    force: bool = False,
    ohlcv: Any | None = None,
    allow_local_fallback: bool = False,
    budget: float | None = None,
    model_dir: Any | None = None,
    deep_analysis: bool = True,
    caller_source: str = "BOT",
    quota_ledger_path: str | Path | None = None,
) -> AIDecision:
    """Run Gemini/local analysis as advice and let GPT Astra make the final bot-order decision."""
    model = resolve_gemini_model(deep_analysis=deep_analysis)
    if not force and not deep_analysis and not is_ai_enabled():
        return AIDecision(
            approved=True,
            score=None,
            reason="AI 필터 비활성",
            model=model,
            skipped=True,
        )

    quant_decision: AIDecision | None = None
    if ohlcv is not None or allow_local_fallback or (force and not os.getenv("GEMINI_API_KEY", "").strip()):
        quant_decision = evaluate_quant_ai_structured(
            market=market,
            action=action,
            symbol=symbol,
            name=name,
            price=price,
            stop_price=stop_price,
            target_price=target_price,
            tv_score=tv_score,
            ohlcv=ohlcv,
            min_score=min_score,
            budget=budget,
            model_dir=model_dir,
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        if deep_analysis:
            return await _evaluate_gpt_primary_trade(
                market=market, action=action, symbol=symbol, name=name, price=price,
                stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                min_score=min_score, caller_source=caller_source,
                quant_decision=quant_decision, extra_context=f"{extra_context}; GEMINI_API_KEY 미설정 (Gemini 의견 없음)",
            )
        if quant_decision is not None:
            return quant_decision
        return AIDecision(
            approved=False,
            score=0,
            reason="AI 필터가 켜져 있으나 GEMINI_API_KEY가 미설정되어 매수를 보류합니다.",
            model=model,
            skipped=False,
        )

    q_cfg = GeminiQuotaConfig.from_environment()
    q_path = _resolve_quota_ledger_path(quota_ledger_path)

    # 1. Free-tier quota saver: never spend an API call on structurally invalid stop/target setups
    if not deep_analysis and quant_decision is not None and quant_decision.details:
        d_pre = quant_decision.details
        pre_rr = d_pre.get("rr_ratio")
        if (quant_decision.score is not None and quant_decision.score <= 25) or (
            pre_rr is not None and float(pre_rr) < 1.15
        ):
            saved_details = dict(d_pre)
            saved_details["quota_note"] = "가격·손익비 구조 미달로 사전 차단 (무료 API 호출 절약)"
            return AIDecision(
                approved=False,
                score=quant_decision.score,
                reason=quant_decision.reason,
                model=quant_decision.model,
                skipped=False,
                details=saved_details,
            )

    # 2. Persistent 30-min response cache (0 API calls for repeated audits of the same setup)
    cache_key = _make_cache_key(
        api_key=api_key,
        model=model,
        market=market,
        action=action,
        symbol=symbol,
        price=price,
        stop_price=stop_price,
        target_price=target_price,
        min_score=min_score,
        deep_analysis=deep_analysis,
    )
    cached = _quota_lookup_cache(q_path, cache_key, q_cfg.cache_ttl_seconds)
    if cached is not None:
        cached_details = dict(quant_decision.details) if (quant_decision and quant_decision.details) else {}
        if isinstance(cached.get("agent_consensus"), list) and cached["agent_consensus"]:
            cached_details["agent_consensus"] = cached["agent_consensus"]
        cached_details.update(
            {
                "engine": f"{cached['model']} (캐시 재사용 · 무료 API 절약)",
                "gemini_model": cached["model"],
                "decision": "APPROVE" if cached["approved"] else "REJECT",
                "score": cached["score"],
                "summary": cached["reason"],
                "cache_hit": True,
            }
        )
        return AIDecision(
            approved=bool(cached["approved"]),
            score=int(cached["score"]),
            reason=f"{cached['reason']} (캐시)",
            model=str(cached["model"]),
            skipped=False,
            details=cached_details,
        )

    # 3. Persistent Free-Tier Daily / Bot-Reserve / RPM Quota Guard
    allowed, wait_sec, block_reason = _quota_try_acquire(
        q_path, q_cfg, caller_source=caller_source, model=model
    )
    if not allowed:
        LOGGER.info("Gemini 무료 한도 가드 발동(%s/%s): %s", caller_source, symbol, block_reason)
        if deep_analysis:
            return await _evaluate_gpt_primary_trade(
                market=market, action=action, symbol=symbol, name=name, price=price,
                stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                min_score=min_score, caller_source=caller_source,
                quant_decision=quant_decision,
                extra_context=f"{extra_context}; Gemini 자문 제한: {block_reason}",
                gemini_advisory={"status": "limit", "reason": block_reason},
            )
        if allow_local_fallback and quant_decision is not None:
            fb_details = dict(quant_decision.details or {})
            fb_details["quota_note"] = block_reason
            return AIDecision(
                approved=quant_decision.approved,
                score=quant_decision.score,
                reason=f"{quant_decision.reason} ({block_reason})",
                model=quant_decision.model,
                skipped=False,
                details=fb_details,
            )
        return AIDecision(
            approved=False,
            score=0,
            reason=block_reason,
            model=model,
            skipped=False,
        )
    if wait_sec > 0:
        await asyncio.sleep(min(wait_sec, 6.0))

    rr_text = "unknown"
    if stop_price and target_price and stop_price < price < target_price:
        rr = (target_price - price) / max(price - stop_price, 1e-9)
        rr_text = f"{rr:.2f}:1"

    quant_ctx = extra_context or "none"
    if quant_decision and quant_decision.details:
        d = quant_decision.details
        sepa_d = d.get("minervini_sepa") or {}
        kelly_d = d.get("kelly_sizing") or {}
        quant_ctx = (
            f"quant_ai={d['score']}/100, ml_win_prob={d.get('ml_win_prob_pct')}%, "
            f"ml_oos_auc={d.get('ml_oos_auc')}, freqai_di={d.get('freqai_di')}, "
            f"sepa={sepa_d.get('passed')}/{sepa_d.get('total')}, half_kelly_weight={kelly_d.get('recommended_weight_pct')}%, "
            f"rsi14={d.get('rsi14')}, macd={d.get('macd_state')}, "
            f"supertrend={d.get('supertrend')}, swing_3d={d.get('swing_3d_score')}; {quant_ctx}"
        )

    prompt = (
        "You are a 3-agent quantitative investment committee (inspired by TradingAgents) reviewing a swing trade setup: "
        "(1) technical: chart trend, RSI/MACD/SuperTrend/SEPA alignment; "
        "(2) risk: risk/reward >= 1.2:1, ATR stop sanity, Half-Kelly sizing, FreqAI OOD anomaly; "
        "(3) macro: market regime, cross-asset tailwind, investor flow. "
        "Synthesize all 3 opinions as Portfolio Manager and respond ONLY with valid JSON: "
        '{"decision":"APPROVE" or "REJECT","score":integer 0-100,"reason":"concise Korean summary under 45 chars",'
        '"agents":{"technical":{"verdict":"APPROVE|CAUTION|REJECT","note":"short Korean under 28 chars"},'
        '"risk":{"verdict":"APPROVE|CAUTION|REJECT","note":"short Korean under 28 chars"},'
        '"macro":{"verdict":"APPROVE|CAUTION|REJECT","note":"short Korean under 28 chars"}}}. '
        "Reject if risk/reward is poor (<1.2:1), price/levels look invalid, or setup quality is weak. "
        f"market={market}; action={action}; symbol={symbol}; name={name}; "
        f"price={price}; stop={stop_price}; target={target_price}; risk_reward={rr_text}; "
        f"quant_score={tv_score}; context={quant_ctx}."
    )

    candidate_models = _candidate_gemini_models(model, free_tier_mode=q_cfg.free_tier_mode)
    try:
        used_model = model
        response = None
        async with httpx.AsyncClient(timeout=18.0) as client:
            for idx, cand_model in enumerate(candidate_models):
                used_model = cand_model
                url = _gemini_generate_url(cand_model, api_key)
                gen_cfg: dict[str, Any] = {
                    "temperature": 0.1,
                    "maxOutputTokens": 1024,
                    "responseMimeType": "application/json",
                }
                if "2.5" in cand_model:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                elif cand_model in {"gemini-3-flash-preview", "gemini-3.8-flash"}:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
                try:
                    resp = await client.post(
                        url,
                        headers={"x-goog-api-key": api_key},
                        json={"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                    )
                except httpx.HTTPError as http_exc:
                    if idx < len(candidate_models) - 1:
                        LOGGER.warning("Gemini 모델 %s 통신 지연/오류(%s) — 다음 모델로 폴백합니다.", cand_model, type(http_exc).__name__)
                        continue
                    raise
                status_code = getattr(resp, "status_code", 200)
                if status_code == 429:
                    body_txt = str(getattr(resp, "text", "") or "").lower()
                    _quota_record_rate_limit(
                        q_path,
                        is_daily_exhausted=("perday" in body_txt or "daily" in body_txt),
                    )
                if status_code == 400 and "thinkingConfig" in gen_cfg:
                    gen_cfg.pop("thinkingConfig", None)
                    resp = await client.post(
                        url,
                        headers={"x-goog-api-key": api_key},
                        json={"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                    )
                    status_code = getattr(resp, "status_code", 200)
                if status_code in {400, 404, 429, 503} and idx < len(candidate_models) - 1:
                    LOGGER.warning("Gemini 모델 %s 응답 HTTP %s — 다음 모델로 폴백합니다.", cand_model, status_code)
                    continue
                response = resp
                break

        if response is None:
            if deep_analysis:
                return await _evaluate_gpt_primary_trade(
                    market=market, action=action, symbol=symbol, name=name, price=price,
                    stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                    min_score=min_score, caller_source=caller_source,
                    quant_decision=quant_decision, extra_context=f"{extra_context}; Gemini 응답 없음",
                    gemini_advisory={"status": "error", "reason": "Gemini 응답 없음"},
                )
            return AIDecision(False, 0, "Gemini 응답 없음", used_model)
        response.raise_for_status()
        candidates = response.json().get("candidates", [])
        if not candidates:
            if deep_analysis:
                return await _evaluate_gpt_primary_trade(
                    market=market, action=action, symbol=symbol, name=name, price=price,
                    stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                    min_score=min_score, caller_source=caller_source,
                    quant_decision=quant_decision, extra_context=f"{extra_context}; Gemini 판단 없음",
                    gemini_advisory={"status": "empty", "reason": "Gemini 판단 후보 없음"},
                )
            return AIDecision(False, 0, "Gemini 응답 후보 없음", used_model)
        parts = candidates[0].get("content", {}).get("parts", [])
        raw_text = _join_response_parts(parts)
        parsed = _extract_json_object(raw_text)
        decision_str = str(parsed.get("decision", "")).strip().upper()
        score_val = int(round(float(parsed.get("score", 0))))
        score_val = max(0, min(100, score_val))
        reason_str = str(parsed.get("reason", "")).strip() or f"Gemini {decision_str}"
        if decision_str not in {"APPROVE", "REJECT"}:
            if deep_analysis:
                return await _evaluate_gpt_primary_trade(
                    market=market, action=action, symbol=symbol, name=name, price=price,
                    stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                    min_score=min_score, caller_source=caller_source,
                    quant_decision=quant_decision, extra_context=f"{extra_context}; Gemini 형식 오류",
                    gemini_advisory={"status": "invalid", "reason": "Gemini 판단 형식 오류"},
                )
            return AIDecision(False, 0, "Gemini 판단 형식 오류(안전 거절)", used_model)
        approved = decision_str == "APPROVE" and score_val >= min_score
        if decision_str == "APPROVE" and score_val < min_score:
            reason_str = f"점수 미달({score_val}<{min_score}): {reason_str}"
        agent_consensus = _parse_agent_consensus(parsed.get("agents"))
        _quota_store_cache(
            q_path,
            cache_key,
            {
                "approved": approved,
                "score": score_val,
                "reason": reason_str,
                "model": used_model,
                "agent_consensus": agent_consensus,
            },
            q_cfg.cache_ttl_seconds,
        )
        merged_details = dict(quant_decision.details) if (quant_decision and quant_decision.details) else {}
        if agent_consensus:
            merged_details["agent_consensus"] = agent_consensus
            approve_cnt = sum(1 for a in agent_consensus if a["verdict"] == "APPROVE")
            reject_cnt = sum(1 for a in agent_consensus if a["verdict"] == "REJECT")
            cons_status = "✅ 통과" if approve_cnt >= 2 and reject_cnt == 0 else ("⛔ 거절" if reject_cnt >= 2 else "⚠️ 주의")
            cons_summary = " / ".join(f"{a['role'].split()[0]}:{a['verdict']}" for a in agent_consensus)
            chk = list(merged_details.get("checklist") or [])
            chk.append(
                {
                    "item": f"멀티에이전트 합의 ({used_model})",
                    "status": cons_status,
                    "points": f"{approve_cnt}/{len(agent_consensus)} 찬성",
                    "detail": cons_summary,
                }
            )
            merged_details["checklist"] = chk
        merged_details.update(
            {
                "engine": f"{used_model} (TradingAgents 3역할 합의 + 퀀트 ML)",
                "gemini_model": used_model,
                "gemini_decision": "APPROVE" if approved else "REJECT",
                "gemini_score": score_val,
                "gemini_reason": reason_str,
                "decision": "APPROVE" if approved else "REJECT",
                "score": score_val,
                "summary": reason_str,
                "cache_hit": False,
            }
        )
        if deep_analysis:
            return await _evaluate_gpt_primary_trade(
                market=market, action=action, symbol=symbol, name=name, price=price,
                stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                min_score=min_score, caller_source=caller_source,
                quant_decision=quant_decision, extra_context=f"{extra_context}; {quant_ctx}",
                gemini_advisory={
                    "status": "ok", "model": used_model,
                    "approved": approved, "score": score_val, "reason": reason_str,
                    "role_opinions": agent_consensus,
                },
            )

        gpt_shadow = await _evaluate_openai_shadow(prompt, caller_source=caller_source)
        if gpt_shadow is not None:
            merged_details["gpt_shadow"] = gpt_shadow
        return AIDecision(
            approved=approved,
            score=score_val,
            reason=reason_str,
            model=used_model,
            skipped=False,
            details=merged_details,
        )
    except Exception as exc:
        LOGGER.warning("Gemini 매매 후보 심사 실패(%s): %s", symbol, exc)
        if deep_analysis:
            return await _evaluate_gpt_primary_trade(
                market=market, action=action, symbol=symbol, name=name, price=price,
                stop_price=stop_price, target_price=target_price, tv_score=tv_score,
                min_score=min_score, caller_source=caller_source,
                quant_decision=quant_decision,
                extra_context=f"{extra_context}; Gemini 자문 오류: {type(exc).__name__}",
                gemini_advisory={"status": "error", "reason": f"Gemini {type(exc).__name__}"},
            )
        if allow_local_fallback and quant_decision is not None:
            fallback_details = dict(quant_decision.details or {})
            fallback_details["gemini_note"] = f"Gemini({model}) 호출 오류({type(exc).__name__})로 자체 퀀트 AI로 대체 심사"
            return AIDecision(
                approved=quant_decision.approved,
                score=quant_decision.score,
                reason=f"{quant_decision.reason} (자체 퀀트 AI 대체)",
                model=quant_decision.model,
                skipped=False,
                details=fallback_details,
            )
        return AIDecision(
            approved=False,
            score=0,
            reason=f"AI 심사 호출 실패로 안전 보류({type(exc).__name__})",
            model=model,
            skipped=False,
        )


def evaluate_trade_candidate_sync(**kwargs: Any) -> AIDecision:
    """Synchronous wrapper for paper/live bot loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(evaluate_trade_candidate(**kwargs))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(evaluate_trade_candidate(**kwargs))).result()


def evaluate_gpt_exit_candidate_sync(
    *,
    market: str,
    symbol: str,
    name: str,
    price: float,
    buy_price: float,
    exit_signal: str,
    tv_score: int | None = None,
    ohlcv: Any | None = None,
    caller_source: str = "BOT_EXIT",
) -> AIDecision:
    """Ask Astra to approve a discretionary exit; hard stop-loss execution stays immediate in the bot."""
    pnl_pct = ((float(price) / float(buy_price)) - 1.0) * 100.0 if buy_price > 0 else 0.0
    return evaluate_trade_candidate_sync(
        market=market,
        action="SELL",
        symbol=symbol,
        name=name,
        price=float(price),
        tv_score=tv_score,
        extra_context=(
            f"보유 포지션의 매도 검토. 보조 로컬 시그널={exit_signal}; "
            f"평단={buy_price}; 평가손익률={pnl_pct:+.2f}%. APPROVE는 매도, REJECT는 보유 유지."
        ),
        force=True,
        ohlcv=ohlcv,
        allow_local_fallback=True,
        deep_analysis=True,
        caller_source=caller_source,
    )


# ---------------------------------------------------------------------------
# Crypto Real-Time Scalping: Astra final per-candidate approval; cached regime is advisory.
# ---------------------------------------------------------------------------
SCALP_AI_MODE_REGIME_CACHE = "regime_cache"
SCALP_AI_MODE_PER_TRADE = "per_trade"
VALID_SCALP_AI_MODES = frozenset({SCALP_AI_MODE_REGIME_CACHE, SCALP_AI_MODE_PER_TRADE})
DEFAULT_REGIME_CACHE_PATH = Path(__file__).resolve().parent / "data" / "upbit_regime_cache.json"


def resolve_scalp_ai_mode(override: str | None = None) -> str:
    """All crypto entries require Astra per-candidate approval; old cache mode is advisory only."""
    return SCALP_AI_MODE_PER_TRADE


def resolve_regime_cache_minutes(override: int | None = None) -> int:
    """Resolve background Gemini regime cache TTL in minutes (clamped 15..30m by default)."""
    if override is not None:
        return max(1, min(60, int(override)))
    return max(15, min(30, _env_int("UPBIT_REGIME_CACHE_MINUTES", 20, minimum=15)))


def _resolve_regime_cache_path(cache_path: str | Path | None = None) -> Path | None:
    if cache_path is not None:
        return Path(cache_path)
    env_p = os.getenv("UPBIT_REGIME_CACHE_PATH", "").strip()
    if env_p:
        return Path(env_p)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    return DEFAULT_REGIME_CACHE_PATH


def load_cached_crypto_regime(
    cache_path: str | Path | None = None,
    *,
    now_ts: float | None = None,
    allow_expired: bool = False,
) -> dict[str, Any] | None:
    """Load persisted Upbit Gemini market regime verdict from disk."""
    path = _resolve_regime_cache_path(cache_path)
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
    except (OSError, json.JSONDecodeError):
        return None
    now_epoch = time.time() if now_ts is None else float(now_ts)
    expires_at = float(data.get("expires_at") or 0.0)
    if not allow_expired and expires_at <= now_epoch:
        return None
    return data


def _save_crypto_regime_cache(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            json.dump(payload, tf, ensure_ascii=False, indent=2)
            tf.write("\n")
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        LOGGER.debug("업비트 장세 캐시 저장 실패: %s", exc)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _local_crypto_regime_fallback(
    *,
    btc_change_15m_pct: float,
    btc_rsi7: float,
    btc_above_ema20: bool,
    breadth_bullish_pct: float,
    avg_spread_pct: float,
    btc_regime_ok: bool,
    note: str = "",
) -> dict[str, Any]:
    """Deterministic crypto market regime calculation when Gemini is skipped or unavailable."""
    score = 55
    if btc_regime_ok:
        score += 12
    else:
        score -= 28
    if btc_above_ema20:
        score += 8
    else:
        score -= 8
    if btc_change_15m_pct <= -1.8:
        score -= 22
    elif btc_change_15m_pct >= 0.4:
        score += 8
    if breadth_bullish_pct >= 55.0:
        score += 10
    elif breadth_bullish_pct <= 25.0:
        score -= 12
    if avg_spread_pct > 0.22:
        score -= 8
    if btc_rsi7 < 30.0:
        score -= 10
    score = max(0, min(100, int(round(score))))
    approved = bool(btc_regime_ok and score >= 48 and btc_change_15m_pct > -2.0)
    if not approved:
        regime = "RISK_OFF"
        reason = f"BTC 급락·약세 장세(점수 {score}) · 신규 매수 보류"
    elif score >= 68:
        regime = "BULL"
        reason = f"BTC 상승·수급 양호(점수 {score}) · 스캘핑 매수 허용"
    else:
        regime = "NEUTRAL"
        reason = f"중립·선별 장세(점수 {score}) · 스캘핑 매수 허용"
    if note:
        reason = f"{reason} ({note})"
    return {
        "approved": approved,
        "regime": regime,
        "score": score,
        "reason": reason,
        "model": "local-regime-v1",
        "source": "local",
    }


async def evaluate_crypto_regime(
    *,
    btc_price: float,
    btc_change_15m_pct: float = 0.0,
    btc_rsi7: float = 50.0,
    btc_above_ema20: bool = True,
    breadth_bullish_pct: float = 50.0,
    avg_spread_pct: float = 0.08,
    btc_regime_ok: bool = True,
    ttl_minutes: int | None = None,
    force_refresh: bool = False,
    cache_path: str | Path | None = None,
    quota_ledger_path: str | Path | None = None,
) -> AIDecision:
    """Evaluate overall Upbit crypto scalping regime with Gemini once every 15-30m (cached on disk)."""
    ttl_min = resolve_regime_cache_minutes(ttl_minutes)
    c_path = _resolve_regime_cache_path(cache_path)
    now_epoch = time.time()
    now_iso = datetime.now(KST_TZ).isoformat(timespec="seconds")

    if not force_refresh:
        cached = load_cached_crypto_regime(c_path, now_ts=now_epoch)
        if cached is not None:
            return AIDecision(
                approved=bool(cached.get("approved", True)),
                score=int(cached.get("score", 60)),
                reason=str(cached.get("reason") or "장세 캐시 재사용"),
                model=str(cached.get("model") or resolve_gemini_model()),
                skipped=False,
                details={**cached, "cache_hit": True},
            )

    local_fb = _local_crypto_regime_fallback(
        btc_change_15m_pct=btc_change_15m_pct,
        btc_rsi7=btc_rsi7,
        btc_above_ema20=btc_above_ema20,
        breadth_bullish_pct=breadth_bullish_pct,
        avg_spread_pct=avg_spread_pct,
        btc_regime_ok=btc_regime_ok,
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = resolve_gemini_model(deep_analysis=False)
    if not is_ai_enabled() or not api_key:
        payload = {
            **local_fb,
            "updated_at": now_iso,
            "expires_at": now_epoch + ttl_min * 60,
            "ttl_minutes": ttl_min,
            "btc_price": round(float(btc_price), 2),
            "btc_change_15m_pct": round(float(btc_change_15m_pct), 3),
            "breadth_bullish_pct": round(float(breadth_bullish_pct), 1),
        }
        _save_crypto_regime_cache(c_path, payload)
        return AIDecision(
            approved=payload["approved"],
            score=payload["score"],
            reason=payload["reason"],
            model=payload["model"],
            skipped=False,
            details={**payload, "cache_hit": False},
        )

    q_cfg = GeminiQuotaConfig.from_environment()
    q_path = _resolve_quota_ledger_path(quota_ledger_path)
    allowed, wait_sec, block_reason = _quota_try_acquire(
        q_path, q_cfg, caller_source="BOT", model=model
    )
    if not allowed:
        fb = _local_crypto_regime_fallback(
            btc_change_15m_pct=btc_change_15m_pct,
            btc_rsi7=btc_rsi7,
            btc_above_ema20=btc_above_ema20,
            breadth_bullish_pct=breadth_bullish_pct,
            avg_spread_pct=avg_spread_pct,
            btc_regime_ok=btc_regime_ok,
            note=block_reason,
        )
        payload = {
            **fb,
            "updated_at": now_iso,
            "expires_at": now_epoch + min(ttl_min, 15) * 60,
            "ttl_minutes": min(ttl_min, 15),
            "btc_price": round(float(btc_price), 2),
            "btc_change_15m_pct": round(float(btc_change_15m_pct), 3),
            "breadth_bullish_pct": round(float(breadth_bullish_pct), 1),
        }
        _save_crypto_regime_cache(c_path, payload)
        return AIDecision(
            approved=payload["approved"],
            score=payload["score"],
            reason=payload["reason"],
            model=payload["model"],
            skipped=False,
            details={**payload, "cache_hit": False},
        )
    if wait_sec > 0:
        await asyncio.sleep(min(wait_sec, 6.0))

    prompt = (
        "You are a quantitative crypto risk manager deciding whether short-term Upbit KRW scalping "
        "should ALLOW new long entries or PAUSE (RISK_OFF) for the next 20 minutes. "
        "Respond ONLY with valid JSON: "
        '{"decision":"APPROVE" or "REJECT","regime":"BULL" or "NEUTRAL" or "RISK_OFF",'
        '"score":integer 0-100,"reason":"concise Korean summary under 42 chars"}. '
        "Choose REJECT / RISK_OFF only when BTC is actively dumping, market breadth is collapsing, or spreads are dangerously wide; "
        "otherwise APPROVE (BULL or NEUTRAL) so fast scalping entries can run without delay. "
        f"btc_krw={btc_price:.0f}; btc_15m_change_pct={btc_change_15m_pct:+.2f}%; "
        f"btc_rsi7={btc_rsi7:.1f}; btc_above_ema20={btc_above_ema20}; "
        f"btc_local_guard_ok={btc_regime_ok}; top20_bullish_breadth_pct={breadth_bullish_pct:.1f}%; "
        f"avg_orderbook_spread_pct={avg_spread_pct:.3f}%."
    )

    candidate_models = _candidate_gemini_models(model, free_tier_mode=q_cfg.free_tier_mode)
    try:
        used_model = model
        response = None
        async with httpx.AsyncClient(timeout=15.0) as client:
            for idx, cand_model in enumerate(candidate_models):
                used_model = cand_model
                url = _gemini_generate_url(cand_model, api_key)
                gen_cfg: dict[str, Any] = {
                    "temperature": 0.1,
                    "maxOutputTokens": 384,
                    "responseMimeType": "application/json",
                }
                try:
                    resp = await client.post(
                        url,
                        headers={"x-goog-api-key": api_key},
                        json={"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                    )
                except httpx.HTTPError:
                    if idx < len(candidate_models) - 1:
                        continue
                    raise
                status_code = getattr(resp, "status_code", 200)
                if status_code == 429:
                    body_txt = str(getattr(resp, "text", "") or "").lower()
                    _quota_record_rate_limit(
                        q_path,
                        is_daily_exhausted=("perday" in body_txt or "daily" in body_txt),
                    )
                if status_code in {400, 404, 429, 503} and idx < len(candidate_models) - 1:
                    continue
                response = resp
                break

        if response is None:
            raise RuntimeError("Gemini 장세 응답 없음")
        response.raise_for_status()
        cands = response.json().get("candidates", [])
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        raw_text = _join_response_parts(parts)
        parsed = _extract_json_object(raw_text)
        dec_str = str(parsed.get("decision", "")).strip().upper()
        regime_str = str(parsed.get("regime", "NEUTRAL")).strip().upper()
        if regime_str not in {"BULL", "NEUTRAL", "RISK_OFF"}:
            regime_str = "RISK_OFF" if dec_str == "REJECT" else "NEUTRAL"
        score_val = max(0, min(100, int(round(float(parsed.get("score", 60))))))
        reason_str = str(parsed.get("reason", "")).strip() or f"Gemini 장세 {regime_str}"
        approved = bool(dec_str == "APPROVE" and regime_str != "RISK_OFF" and btc_regime_ok)
        if not btc_regime_ok:
            approved = False
            regime_str = "RISK_OFF"
            reason_str = f"BTC 급락 안전차단 · {reason_str}"
        payload = {
            "approved": approved,
            "regime": regime_str,
            "score": score_val,
            "reason": reason_str,
            "model": used_model,
            "source": "gemini",
            "updated_at": now_iso,
            "expires_at": now_epoch + ttl_min * 60,
            "ttl_minutes": ttl_min,
            "btc_price": round(float(btc_price), 2),
            "btc_change_15m_pct": round(float(btc_change_15m_pct), 3),
            "breadth_bullish_pct": round(float(breadth_bullish_pct), 1),
        }
        _save_crypto_regime_cache(c_path, payload)
        return AIDecision(
            approved=approved,
            score=score_val,
            reason=reason_str,
            model=used_model,
            skipped=False,
            details={**payload, "cache_hit": False},
        )
    except Exception as exc:
        LOGGER.warning("Gemini 코인 장세 필터 호출 실패(로컬 폴백 적용): %s", exc)
        fb = _local_crypto_regime_fallback(
            btc_change_15m_pct=btc_change_15m_pct,
            btc_rsi7=btc_rsi7,
            btc_above_ema20=btc_above_ema20,
            breadth_bullish_pct=breadth_bullish_pct,
            avg_spread_pct=avg_spread_pct,
            btc_regime_ok=btc_regime_ok,
            note=f"로컬 대체({type(exc).__name__})",
        )
        payload = {
            **fb,
            "updated_at": now_iso,
            "expires_at": now_epoch + min(ttl_min, 10) * 60,
            "ttl_minutes": min(ttl_min, 10),
            "btc_price": round(float(btc_price), 2),
            "btc_change_15m_pct": round(float(btc_change_15m_pct), 3),
            "breadth_bullish_pct": round(float(breadth_bullish_pct), 1),
        }
        _save_crypto_regime_cache(c_path, payload)
        return AIDecision(
            approved=payload["approved"],
            score=payload["score"],
            reason=payload["reason"],
            model=payload["model"],
            skipped=False,
            details={**payload, "cache_hit": False},
        )


def evaluate_crypto_regime_sync(**kwargs: Any) -> AIDecision:
    """Synchronous wrapper for evaluate_crypto_regime."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(evaluate_crypto_regime(**kwargs))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(evaluate_crypto_regime(**kwargs))).result()
