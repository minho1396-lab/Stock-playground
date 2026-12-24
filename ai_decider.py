"""Gemini AI trade approval filter and structured pre-buy scorer."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AIDecision:
    approved: bool
    score: int | None
    reason: str
    model: str
    skipped: bool = False


def is_ai_enabled() -> bool:
    return os.getenv("AI_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("AI 응답이 JSON 객체가 아닙니다.")
    return parsed


async def should_execute(action: str, symbol: str, price: float | None) -> tuple[bool, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    if not api_key:
        return False, "AI is enabled but GEMINI_API_KEY is not configured"

    prompt = (
        "You are a conservative filter for a US stock trading signal, not a financial adviser. "
        "Reply with exactly one word: APPROVE or REJECT. "
        "Reject if any required information is missing or uncertain. "
        f"Signal action={action}; symbol={symbol}; current price={price or 'unknown'}."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(
            url,
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 64},
            },
        )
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
) -> AIDecision:
    """Ask Gemini to score (0-100) and approve/reject a candidate trade with a concise Korean reason."""
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    if not force and not is_ai_enabled():
        return AIDecision(
            approved=True,
            score=None,
            reason="AI 필터 비활성",
            model=model,
            skipped=True,
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return AIDecision(
            approved=False,
            score=0,
            reason="AI 필터가 켜져 있으나 GEMINI_API_KEY가 미설정되어 매수를 보류합니다.",
            model=model,
            skipped=False,
        )

    rr_text = "unknown"
    if stop_price and target_price and stop_price < price < target_price:
        rr = (target_price - price) / max(price - stop_price, 1e-9)
        rr_text = f"{rr:.2f}:1"

    prompt = (
        "You are a strict quantitative risk-control filter for a short-term swing trading bot. "
        "Evaluate the trade setup and respond ONLY with a valid JSON object matching: "
        '{"decision":"APPROVE" or "REJECT","score":integer 0-100,"reason":"concise Korean reason under 45 chars"}. '
        "Reject if risk/reward is poor (<1.2:1), price/levels look invalid, or setup quality is weak. "
        f"market={market}; action={action}; symbol={symbol}; name={name}; "
        f"price={price}; stop={stop_price}; target={target_price}; risk_reward={rr_text}; "
        f"quant_score={tv_score}; context={extra_context or 'none'}."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    try:
        async with httpx.AsyncClient(timeout=18.0) as client:
            response = await client.post(
                url,
                headers={"x-goog-api-key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 160},
                },
            )
            response.raise_for_status()
            candidates = response.json().get("candidates", [])
            if not candidates:
                return AIDecision(False, 0, "Gemini 응답 후보 없음", model)
            parts = candidates[0].get("content", {}).get("parts", [])
            raw_text = " ".join(
                part["text"] for part in parts if isinstance(part.get("text"), str)
            ).strip()
            parsed = _extract_json_object(raw_text)
            decision_str = str(parsed.get("decision", "")).strip().upper()
            score_val = int(round(float(parsed.get("score", 0))))
            score_val = max(0, min(100, score_val))
            reason_str = str(parsed.get("reason", "")).strip() or f"Gemini {decision_str}"
            if decision_str not in {"APPROVE", "REJECT"}:
                return AIDecision(False, 0, "Gemini 판단 형식 오류(안전 거절)", model)
            approved = decision_str == "APPROVE" and score_val >= min_score
            if decision_str == "APPROVE" and score_val < min_score:
                reason_str = f"점수 미달({score_val}<{min_score}): {reason_str}"
            return AIDecision(
                approved=approved,
                score=score_val,
                reason=reason_str,
                model=model,
                skipped=False,
            )
    except Exception as exc:
        LOGGER.warning("Gemini 매매 후보 심사 실패(%s): %s", symbol, exc)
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
