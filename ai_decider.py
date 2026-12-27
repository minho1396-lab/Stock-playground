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

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEEP_GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
)


def _gemini_generate_url(model: str, api_key: str) -> str:
    """Build Gemini Developer API generateContent URL (supports both AIza* and AQ.* keys)."""
    del api_key
    base = os.getenv(
        "GEMINI_API_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/models",
    ).strip().rstrip("/")
    return f"{base}/{model}:generateContent"


def resolve_gemini_model(*, deep_analysis: bool = False) -> str:
    """Resolve the active Gemini model (defaults to latest 2026 Flash / Pro tiers)."""
    if deep_analysis:
        return os.getenv("GEMINI_DEEP_MODEL", DEEP_GEMINI_MODEL).strip() or DEEP_GEMINI_MODEL
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def _candidate_gemini_models(primary_model: str) -> list[str]:
    candidates = [primary_model]
    for fallback in GEMINI_FALLBACK_MODELS:
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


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
    primary_model = resolve_gemini_model()

    if not api_key:
        return False, "AI is enabled but GEMINI_API_KEY is not configured"

    prompt = (
        "You are a conservative filter for a US stock trading signal, not a financial adviser. "
        "Reply with exactly one word: APPROVE or REJECT. "
        "Reject if any required information is missing or uncertain. "
        f"Signal action={action}; symbol={symbol}; current price={price or 'unknown'}."
    )

    last_exc: Exception | None = None
    cand_models = _candidate_gemini_models(primary_model)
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
    deep_analysis: bool = False,
) -> AIDecision:
    """Ask Gemini (with TradingAgents 3-role consensus & automatic model fallback) or Quant-ML."""
    model = resolve_gemini_model(deep_analysis=deep_analysis)
    if not force and not is_ai_enabled():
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
        if quant_decision is not None:
            return quant_decision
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

    candidate_models = _candidate_gemini_models(model)
    try:
        used_model = model
        response = None
        async with httpx.AsyncClient(timeout=18.0) as client:
            for idx, cand_model in enumerate(candidate_models):
                used_model = cand_model
                url = _gemini_generate_url(cand_model, api_key)
                gen_cfg: dict[str, Any] = {
                    "temperature": 0.1,
                    "maxOutputTokens": 768,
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
            return AIDecision(False, 0, "Gemini 응답 없음", used_model)
        response.raise_for_status()
        candidates = response.json().get("candidates", [])
        if not candidates:
            return AIDecision(False, 0, "Gemini 응답 후보 없음", used_model)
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
            return AIDecision(False, 0, "Gemini 판단 형식 오류(안전 거절)", used_model)
        approved = decision_str == "APPROVE" and score_val >= min_score
        if decision_str == "APPROVE" and score_val < min_score:
            reason_str = f"점수 미달({score_val}<{min_score}): {reason_str}"
        agent_consensus = _parse_agent_consensus(parsed.get("agents"))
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
                "decision": "APPROVE" if approved else "REJECT",
                "score": score_val,
                "summary": reason_str,
            }
        )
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
