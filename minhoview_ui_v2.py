"""Read-only presentation helpers for MinhoView V2.

No broker, order, scheduler, training, or database writes are performed here.
Report unavailable observations as unknown; do not treat a market session as
evidence of bot health. Keep position, candidate, review and completed-trade
counts distinct.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")
MARKET_NAMES = {"KRX": "한국주식", "US": "미국주식", "UPBIT": "코인"}


def display_count(value):
    if isinstance(value, bool) or value is None:
        return "미확인"
    try:
        count = int(value)
        return f"{count:,}" if count >= 0 and float(value) == count else "미확인"
    except (ValueError, TypeError, OverflowError):
        return "미확인"


def format_time(value):
    if not value:
        return "미확인"
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(value, tz=timezone.utc)
        elif isinstance(value, str):
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        else:
            return "미확인"
        if dt.tzinfo is None:
            return dt.strftime("%m/%d %H:%M:%S") + " (시간대 미표시)"
        return dt.astimezone(KST).strftime("%m/%d %H:%M:%S KST")
    except (ValueError, TypeError, OverflowError, OSError):
        return "미확인"


def scan_snapshot(market, account):
    if not isinstance(account, dict):
        return {"checked": "미확인", "scanned_at": "미확인", "scanned": "미확인", "bars": "미확인", "intraday": "미확인", "stage": "미확인",
                "eligible": "미확인", "note": "계좌 기록 조회 실패", "state": "조회 오류"}
    book = account.get("session") or {}
    if not isinstance(book, dict):
        book = {}
    selection = book.get("selection") or {}
    if not isinstance(selection, dict):
        selection = {}
    # Stage definitions differ by market; keep source-specific names.
    if market == "KRX":
        scanned, bars, eligible = selection.get("total"), selection.get("with_bars"), selection.get("eligible")
        stage = "장세 조건 통과"
        intraday = len(book["tape"]) if isinstance(book.get("tape"),dict) else None
    elif market == "US":
        scanned, bars, eligible = book.get("total"), book.get("frames"), book.get("technical")
        stage = "기술 조건 통과"
        intraday = book.get("stream_bars")
    else:
        fs = book.get("funnel_stages") if isinstance(book.get("funnel_stages"), dict) else {}
        scanned = book.get("total") if book.get("total") is not None else fs.get("krw_total")
        bars = book.get("frames") if book.get("frames") is not None else fs.get("liquidity_passed")
        eligible = book.get("candidates") if book.get("candidates") is not None else fs.get("quote_passed")
        stage = "현재가 확인 후보"
        intraday = book.get("intraday_checked") if book.get("intraday_checked") is not None else fs.get("intraday_changed")
    note = str(book.get("scan_note") or book.get("scan_state") or "상세 원인 기록 대기")
    state = "점검 기록 있음" if book.get("checked") else "점검 미확인"
    if display_count(eligible) == "0":
        state = "조건 통과 0"
    # No inference that an old check means a healthy current process.
    return {"checked": format_time(book.get("checked")), "scanned_at": format_time(book.get("last_scan")),
            "scanned": display_count(scanned), "bars": display_count(bars), "intraday": display_count(intraday),
            "stage": stage, "eligible": display_count(eligible),
            "note": note, "state": state}


def completed_metric(count, wins):
    if count is None or not count:
        return "미산정", "청산 완료 거래 없음"
    try:
        return f"{100 * wins / count:.1f}%", f"청산 기록 {count:,}건"
    except (ValueError, TypeError, ZeroDivisionError):
        return "미산정", "기록 확인 필요"


def valuation_label(quote_count, holding_count):
    if not holding_count or not quote_count:
        return "장부 기준"
    if quote_count < holding_count:
        return f"부분 시세 반영 {quote_count}/{holding_count}"
    return f"시세 반영 {quote_count}/{holding_count} (신선도 별도)"


def num_or_unknown(value, formatter):
    try:
        number = float(value)
        return formatter(number) if isfinite(number) else "미확인"
    except (TypeError, ValueError, OverflowError):
        return "미확인"


def render_operations(st, accounts):
    st.subheader("봇 상태 · 마지막 기록")
    st.caption("시장 개장 여부와 봇 동작 여부는 다릅니다. 아래는 장부에 기록된 마지막 점검이며 운영 로그 확인이 필요한 경우도 있습니다.")
    rows = []
    for market in MARKET_NAMES:
        a = accounts.get(market)
        info = scan_snapshot(market, a)
        rows.append({"시장": MARKET_NAMES[market], "기록 상태": info["state"],
                     "마지막 점검": info["checked"], "마지막 후보 검색": info["scanned_at"],
                     "검색 대상": info["scanned"], "확정봉": info["bars"], "장중 시세 기록": info["intraday"],
                     "최근 단계": f"{info['stage']} {info['eligible']}",
                     "최근 사유": info["note"]})
    st.dataframe(rows, hide_index=True, width="stretch")
    upbit_book = (accounts.get("UPBIT") or {}).get("session") or {}
    upbit_funnel = upbit_book.get("funnel_stages") if isinstance(upbit_book, dict) else None
    if isinstance(upbit_funnel, dict) and upbit_funnel.get("krw_total") is not None:
        from upbit_universe import build_funnel_stage_rows
        with st.expander("코인 단계별 스캔 퍼널 · 탈락 원인 상세", expanded=False):
            st.caption(
                f"기준일 {upbit_funnel.get('day', '—')} (확정봉 {upbit_funnel.get('candle_date', '—')}) · "
                f"일봉 캐시 적중 {upbit_funnel.get('cache_hits', 0)}건 / 신규 조회 {upbit_funnel.get('cache_misses', 0)}건 · "
                f"장중 유의미 변동 감지 {upbit_funnel.get('intraday_changed', 0)}종목"
            )
            st.dataframe(build_funnel_stage_rows(upbit_funnel), hide_index=True, width="stretch")


def coin_quota_reason(quota):
    """Mirror the existing preflight only for display. No quota purchase or mutation."""
    cap = (quota.get("caps") or {}).get("UPBIT")
    counts = quota.get("daily_by_source")
    if not isinstance(cap, int) or not isinstance(counts, dict) or cap < 2:
        return "코인 세부 한도 미확인"
    values = {k:v for k,v in counts.items() if k.startswith("UPBIT_")}
    if any(type(v) is not int or v < 0 for v in values.values()):
        return "코인 사용량 미확인"
    reserve = max(1, cap // 5)
    sell = sum(v for k,v in values.items() if "_EXIT" in k)
    review = sum(v for k,v in values.items() if "REVIEW" in k and "_EXIT" not in k)
    used = sum(values.values()) - sell
    available = max(0, cap - reserve - used)
    if used >= cap - reserve:
        reason = "신규 진입 배정 소진"
    elif used + sell >= cap:
        reason = "시장 한도 도달"
    elif quota.get("daily_remaining") == 0:
        reason = "전체 일일 한도 도달"
    elif quota.get("rpm_limit") and quota.get("rpm_used", 0) >= quota["rpm_limit"]:
        reason = "분당 한도 대기"
    else:
        reason = "배정 잔여 (시세·개별 재심사 조건 별도)"
    return (f"코인 Astra · {reason} · 비매도 {used}/{cap-reserve}회(복기 {review}회 포함) · "
            f"매도 보호 {reserve}회 · 매도 사용 {sell}회 · 신규 배정 잔여 {available}회")


def render_quota_overview(st, quota):
    used = quota.get("daily_used")
    limit = quota.get("daily_limit")
    if isinstance(used, (int, float)) and isinstance(limit, (int, float)) and limit > 0:
        st.caption(f"Astra 호출 {used:g}/{limit:g}회 ({100 * used / limit:.0f}%) · 다음 한도 갱신 {quota.get('next_reset_kst','미확인')}")
        st.progress(min(1.0, max(0.0, used / limit)))
    else:
        st.caption("Astra 호출량 미확인")
    st.caption(coin_quota_reason(quota))
    counts = quota.get("counts") or {}
    st.caption(" · ".join(f"{label} {display_count(counts.get(code))}회" for code, label in
                         {**MARKET_NAMES, "UI": "수동 분석"}.items()) +
               " · 호출 횟수는 체결·학습 표본 수와 다릅니다.")


def review_counts(db_path, market):
    """Never open a write-capable connection; one vote can have multiple horizons."""
    path = Path(db_path)
    if not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)) as conn:
            vote_counts = dict(conn.execute(
                "SELECT result, count(*) FROM votes WHERE market=? AND action!='LEGACY' GROUP BY result",
                (market,),
            ))
            mature = conn.execute(
                """SELECT count(DISTINCT v.id) FROM votes v JOIN outcomes o ON o.vote=v.id
                   WHERE v.market=? AND v.action!='LEGACY' AND v.result IN ('approve','reject')
                   AND o.net IS NOT NULL""", (market,),
            ).fetchone()[0]
            eligible = vote_counts.get("approve",0) + vote_counts.get("reject",0)
            return {"approved": vote_counts.get("approve",0), "rejected": vote_counts.get("reject",0),
                    "unavailable": vote_counts.get("unavailable",0), "no_fill": vote_counts.get("no_fill",0),
                    "result_available": mature, "eligible": eligible}
    except (OSError, sqlite3.Error):
        return None


def holding_details(holdings, quotes, equity):
    """Show position names and indicative weight, without any new quote request."""
    result = []
    for ticker, pos in sorted(holdings.items(), key=lambda kv: str(kv[0])):
        if not isinstance(pos, dict):
            pos = {}
        name = str(pos.get("name") or pos.get("stock_name") or ticker)
        quote = quotes.get(ticker)
        try:
            price = float(getattr(quote, "price", 0) or 0)
            if not isfinite(price) or price <= 0:
                price = float(pos.get("current_price") or pos.get("buy_price") or 0)
            qty = float(pos.get("shares") or 0)
            amount = price * qty
            weight = amount / float(equity) * 100 if float(equity) > 0 and isfinite(amount) and price > 0 and qty > 0 else None
            if weight is not None and not isfinite(weight):
                weight = None
        except (TypeError, ValueError, OverflowError):
            weight = None
        result.append({"ticker": str(ticker), "name": name, "weight_pct": weight})
    return result
