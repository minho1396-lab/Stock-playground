"""Minhoview's paper performance, review budgets and account-scoped audit views."""
from html import escape
from urllib.parse import quote
import os
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

from astra_research import TASKS
from strategy_feedback import outcome_context
from minhoview_ui_v2 import review_counts,num_or_unknown

MARKETS = {"KRX":"한국주식", "US":"미국주식", "UPBIT":"코인", "UI":"검색·수동"}
ACCENTS = {"KRX":"#6ae1ff", "US":"#ae9bff", "UPBIT":"#44e9bc", "UI":"#ffd491"}


# The icons are decorative. Streamlit retains real keyboard-accessible tab buttons.
NAV = {
    "통합 홈": "M3 4h7v8H3z M14 4h7v5h-7z M3 16h7v4H3z M14 13h7v7h-7z",
    "봇 관리": "M2 5l5 14 5-14 5 14 5-14M2 12h20",
    "학습센터": "M10 3c1 7 2 9 9 10-7 1-8 2-9 9-1-7-2-9-9-10 7-1 8-2 9-10",
    "시장분석": "M17.4 10.3a7.2 7.2 0 1 1-14.4 0 7.2 7.2 0 1 1 14.4 0M16 16l5 5",
}


def navigation_css():
    # Group-level navigation is compact. Existing nested tabs remain native.
    return """
    .stApp [data-testid="stTabs"] [role="tablist"] {gap:6px;border-radius:10px}
    .stApp button[role="tab"] {min-height:44px}
    .stApp button[role="tab"]:focus-visible {outline:2px solid #79d8ff;outline-offset:2px}
    """


def styles(st):
    st.markdown("<style>" + navigation_css() + "</style>", unsafe_allow_html=True)
    st.markdown("""<style>
    .stApp[data-testid="stApp"]{background:radial-gradient(ellipse at 68% -40%,#162943 1%,transparent 65%),#060a11!important}
    .stApp .eldo-bar,.stApp [data-testid="stVerticalBlockBorderWrapper"],.stApp [data-testid="stMetric"]{
      border-color:#26374d!important;background:linear-gradient(135deg,#142032d9,#0a101cf2)!important;
      box-shadow:inset 0 1px 0 #ffffff0c,0 15px 28px #0002;border-radius:16px}
    .stApp .eldo-bar{padding:14px 20px!important;margin:0 0 6px!important}
    .stApp [data-baseweb="tab-list"]{background:#0a111d!important;border:1px solid #263449!important;
      border-radius:16px!important;gap:5px!important;padding:6px!important;overflow-x:auto}
    .stApp button[data-baseweb="tab"]{border-radius:10px!important;padding:0 15px!important}
    .stApp button[data-baseweb="tab"][aria-selected="true"],.stApp [data-testid="stBaseButton-primary"]{
      background:linear-gradient(120deg,#225377,#413876)!important;box-shadow:inset 0 1px 1px #a4efff66,0 4px 10px #0005!important;
      border:1px solid #7acfff66!important;color:white!important}
    .stApp button[data-baseweb="tab"][aria-selected="true"] p,.stApp .eldo-brand-text,.stApp .section-kicker{color:#a2edff!important}
    .mv-sheet{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;perspective:1050px;margin:5px 0 12px}
    .mv-card,.mv-deck,.mv-step{position:relative;isolation:isolate;overflow:hidden;padding:22px;border-radius:21px;
      background:linear-gradient(134deg,#17273d 0%,#0f1929 46%,#0c1220 100%);color:#edf6ff;
      border:1px solid #304159;box-shadow:inset 0 1px 0 #dcf5ff27,inset 0 -4px 8px #060a1455,0 12px 18px -12px #000a;
      font-variant-numeric:tabular-nums;transition:transform .24s,box-shadow .24s}
    .mv-card:after,.mv-step:after{content:'';position:absolute;right:-46px;top:-64px;width:186px;height:186px;
      background:radial-gradient(circle at 35% 34%,#ffffff9c,transparent 5%,var(--tone) 16%,transparent 65%);
      opacity:.17;z-index:-1;border-radius:100%;box-shadow:0 0 0 12px #96dcff18,0 0 0 30px #96dcff12}
    .mv-card:before{content:'';position:absolute;left:24px;top:0;width:64px;height:3px;
       background:var(--tone);box-shadow:0 1px 16px var(--tone)}
    .mv-top,.mv-line{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
    .mv-top{font-weight:700;font-size:17px;letter-spacing:-.02em}
    .mv-id{font:600 11px ui-monospace,monospace;letter-spacing:.12em;color:var(--tone)}
    .mv-line,.mv-small{color:#b5c5db;font-size:13px;line-height:1.7}
    .mv-line b{color:#e5f0ff;font-weight:600}
    .mv-holdings{display:grid;gap:4px;margin:5px 0 7px}
    .mv-holding{display:flex;justify-content:space-between;gap:7px;align-items:center;
      border:1px solid #35455a;border-radius:6px;padding:4px 7px;font-size:12px;line-height:1.4}
    .mv-holding span{overflow-wrap:anywhere;min-width:0}.mv-holding small{opacity:.7}
    .mv-holding b{white-space:nowrap;color:#a9bddd}
    .mv-return{font:650 clamp(25px,3.1vw,42px)/1.12 system-ui;letter-spacing:-.035em;margin:4px 0 8px}
    .mv-plot{height:34px;width:100%;margin:0 0 12px;display:block}
    .mv-deck{display:grid;align-items:center;grid-template-columns:auto 1fr minmax(280px,1.2fr);gap:26px;
       margin:4px 0 18px;background:radial-gradient(ellipse at 10% 10%,#193451 0%,transparent 53%),#0e1828}
    .mv-dial{width:110px;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;
       background:conic-gradient(#79e7ff,#9e9cff var(--fill),#2a3a52 var(--fill));transform:rotateX(14deg);
       box-shadow:0 5px 0 #192842,0 9px 0 #080e19,0 13px 18px #0007,inset 0 1px 2px #ffffff83}
    .mv-dial>div{display:grid;place-items:center;width:83%;height:83%;background:#0c1727;border-radius:50%;
      box-shadow:inset 1px 5px 9px #02040aaa;font:700 24px system-ui;color:#dbfaff}
    .mv-track{display:block;height:6px;border-radius:9px;background:#030b1699;box-shadow:inset 0 1px 3px #0008;margin:6px 0}
    .mv-track i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#4e6096,var(--tone));box-shadow:0 0 9px #afe5ff33}
    .mv-blocks{display:grid;grid-template-columns:1fr 1fr;gap:10px 24px}
    .mv-step .mv-top{margin:9px 0 6px}
    @media(hover:hover) and (prefers-reduced-motion:no-preference){.mv-card:hover,.mv-step:hover{
      transform:translateY(-4px) rotateX(2deg);box-shadow:0 10px 30px #0006,inset 0 1px 0 var(--tone)}}
    @media(max-width:880px){.mv-sheet{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.mv-card,.mv-step,.mv-deck{padding:12px}
      .mv-card .mv-line{font-size:12px!important}
      .mv-card .mv-plot{display:none}
      .mv-deck{grid-template-columns:auto 1fr;gap:18px}.mv-blocks{grid-column:1/-1}.mv-dial{width:84px}
      .mv-card .mv-top{font-size:15px}.mv-return{margin:0 0 4px}.mv-plot{height:25px;margin:0 0 6px}}
    @media(max-width:560px){.mv-sheet{grid-template-columns:1fr;gap:8px}
      .mv-card{padding:11px}.mv-card .mv-top{font-size:14px}.mv-card .mv-return{font-size:25px}
      .mv-card .mv-line{line-height:1.35!important}.mv-deck{grid-template-columns:1fr}}
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p{font-size:16px;line-height:1.6}
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
    [data-testid="stWidgetLabel"] p,.mv-small,.mv-line,.mv-card .mv-label{
      font-size:14px!important;color:#CBD6E5!important;line-height:1.6}
    .eldo-bar .sess-pill{font-size:14px!important;font-weight:650;white-space:nowrap;padding:6px 11px}
    .eldo-bar .mv-demo{background:#142943!important;color:#BADAFF!important;border-color:#4378A9!important}
    .eldo-bar .mv-live{background:#441D27!important;color:#FFC0CD!important;border-color:#D65F79!important}
    .eldo-bar .mv-open{background:#0D322C!important;color:#8BF0CD!important;border-color:#307B6A!important}
    .eldo-bar .mv-closed{background:#242B39!important;color:#D3DCEB!important;border-color:#495970!important}
    @media(max-width:740px){.eldo-bar{flex-wrap:wrap!important;height:auto!important}
       .eldo-bar .sess-pill{font-size:13px!important;padding:5px 8px}}
    </style>""",unsafe_allow_html=True)


def _spark(history,tone):
    vals = [float(r["return_pct"]) for r in history[-45:] if r.get("return_pct") is not None]
    if len(vals)<2:
        return '<div class="mv-small" style="padding:0 0 10px">일별 수익률 기록 수집 중</div>'
    floor, span = min(vals),max(vals)-min(vals)
    pts = " ".join(f"{i*300/(len(vals)-1):.2f},{30-26*(v-floor)/span if span else 17:.2f}" for i,v in enumerate(vals))
    return (f'<svg class="mv-plot" role="img" aria-label="최근 {len(vals)}일 누적 수익률 추이" viewBox="0 0 300 34" preserveAspectRatio="none">'
            f'<polygon points="0,34 {pts} 300,34" fill="{tone}" opacity=".09"/>'
            f'<polyline points="{pts}" stroke="{tone}" fill="none" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>')


def portfolio(st, summaries, accounts):
    cards = []
    for code,s in summaries.items():
        tone = ACCENTS[code]
        if not s["ok"] or accounts[code] is None:
            cards.append(f'<div class="mv-card">{MARKETS[code]} · 계좌 데이터 확인 필요</div>')
            continue
        pct = s["return_pct"]
        color = "#54e7be" if pct>0 else "#ff8898" if pct<0 else "#dceafe"
        money = lambda v: f"${v:,.2f}" if code=="US" else f"₩{v:,.0f}"
        stamp = str(s["last_updated"])
        if len(stamp)==8 and stamp.isdigit():
            stamp = f"{stamp[:4]}.{stamp[4:6]}.{stamp[6:]}"
        mode = s.get("valuation_state", "시세 반영" if s["is_live"] else "장부 기준")
        closed = outcome_context(code,accounts[code])["closed"]
        review = review_counts(Path(__file__).resolve().parent/"data"/"swing_lab"/"paper.sqlite3", code)
        progress = f"{closed} / 10"
        shadow_text = ("미확인" if review is None else f"{review['result_available']} / {review['eligible']}")
        holding_rows = s.get("holding_details", [])
        holdings_html = "".join(
            f'<div class="mv-holding"><span>{escape(row["name"])}'
            + (f' <small>{escape(row["ticker"])}</small>' if row["name"] != row["ticker"] else "")
            + f'</span><b>{num_or_unknown(row["weight_pct"],lambda n:f"{n:.1f}%")}</b></div>'
            for row in holding_rows
        ) or '<div class="mv-small">보유 종목 없음</div>'
        cards.append(f"""<div class="mv-card" style="--tone:{tone}">
        <div class="mv-top">{MARKETS[code]}<span class="mv-id">{code} / PAPER</span></div>
        <div class="mv-small" style="margin-top:16px">누적 수익률</div>
        <div class="mv-return" style="color:{color}">{pct:+.2f}%</div>
        {_spark(accounts[code].get("history",[]),tone)}
        <div class="mv-line">평가 손익<b style="color:{color}">{money(s["pnl"])}</b></div>
        <div class="mv-line">평가 자산<b>{money(s["equity"])}</b></div>
        <div class="mv-line" style="margin-top:8px"><b>보유 종목</b><span>{s["holdings_count"]}종목</span></div>
        <div class="mv-holdings">{holdings_html}</div>
        <div class="mv-small">{escape(stamp)} · {escape(mode)} · 비중은 평가자산 기준</div>
        <div class="mv-line">Astra 청산 경험<b>{progress}</b></div>
        <div class="mv-line">가상 복기 결과 있음 / 심사<b>{shadow_text}</b></div></div>""")
    st.markdown('<div class="mv-sheet">'+''.join(cards)+'</div>',unsafe_allow_html=True)
    st.caption("Astra 청산 경험: 성과를 참고하는 최소 10건 기준 · 가상 복기: 결과가 하나 이상 확인된 승인·보류 판단 수 / 전체 승인·보류 판단 수 · 모의 체결이 아닙니다.")
    from swing_lab import WEIGHT as weights
    if all(accounts[k] is not None and summaries[k]["ok"] for k in weights):
        dates = {accounts[k].get("start_date") for k in weights}
        if len(dates)==1 and None not in dates:
            weighted = sum(summaries[k]["return_pct"]*v for k,v in weights.items())
            st.caption(f"가중 모의 수익률 {weighted:+.2f}%　·　한국 40% / 미국 50% / 코인 10%　·　{next(iter(dates))} 시작, 환율 변동 제외")


def quota(st,q):
    from ai_decider import _allocation
    today = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    history = q.get("kst_history",{})
    calls = history.get(today,{})
    _,kst = _allocation(q["daily_limit"],calls)
    st.subheader(f"한국 시간 오늘 · {today}  ·  {sum(calls.values())}회")
    st.caption("　 ·  ".join(f"{label} {kst[k]}회" for k,label in MARKETS.items())+"　 ·  장중 시세 확인은 API 호출에서 제외")
    bars = []
    for k,label in MARKETS.items():
        used,cap = q["counts"][k],q["caps"][k]
        bars.append(f'<div style="--tone:{ACCENTS[k]}"><div class="mv-line">{label}<b>{used} / {cap}</b></div>'
                    f'<span class="mv-track"><i style="width:{min(100,used*100/max(1,cap)):.2f}%"></i></span></div>')
    pct = min(100,100*q["daily_used"]/max(1,q["daily_limit"]))
    st.markdown(f"""<div class="mv-deck"><div class="mv-dial" style="--fill:{pct:.2f}%"><div>{pct:.0f}%</div></div>
    <div><div class="mv-id" style="--tone:#89dcff">ASTRA / DAILY API</div>
    <div class="mv-top" style="margin:7px 0 2px">현재 한도 사용 {q["daily_used"]} / {q["daily_limit"]}회 · 잔여 {q["daily_remaining"]}회</div>
    <div class="mv-small">미국 서부 자정 기준 · {escape(q["next_reset_kst"])} 한도 갱신<br>최근 1분 {q["rpm_used"]} / {q["rpm_limit"]}회</div></div>
    <div class="mv-blocks">{''.join(bars)}</div></div>""",unsafe_allow_html=True)
    st.caption(f"현재 한도 기준 API 추정 비용 · ${q.get('daily_cost_usd',0):.4f} / ${q.get('daily_cost_budget_usd',1):.2f} · 예약분 포함 · 비용 또는 횟수 한도 중 먼저 도달하면 보류")
    st.caption("봇 심사 배분　한국 40%　미국 50%　코인 10%　·　검색·수동은 별도 배정　·　각 시장 한도의 일부는 매도 검토용입니다.")
    if history:
        with st.expander("Astra 호출 이력 · 한국 시간"):
            records = []
            for day,sources in sorted(history.items(),reverse=True):
                _,used = _allocation(q["daily_limit"],sources)
                records.append({"날짜":day,"합계":sum(sources.values()),
                    **{label:used[k] for k,label in MARKETS.items()}})
            st.dataframe(pd.DataFrame(records),hide_index=True,width="stretch")
            st.caption("앱에서 호출을 배정한 횟수입니다. 거래 심사와 복기를 포함합니다.")
    if not os.getenv("OPENAI_API_KEY","").strip():
        st.warning("Astra 키 미설정 · 신규 매수 및 재량 매도 보류")
    if any(q["counts"][k]>q["caps"][k] for k in MARKETS):
        st.caption("배분 변경 전 사용분도 포함됩니다. 배정량을 넘긴 시장은 초기화 때까지 추가 호출을 보류합니다.")


_STATUS_LABELS = {
    "approve": "승인",
    "reject": "보류",
    "no_fill": "미체결",
    "limit": "한도 대기",
    "invalid": "데이터 보류",
    "unavailable": "연결 대기",
    "uncalled": "미호출",
    "error": "통신 오류",
    "skipped": "심사 생략",
}
_GEMINI_LABELS = {
    "ok": "참여",
    "limit": "한도 대기",
    "TimeoutError": "시간 초과",
    "uncalled": "미호출",
    "unavailable": "미설정",
    "empty": "빈 응답",
}


def _resolve_decision_status(record):
    model = record.get("gpt_shadow") or {}
    raw_st = str(record.get("final_status") or "").strip()
    if raw_st in _STATUS_LABELS:
        return raw_st, _STATUS_LABELS[raw_st]
    g_st = str(model.get("status") or "").strip()
    if g_st in ("limit", "invalid", "unavailable", "error", "uncalled"):
        return g_st, _STATUS_LABELS[g_st]
    reason_txt = str(record.get("reason") or record.get("ai_reason") or "")
    if "미체결" in reason_txt:
        return "no_fill", "미체결"
    if record.get("approved") is True:
        return "approve", "승인"
    if record.get("approved") is False:
        return "reject", "보류"
    if model.get("approved") is True:
        return "approve", "승인"
    if model.get("approved") is False:
        return "reject", "보류"
    return "unknown", "미확인"


def _fmt_num(val):
    if val is None or isinstance(val, bool):
        return "미확인"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "미확인"
    if not (num == num):
        return "미확인"
    if abs(num) >= 1000:
        return f"{num:,.0f}"
    return f"{num:,.4f}".rstrip("0").rstrip(".")


def _merge_holding_and_decision(position, decisions):
    """Merge a holding record with its matching BUY decision to avoid duplicate display."""
    merged = dict(position)
    dec_id = position.get("decision_id")
    learn_id = position.get("learning_id")
    ticker = position.get("ticker")
    buy_date = str(position.get("buy_date") or "")
    matched = None
    matched_idx = None
    for idx in range(len(decisions) - 1, -1, -1):
        d = decisions[idx]
        if d.get("ticker") != ticker or d.get("action") == "SELL":
            continue
        if dec_id and d.get("decision_id") == dec_id:
            matched, matched_idx = d, idx
            break
        if learn_id and d.get("learning_id") == learn_id:
            matched, matched_idx = d, idx
            break
        if matched is None and d.get("approved") and (not buy_date or str(d.get("lab_day") or "") <= buy_date):
            matched, matched_idx = d, idx
    if matched:
        for k in (
            "decision_id",
            "timestamp",
            "approved",
            "final_status",
            "reason",
            "decision_price",
            "entry_price",
            "planned_rr",
            "local_quant",
            "gemini_advisory",
            "gpt_shadow",
            "input_snapshot",
            "tv_score",
            "tv_tags",
            "ml_win_prob",
            "outcomes",
        ):
            if not merged.get(k) and matched.get(k) is not None:
                merged[k] = matched[k]
    return merged, matched_idx


def decision_details(st, record):
    """Concise 4-part summary: reason, risk/planned R:R, 3-model opinions, and trace link."""
    model = record.get("gpt_shadow") or {}
    advice = record.get("gemini_advisory") or {}
    local_q = record.get("local_quant") or {}
    st_code, st_label = _resolve_decision_status(record)

    reason_main = record.get("reason") or record.get("ai_reason") or model.get("reason") or "미기록"
    ts_raw = record.get("timestamp") or record.get("buy_date") or "미확인"
    ref_price = record.get("decision_price") or record.get("entry_price") or record.get("buy_price")
    buy_price = record.get("buy_price")
    stop, target = record.get("stop_price"), record.get("target_price")
    rr_ratio_str = None
    stop_pct_txt = ""
    target_pct_txt = ""
    if all(isinstance(v, (int, float)) for v in (ref_price, stop, target)) and 0 < stop < ref_price < target:
        rr_ratio_str = f"{(target - ref_price) / (ref_price - stop):.2f}배"
        stop_pct_txt = f" ({(stop / ref_price - 1) * 100:.1f}%)"
        target_pct_txt = f" ({(target / ref_price - 1) * 100:+.1f}%)"
    elif isinstance(record.get("planned_rr"), (int, float)):
        rr_ratio_str = f"{float(record['planned_rr']):.2f}배"

    # Plain-text fallback for minimal stubs / CLI callers (preserves test_mv2 contract)
    if not (hasattr(st, "columns") and hasattr(st, "markdown")):
        def show(label, value):
            st.text(f"{label}  {value if value is not None and value != '' else '미기록'}")

        def verdict(value):
            return {True: "승인", False: "보류"}.get(value)

        show("최종판정", "미체결" if st_code == "no_fill" else (st_label if st_code != "unknown" else verdict(record.get("approved"))))
        show("최종 근거", record.get("reason") or record.get("ai_reason"))
        show("Astra 자체 판정", verdict(model.get("approved")))
        show("Astra 점수", model.get("score"))
        show("Astra 이유", model.get("reason"))
        show("기록 기준 손익비", rr_ratio_str)
        show("Gemini 상태", advice.get("status") or model.get("gemini_status"))
        show("Gemini 저장 자문", advice.get("note") or advice.get("reason"))
        show("로컬 퀀트 점수", local_q.get("score"))
        show("로컬 퀀트 요약", local_q.get("summary") or local_q.get("reason"))
        return

    # 1) Core verdict & reason
    st.markdown(f"**최종 판정: `{st_label}`** · {reason_main}")

    # 2) Risk & planned R:R
    rr_txt = rr_ratio_str or "미확인"
    price_line = f"기준가 {_fmt_num(ref_price)}"
    if buy_price is not None and buy_price != ref_price:
        price_line += f" (체결가 {_fmt_num(buy_price)})"
    st.caption(
        f"위험 관리 · {price_line} · 손절 {_fmt_num(stop)}{stop_pct_txt} · "
        f"목표 {_fmt_num(target)}{target_pct_txt} · 계획 손익비 **{rr_txt}**"
    )

    # 3) 3-Model Opinions side-by-side (Local Quant / Gemini / Astra)
    c_loc, c_gem, c_ast = st.columns(3)
    with c_loc:
        loc_score = local_q.get("score")
        tv_sc = record.get("tv_score") if record.get("tv_score") is not None else local_q.get("tv_score")
        ml_p = record.get("ml_win_prob") if record.get("ml_win_prob") is not None else local_q.get("ml_win_prob_pct")
        loc_parts = []
        if loc_score is not None:
            loc_parts.append(f"퀀트 {loc_score}점")
        if tv_sc is not None:
            loc_parts.append(f"기술 {tv_sc}점")
        if ml_p is not None:
            loc_parts.append(f"ML {float(ml_p):.1f}%")
        loc_header = " · ".join(loc_parts) if loc_parts else ("미호출" if local_q.get("status") == "uncalled" else "과거 미기록")
        loc_body = local_q.get("summary") or local_q.get("reason") or record.get("tv_tags") or "저장된 로컬 근거 없음"
        st.markdown(f"**로컬 퀀트** ({loc_header})")
        st.caption(str(loc_body)[:180])

    with c_gem:
        g_raw = advice.get("status") or model.get("gemini_status") or "uncalled"
        g_label = _GEMINI_LABELS.get(g_raw, str(g_raw))
        g_body = advice.get("note") or advice.get("reason") or ("과거 자문 미기록" if g_raw in ("uncalled", "unavailable") else "응답 본문 없음")
        st.markdown(f"**Gemini 자문** ({g_label})")
        st.caption(str(g_body)[:180])

    with c_ast:
        a_st = str(model.get("status") or st_code)
        a_score = model.get("score") if a_st == "ok" else None
        a_head = f"{a_score}점" if a_score is not None else _STATUS_LABELS.get(a_st, "미산정")
        a_body = model.get("reason") or reason_main
        st.markdown(f"**Astra 최종** ({a_head})")
        st.caption(str(a_body)[:180])

    # 4) Compact traceability & outcome footnote
    meta_bits = [f"시각 {str(ts_raw)[:19].replace('T', ' ')}"]
    if record.get("decision_id"):
        meta_bits.append(f"ID `{record['decision_id']}`")
    if record.get("learning_id"):
        meta_bits.append(f"추적 `{record['learning_id']}`")
    if model.get("latency_ms"):
        meta_bits.append(f"Astra {float(model['latency_ms'])/1000:.1f}초")
    outcomes = record.get("outcomes") or []
    mature = [f"{o['horizon']}일 {o['net']:+.2f}%" for o in outcomes if o.get("available_at") and o.get("net") is not None]
    if mature:
        meta_bits.append("사후복기 " + " / ".join(mature))
    st.caption(" · ".join(meta_bits))


def holding_reviews(st, account):
    """Render one deduplicated decision card per holding (merging holding + matching BUY decision)."""
    holdings = account.get("holdings") or {}
    if not holdings:
        return
    decisions = account.get("ai_decisions") or []
    for ticker, position in holdings.items():
        merged, matched_idx = _merge_holding_and_decision(position, decisions)
        with st.expander(f"{merged.get('name') or ticker} ({ticker}) · 진입 근거 및 모델 의견"):
            if merged.get("gpt_shadow") or merged.get("local_quant") or merged.get("gemini_advisory") or merged.get("ai_reason") or merged.get("reason"):
                decision_details(st, merged)
            else:
                st.caption("보유분 연결 판단 근거 미기록")
            followups = [
                d for idx, d in enumerate(decisions)
                if d.get("ticker") == ticker and idx != matched_idx and d.get("action") == "SELL"
            ]
            if followups:
                st.divider()
                st.caption(f"보유 중 매도 재심사 이력 ({len(followups)}건)")
                for item in reversed(followups[-3:]):
                    decision_details(st, item)


def _merge_audit_records(market, account_decisions):
    """Combine live account ai_decisions with permanent SQLite votes, deduplicated."""
    from swing_lab import fetch_traceable_decisions

    db_rows = fetch_traceable_decisions(market, limit=200)
    merged: list[dict] = []
    seen_ids: set[str] = set()
    seen_sig: set[tuple] = set()

    def _add(rec):
        did = rec.get("decision_id")
        sig = (str(rec.get("timestamp") or "")[:19], str(rec.get("ticker") or ""), str(rec.get("action") or ""))
        if did and did in seen_ids:
            return
        if not did and sig in seen_sig:
            return
        if did:
            seen_ids.add(did)
        seen_sig.add(sig)
        merged.append(rec)

    # Prefer DB rows first (they carry outcomes & permanent history), then enrich with live JSON rows
    for r in db_rows:
        _add(r)
    for r in reversed(account_decisions or []):
        _add(r)
    return merged


def audit(st,accounts,signals=None, *, selected_market=None,show_ledger=True):
    st.subheader("통합 심사 이력 (로컬 퀀트 · Gemini · Astra)")
    market = selected_market or st.segmented_control("시장", ["KRX","US","UPBIT"],format_func=MARKETS.get,
                                  default="US",key="astra_orders_market",label_visibility="collapsed") or "US"
    a = accounts[market]
    if a is None:
        st.error("선택한 계좌의 기록을 열 수 없습니다.")
        return
    book = a.get("session") or {}
    chosen=book.get("selection",{})
    if market=="KRX":
        st.caption(f"보유 {len(a.get('holdings',{}))}종목 · 직전 검색 {chosen.get('total','—')}개 · 일봉 확보 {chosen.get('with_bars','—')}개 · 신규 검토 {chosen.get('eligible','—')}개")
    if book.get("checked"):
        checked = pd.Timestamp(book["checked"]).tz_convert("Asia/Seoul")
        latest = pd.Timestamp(book["last_scan"],unit="s",tz="UTC").tz_convert("Asia/Seoul") if book.get("last_scan") else None
        stamp = latest.strftime("%m/%d %H:%M:%S") if latest is not None else "대기"
        try:
            from session_watch import market_session_status
            sess_st = market_session_status(market)
            sess_tag = f" · 시장 상태 {sess_st['status_label']}"
        except Exception:
            sess_tag = ""
        st.caption(f"최근 점검 {checked:%m/%d %H:%M:%S} KST · 후보 검색 {stamp} KST · 보유 {len(a.get('holdings',{}))}종목{sess_tag}")
        if book.get("scan_note"):
            st.info(book["scan_note"])
        if market == "UPBIT" and isinstance(book.get("funnel_stages"), dict):
            from upbit_universe import build_funnel_stage_rows
            fs = book["funnel_stages"]
            with st.expander("업비트 단계별 탈락 원인 (원화 전체 → 체결)", expanded=False):
                st.caption(
                    f"확정봉 {fs.get('candle_date', '—')} · 일봉 캐시 적중 {fs.get('cache_hits', 0)} / 신규 조회 {fs.get('cache_misses', 0)} · "
                    f"장중 변화 감지 {fs.get('intraday_changed', 0)}종목"
                )
                st.dataframe(build_funnel_stage_rows(fs), hide_index=True, width="stretch")
    all_records = _merge_audit_records(market, a.get("ai_decisions", []))
    rows = []
    for d in all_records:
        g = d.get("gpt_shadow") or {}
        lq = d.get("local_quant") or {}
        adv = d.get("gemini_advisory") or {}
        ts = pd.to_datetime(d.get("timestamp"),errors="coerce")
        when = "—" if pd.isna(ts) else (ts.tz_convert("Asia/Seoul") if ts.tzinfo else ts).strftime("%Y-%m-%d %H:%M:%S")
        st_code, st_label = _resolve_decision_status(d)
        score_val = d.get("score") if st_code in ("approve", "reject", "no_fill") else None
        g_raw = adv.get("status") or g.get("gemini_status") or "uncalled"
        rows.append({
            "record": d,
            "시간 (KST)": when,
            "종목": d.get("name") or d.get("ticker") or d.get("symbol"),
            "방향": "매도" if d.get("action") == "SELL" else "매수",
            "최종판정": st_label,
            "Astra점수": score_val,
            "로컬점수": lq.get("score") if lq.get("score") is not None else d.get("tv_score"),
            "Gemini": _GEMINI_LABELS.get(g_raw, str(g_raw)),
            "판단 근거": d.get("reason", ""),
        })
    if rows:
        current = pd.DataFrame(rows).sort_values("시간 (KST)",ascending=False,kind="stable")
        st.caption(f"영구 SQLite 원장 + 최근 장부 통합 {len(current)}건 · 행을 선택하면 3개 모델별 상세 근거를 확인할 수 있습니다.")
        summary = current[["시간 (KST)","종목","방향","최종판정","Astra점수","로컬점수","Gemini"]]
        event = st.dataframe(summary,hide_index=True,width="stretch",row_height=38,
                             column_config={"시간 (KST)":st.column_config.TextColumn(width=175),
                                            "종목":st.column_config.TextColumn(width=150)},
                             key=f"astra_rows_{market}",on_select="rerun",selection_mode="single-row")
        chosen_rows = event.selection.rows
        if chosen_rows and chosen_rows[0] < len(current):
            row = current.iloc[chosen_rows[0]]
            with st.expander(f"{row['종목']} · {row['시간 (KST)']} · {row['최종판정']}",expanded=True):
                decision_details(st, row["record"])
    else:
        st.info(f"{MARKETS[market]} 심사 이력이 없습니다.")
    if show_ledger:
        with st.expander(f"{MARKETS[market]} 모의 체결 원장"):
            events = a.get("trade_logs",[])
            if events:
                st.dataframe(pd.DataFrame(events[::-1]).reindex(columns=["timestamp","name","side","fill_price","quantity","reason"])
                             .rename(columns=dict(timestamp="체결 시각",name="종목",side="구분",fill_price="체결가",quantity="수량",reason="사유")),
                             hide_index=True,width="stretch")
            else:
                st.caption("기록된 모의 체결이 없습니다.")


def research(st,accounts,q):
    st.subheader("Astra 판단과 학습")
    steps = [("01    LOCAL","기초 분석","확정 봉과 거래량을 점검하고 추세·손익비·모델 지표를 계산합니다."),
             ("02    GEMINI","위험 검토","Astra가 지정한 초점에 따라 반대 근거를 찾습니다. 자문이 지연되면 생략합니다."),
             ("03    GPT ASTRA","최종 결정","보조 분석과 청산 성과를 대조해 매수·재량 매도를 심사하고 다음 과제를 정합니다.")]
    st.markdown('<div class="mv-sheet">'+''.join(f'<div class="mv-step" style="--tone:{tone}"><span class="mv-id">{ident}</span><div class="mv-top">{title}</div><div class="mv-small">{body}</div></div>' for (ident,title,body),tone in zip(steps,ACCENTS.values()))+'</div>',unsafe_allow_html=True)
    st.caption("Astra가 응답하지 않으면 주문은 보류합니다. 보호 손절은 다음 시세 점검에서 별도로 처리합니다.")
    paper, model, review = st.tabs(["모의거래 경험", "과거 모델 검증", "가상 판단 복기"], key="mv_learning_views", on_change="rerun")
    with paper:
        if paper.open:
            st.caption("완전 청산된 Astra 승인 모의 포지션만 집계합니다. 아직 청산이 없으면 승률을 계산할 수 없습니다.")
            rows=[]
            for market,a in accounts.items():
                if a is None:
                    rows.append({"시장":MARKETS[market],"매수 과제":"미확인","매도 과제":"미확인","검색 과제":"미확인",
                                 "청산 표본":None,"승률(%)":"미산정","평균 순수익률(%)":"미산정"})
                    continue
                outcome=outcome_context(market,a)
                def task(action):
                    key = q["tasks"].get(f"{market}:{action}")
                    return TASKS.get(key,("손익비와 변동성 · 기본",))[0]
                rows.append({"시장":MARKETS[market],"매수 과제":task("BUY"),"매도 과제":task("SELL"),
                             "검색 과제":task("SCAN") if market!="UPBIT" else "—",
                             "청산 표본":outcome["closed"],"승률(%)":str(outcome.get("win_pct","미산정")),"평균 순수익률(%)":str(outcome.get("mean_net_pct","미산정"))})
            st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)
            st.caption("Astra가 승인한 완전 청산 포지션을 시장별로 묶습니다. 최근 100건 중 10건부터 수수료 반영 성과를 다음 판단에 제공합니다. 코인은 스윙 전환 이후 건만 사용합니다.")

    with model:
        if model.open:
            st.caption("과거 데이터 훈련·독립 검증 성과입니다. 실제 모의계좌 수익률과 다릅니다.")
            lab_details(st,accounts,mode="model")
    with review:
        if review.open:
            from gemini_review_ui import render
            render(st)
            st.caption("실제 주문을 만들지 않은 후보·승인·거절의 가상 사후평가입니다. 모의 체결과 분리해 해석하세요.")
            lab_details(st,accounts,mode="review")


def readiness(st,accounts):
    import swing_lab as lab
    with st.expander("실계좌 전환 준비도  ·  모의투자 전용"):
        from paper_handoff import readiness as connection_rows
        st.markdown("**주문 연결 점검**")
        st.dataframe(pd.DataFrame(connection_rows(accounts)),hide_index=True,width="stretch")
        st.caption("키 설정은 서버 환경변수의 유무만 표시합니다. 주문 권한과 체결은 별도 검증이 필요합니다.")
        st.caption("모의 보유 종목은 실계좌로 이관하지 않습니다. 실잔고·주문 가능 금액·미체결 대조 전 전환 보류.")
        st.caption("판정 기준은 시장별 완전 청산 100건 · 첫 거래 후 90일 · 승률 55% 이상 · 손익비율(PF) 1.3 이상 · 평균 순이익 양수 · 최대 낙폭 10% 이내 · 중복 매수 0건입니다.")
        cards = []
        for market,a in accounts.items():
            if not a:
                continue
            r = lab.readiness(market,a)
            state = lab.STYLES.get(a.get("session",{}).get("regime"),"관찰 중")
            line = lambda title,value: f'<div class="mv-line">{title}<b>{value}</b></div>'
            value = lambda k,suffix="": "—" if r[k] is None else f'{r[k]:,.2f}{suffix}'
            title = "모의 기준 충족" if r["paper_criteria"] else "검증 중"
            cards.append(f'<div class="mv-step" style="--tone:{ACCENTS[market]}"><div class="mv-top">{MARKETS[market]} · {title}</div>'
                +line("관찰 기간",f'{r["days"]} / 90일')+line("청산 완료",f'{r["n"]} / 100건')
                +line("순승률",value("win","%"))+line("총이익 / 총손실",value("pf"))
                +line("건당 순손익",value("mean"," USD" if market=="US" else " 원"))
                +line("최대 낙폭",value("dd","%"))+line("동일일 중복 매수",r["dup"])+line("시장 대응",state)+'</div>')
        st.markdown('<div class="mv-sheet">'+''.join(cards)+'</div>',unsafe_allow_html=True)
        st.caption("실계좌 체결 동기화 미검증 · 실주문 자동 전환 없음 · 수수료 반영 · 손실 표본이 없으면 PF 미산정 · 코인은 스윙 기록만 집계합니다.")
        st.caption("신규 진입은 각 모의계좌의 현금 10%를 남기고 종목당 20%, 손절 예상 위험 1%로 제한합니다. 일중 손실 2% 또는 고점 대비 10% 하락 시 진입을 중단합니다.")


def lab_details(st,accounts=None, *, mode="both"):
    import swing_lab as lab
    import learning_arena as arena
    from swing_review import summaries
    st.subheader("시장별 과거 모델 검증" if mode=="model" else "시장별 가상 판정 복기" if mode=="review" else "시장별 모델 검증과 판정 복기")
    market=st.radio("검증 시장",list(lab.FILES),format_func=MARKETS.get,horizontal=True,key=f"lab_market_{mode}")
    account=(accounts or {}).get(market)
    if mode in ("both","model"):
        index=arena.current(market)
        rows=[]
        for h in lab.HORIZONS[market]:
            item=index.get(str(h),{})
            m=item.get("latest",{})
            is_legacy_ruleset = bool(m) and m.get("ruleset") != arena.RULESET_VERSION
            if is_legacy_ruleset:
                rows.append({
                    "기간": f"{h}일",
                    "학습 종목": None,
                    "검증 AUC": None,
                    "검증 순수익률(%)": None,
                    "새 모델": f"구버전(v{m.get('ruleset')}) · 재검증 필요",
                    "모의 비교": "재검증 대기",
                    "Astra 제공": "기초 지표만",
                })
                continue
            status="자료 수집 중" if not m else ("검증 통과(자동승격 차단)" if (m.get("passed") and not arena.AUTO_PROMOTE_ENABLED) else ("검증 통과" if m.get("passed") else "보류"))
            rows.append({
                "기간": f"{h}일",
                "학습 종목": m.get("symbols"),
                "검증 AUC": m.get("auc"),
                "검증 순수익률(%)": m.get("filtered", {}).get("mean"),
                "새 모델": status,
                "모의 비교": "그림자 기록 중" if item.get("trial") else "대기",
                "Astra 제공": "검증 모델" if (item.get("champion") and arena.AUTO_PROMOTE_ENABLED) else "기초 지표만",
            })
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        st.caption("시간순 학습·보정·최종 검증 후, 최소 15개 거래일과 60개 후보의 사후 성과로 비교합니다. 현재 종목 목록 중심이라 상장폐지 종목이 빠질 수 있습니다.")
        experiment=lab.LAB/market/"experiments"/"latest.json"
        if experiment.is_file():
            report=json.loads(experiment.read_text("utf-8"))
            label={"trend":"20일 상승 추세","risk":"ATR 4% 이하","liquidity":"평균 이상 거래량"}[report["hypothesis"]]
            with st.expander(f"최근 Astra 전략 실험 · {label}"):
                results=[{"일봉":h,"구간":name,"후보":stats["opportunities"],"선택":stats["selected"],
                          "전체 기준(%)":stats["baseline_pct"],"가설(%)":stats["selected_pct"]}
                         for h,periods in report["horizons"].items() for name,stats in periods.items()]
                st.dataframe(pd.DataFrame(results),hide_index=True,width="stretch")
                st.caption("비용을 차감한 과거 데이터 실험입니다. 미선택 후보 수익률은 0으로 계산하며 운영 전략은 자동 변경하지 않습니다.")
    if mode=="review":
        from research_lab.review_panel import render as render_study
        render_study(st,market,account)
    if mode=="model":
        return
    if market=="KRX":
        session=(account or {}).get("session",{})
        if session.get("selection"):
            status=session["selection"]
            st.caption(f'최근 장중 검사 · 후보 {status["total"]}개 · 일봉 확보 {status["with_bars"]}개 · 장세 조건 통과 {status["eligible"]}개')
            if session.get("funnel"):
                with st.expander("한국장 후보 심사 현황"):
                    st.dataframe(pd.DataFrame([{"종목":t,"상태":v} for t,v in session["funnel"].items()]),hide_index=True,width="stretch")
        cache=lab.DATA/"kr_swing_signals.json"
        if cache.is_file():
            signals=json.loads(cache.read_text("utf-8"))
            ref={"^KS11":"코스피","069500.KS":"코스피200 ETF"}.get(signals.get("benchmark"),"기준 자료 대기")
            st.caption(f'준비한 확정 일봉 {signals["day"]} · {ref} · {lab.STYLES.get(signals["regime"],"대기")} · 후보 {len(signals["candidates"])}개')
    if not (lab.LAB/"paper.sqlite3").exists():
        st.info("판정 자료 수집 중입니다.")
        return
    # Existing review storage is displayed in its dedicated view.
    with lab.db() as db:
        note=db.execute("SELECT day,note FROM reviews WHERE market=? AND status='ok' ORDER BY day DESC LIMIT 1",(market,)).fetchone()
        counts=db.execute("SELECT result,count(*) FROM votes WHERE market=? AND action!='LEGACY' GROUP BY result",(market,)).fetchall()
        history=db.execute("SELECT day,ticker,action,result,score,reason FROM votes WHERE market=? AND action!='LEGACY' ORDER BY stamp DESC LIMIT 300",(market,)).fetchall()
    if note:
        st.info(f'{note["day"]} · {note["note"]}')
    labels={"approve":"승인","reject":"보류","no_fill":"미체결","unavailable":"한도·오류 등"}
    st.caption("　".join(f"{labels.get(k,k)} {n}건" for k,n in counts) or "판정 대기")
    progress=review_counts(lab.LAB/"paper.sqlite3",market)
    if progress is not None:
        st.caption(f'승인·보류 판단 중 수익률 결과가 하나 이상 확인된 건 {progress["result_available"]} / {progress["eligible"]}건 (여러 기간 결과 중복 제외)')
    frame=pd.DataFrame(summaries(market))
    if not frame.empty:
        frame["state"]=frame["state"].map(lambda k:lab.STYLES.get(k,{"legacy":"이전 기록","screen":"검색기"}.get(k,k)))
        st.dataframe(frame.rename(columns=dict(state="시장 대응",action="구분",horizon="기간",label="결과",n="건수",avg_pct="평균(%)")),hide_index=True,width="stretch")
    st.caption("매수·검색은 다음 시가 진입과 손절·목표가를 가정한 비용 차감 결과입니다. 매도는 이후 가격 변동입니다. 오류·미체결은 승인 성과에서 제외합니다.")
    if history:
        with st.expander("판정 내역 · 최근 300건"):
            df=pd.DataFrame([tuple(r) for r in history],columns=["거래일","종목","구분","판정","점수","근거"])
            df["판정"]=df["판정"].map(labels)
            st.dataframe(df,hide_index=True,width="stretch")
