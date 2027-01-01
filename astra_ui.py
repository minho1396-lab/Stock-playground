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


def decision_details(st, record):
    model = record.get("gpt_shadow") or {}
    advice = record.get("gemini_advisory") or {}

    def show(label, value):
        st.text(f"{label}  {value if value is not None and value != '' else '미기록'}")

    def verdict(value):
        return {True: "승인", False: "보류"}.get(value)

    show("매입일", record.get("buy_date"))
    show("심사 시각", record.get("timestamp"))
    show("최종판정", "미체결" if "미체결" in str(record.get("reason")) else verdict(record.get("approved")))
    show("최종 근거", record.get("reason") or record.get("ai_reason"))
    show("Astra 모델", model.get("model"))
    show("Astra 상태", model.get("status"))
    show("Astra 자체 판정", verdict(model.get("approved")))
    show("Astra 점수", model.get("score"))
    show("Astra 이유", model.get("reason"))
    entry, stop, target = (record.get(k) for k in ("entry_price", "stop_price", "target_price"))
    show("매입 단가", record.get("buy_price"))
    show("심사 당시 진입", entry)
    show("기록 손절", stop)
    show("기록 목표", target)
    ratio = None
    if all(isinstance(v, (int, float)) for v in (entry, stop, target)) and 0 < stop < entry < target:
        ratio = f"{(target-entry)/(entry-stop):.2f}배"
    show("기록 기준 손익비", ratio)
    show("Gemini 상태", advice.get("status") or model.get("gemini_status"))
    show("Gemini 모델", advice.get("model"))
    show("Gemini 역할별 기록", advice.get("role_opinions"))
    show("Gemini 저장 자문", advice.get("note") or advice.get("reason"))
    show("로컬 기술 근거", record.get("technical_reason") or record.get("quant_reason"))
    show("기술 지표 점수", record.get("tv_score"))
    show("기술 신호", record.get("tv_tags"))
    show("ML 승률 기록", record.get("ml_win_prob"))
    show("ML 근거", record.get("ml_reason"))
    show("GPT 지연(ms)", model.get("latency_ms"))
    show("전체 심사(ms)", model.get("review_ms"))
    focus = model.get("next_focus")
    show("다음 과제", TASKS[focus][0] if isinstance(focus, str) and focus in TASKS else focus)


def holding_reviews(st, account):
    for ticker, position in account.get("holdings", {}).items():
        with st.expander(f"{position.get('name') or ticker} · 보유분 판단 근거"):
            if position.get("gpt_shadow") or position.get("gemini_advisory") or position.get("ai_reason") or position.get("reason"):
                decision_details(st, position)
            else:
                st.caption("보유분 직접 연결 근거 미기록")
            history = [d for d in account.get("ai_decisions", []) if d.get("ticker") == ticker]
            for item in reversed(history):
                st.divider()
                st.caption("동일 종목 심사 기록")
                decision_details(st, item)


def audit(st,accounts,signals=None, *, selected_market=None,show_ledger=True):
    st.subheader("Astra 주문 결정 기록")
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
        st.caption(f"신호 {book.get('scan_state','기존 기록')} · 키움 장중 시세 수신 {len(book.get('tape',{}))}개 · {book.get('flow_state','장중 수급 기록 대기')}")
    if book.get("checked"):
        checked = pd.Timestamp(book["checked"]).tz_convert("Asia/Seoul")
        latest = pd.Timestamp(book["last_scan"],unit="s",tz="UTC").tz_convert("Asia/Seoul") if book.get("last_scan") else None
        stamp = latest.strftime("%m/%d %H:%M:%S") if latest is not None else "대기"
        st.caption(f"최근 점검 {checked:%m/%d %H:%M:%S} KST · 후보 검색 {stamp} KST · 보유 {len(a.get('holdings',{}))}종목")
        if book.get("scan_note"):
            st.info(book["scan_note"])
        if book.get("quotes_seen"):
            st.caption("시세 확인 · "+"   ".join(f"{t} {v}" for t,v in book["quotes_seen"].items()))
        if market=="US":
            st.caption("키움 미국 체결 시간은 분 단위로 표시될 수 있습니다. 3분을 넘긴 시세는 모의 체결에서 제외합니다.")
    if market=="US" and signals and signals.is_file():
        try:
            data=json.loads(signals.read_text(encoding="utf-8"))
            if data["key"][0]==datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d"):
                st.caption(f'미국장 사전 분석　{data["key"][1]} 확정 일봉 · {len(data["frames"])}종목 중 기술 조건 통과 {len(data["candidates"])}개 · 개장 후 현재가와 Astra 판정으로 최종 심사')
        except (OSError,KeyError,IndexError,ValueError,TypeError):
            st.caption("미국장 사전 분석 자료 대기")
    if market=="US" and a.get("session"):
        r=a["session"]
        if r.get("checked"):
            st.caption(f"뉴욕 정규장 {r['checked'][:19].replace('T',' ')} · 기술 조건 통과 {r.get('technical',r.get('candidates',0))}개")
    rows = []
    for d in reversed(a.get("ai_decisions",[])):
        g = d.get("gpt_shadow") or {}
        ts = pd.to_datetime(d.get("timestamp"),errors="coerce")
        when = "—" if pd.isna(ts) else (ts.tz_convert("Asia/Seoul") if ts.tzinfo else ts).strftime("%Y-%m-%d %H:%M:%S")
        status = {"limit":"한도 대기","invalid":"데이터 보류","unavailable":"연결 대기","error":"통신 오류"}.get(g.get("status"))
        rows.append({"record":d,"시간 (KST)":when,"종목":d.get("name") or d.get("ticker") or d.get("symbol"),
                     "방향":"매도" if d.get("action")=="SELL" else "매수",
                     "최종판정":status or ("승인" if d.get("approved") else ("미체결" if "미체결" in str(d.get("reason")) else "보류")),
                     "점수":None if status else d.get("score"), "판단 근거":d.get("reason",""),
                     "GPT(ms)":g.get("latency_ms"), "심사 전체(ms)":g.get("review_ms"), "시세 수신 후(ms)":g.get("quote_to_decision_ms"), "Gemini":{"ok":"참여","limit":"한도 대기","TimeoutError":"시간 초과"}.get((d.get("gemini_advisory") or {}).get("status") or g.get("gemini_status"),"미기록"),
                     "다음 과제":TASKS.get(g.get("next_focus"),("—",))[0]})
    if rows:
        st.caption("아래 시간은 Astra 주문 심사 시각입니다. 시세 감시와 기술 조건 검색은 위 점검 기록에 표시됩니다.")
        current = pd.DataFrame(rows).sort_values("시간 (KST)",ascending=False,kind="stable")
        measured = current.dropna(subset=["심사 전체(ms)"])
        if not measured.empty:
            st.caption(f'보조 분석 포함 심사 시간 · 최근 {len(measured)}건 중앙값 {measured["심사 전체(ms)"].median()/1000:.1f}초 · 상위 10% 경계 {measured["심사 전체(ms)"].quantile(.9)/1000:.1f}초')
        st.caption("행을 선택하면 저장된 근거와 심사 시간을 확인할 수 있습니다. 과거 기록은 원문 길이가 제한되어 있습니다.")
        summary = current[["시간 (KST)","종목","방향","최종판정","점수"]]
        event = st.dataframe(summary,hide_index=True,width="stretch",row_height=40,
                             column_config={"시간 (KST)":st.column_config.TextColumn(width=190),
                                            "종목":st.column_config.TextColumn(width=160)},
                             key=f"astra_rows_{market}",on_select="rerun",selection_mode="single-row")
        chosen = event.selection.rows
        if chosen and chosen[0] < len(current):
            row = current.iloc[chosen[0]]
            with st.expander(f"{row['종목']} · {row['시간 (KST)']} · {row['최종판정']}",expanded=True):
                decision_details(st, row["record"])
                st.caption(f"Gemini {row['Gemini']}  ·  다음 과제 {row['다음 과제']}")
                timing = [f"{label} {float(row[col])/1000:.2f}초"
                          for col,label in [("GPT(ms)","GPT"),("심사 전체(ms)","전체 심사"),
                                            ("시세 수신 후(ms)","시세 수신 후")]
                          if pd.notna(row[col])]
                if timing:
                    st.caption("  ·  ".join(timing))
    else:
        st.info(f"{MARKETS[market]} Astra 심사 이력이 없습니다.")
    st.caption("승인은 주문에 대한 판정입니다. 체결 가격과 수량은 해당 봇의 모의 체결 내역에서 확인하세요.")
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
            if m.get("ruleset")!=2:
                item,m = {},{}
            status="자료 수집 중" if not m else ("검증 통과" if m["passed"] else "보류")
            rows.append({"기간":f"{h}일","학습 종목":m.get("symbols"),"검증 AUC":m.get("auc"),
                         "검증 순수익률(%)":m.get("filtered",{}).get("mean"),"새 모델":status,
                         "모의 비교":"진행 중" if item.get("trial") else "대기",
                         "Astra 제공":"검증 모델" if item.get("champion") else "기초 지표만"})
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
