"""Read-only extension of the existing market-specific learning card."""
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
import json

from .observer import project

WATCH=Path("/run/mv-swing-watch/latest.json")


def account_card(account):
    logs=account.get("trade_logs",[])
    closed=account.get("closed_trades",[])
    wins=[v.get("realized_pnl") for v in closed]
    marks=[p["equity"] for p in account.get("history",[]) if p.get("equity") is not None]
    start=account.get("initial_capital")
    eq=account.get("cash")
    if eq is not None:
        eq+=sum(h["shares"]*h["current_price"] for h in account.get("holdings",{}).values())
    positive=[x for x in wins if x is not None and x>0]
    negative=[x for x in wins if x is not None and x<0]
    peak=start
    dd=0.
    if start and eq is not None:
        for x in marks+[eq]:
            peak=max(peak,x)
            dd=max(dd,1-x/peak)
    return {"모의 체결":len(logs),"청산":len(closed),
            "장부 순수익률(%)":round(100*(eq/start-1),3) if start and eq is not None else None,
            "기록 평가액 최대낙폭(%)":round(100*dd,3) if marks and start else None,
            "기록 수수료·세금":sum(log["fee_tax"] for log in logs) if all("fee_tax" in l for l in logs) else None,
            "평균 이익":mean(positive) if positive else None,"평균 손실":mean(negative) if negative else None,
            "손익비":mean(positive)/-mean(negative) if positive and negative else None,
            "청산 기대값":mean(wins) if wins and None not in wins else None}


def read_probe(st, path=WATCH):
    if not path.is_file():
        st.caption("독립 공개 시세 기록 미수신")
        return
    try:
        blob=json.loads(path.read_text(encoding="utf-8"))
        probe=blob["upbit"]
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(probe["checked"])).total_seconds()
        if age>420 or age< -5:
            st.warning("독립 관측 기록 지연 · "+probe["checked"])
        if probe.get("error"):
            st.warning("공개 시세 확인 오류 · "+probe["error"])
            return
        bar=probe["daily"]
        st.caption(f"업비트 공개 시세 독립 대조 · {probe['checked'][:19]} KST · BTC 직전 확정봉 {bar['last_closed']} · "
                   f"09시 기준 {'일치' if bar['current'] else '재확인 필요'}")
        st.dataframe([{"관측 대상":q["ticker"],"수신 상태":q["status"],"거래 시각":q.get("at"),
                       "관측 당시 경과(초)":q.get("age"),"24시간 거래량":q.get("volume")} for q in probe["quotes"]],
                     hide_index=True,width="stretch")
        st.caption("BTC와 최근 심사 이력이 있는 종목의 표본입니다. 봇 스캔 당시 후보와 다를 수 있습니다.")
    except (OSError, KeyError, ValueError,TypeError):
        st.warning("관측 기록 형식 확인 필요")


def render(st, market, account):
    if WATCH.is_file():
        try:
            collection=json.loads(WATCH.read_text(encoding="utf8"))
            rollup=collection["markets"].get(market,{})
            st.caption(f"독립 관측 {collection['at'][:19]} KST · 매수 심사 보관 {rollup.get('archived','미확인')}건 · 원본별 분리")
            if rollup.get("error") or rollup.get("conflicts"):
                st.warning("독립 기록 오류 또는 동일 ID 수정 감지 · 연구 표본 제외")
            if isinstance(account,dict) and rollup.get("coverage") is not None:
                synced=rollup["coverage"]==project(market,account,collection["at"])["coverage"]
                st.caption("시장 심사 건수 대조 · "+("일치" if synced else "다음 관측에서 재확인"))
        except (OSError,KeyError,TypeError,ValueError):
            st.caption("독립 관측 대기")
    st.markdown("#### 모의 장부 · 심사 근거 보존 현황")
    if isinstance(account,dict):
        rec=project(market,account,datetime.now(timezone.utc).isoformat())
        try:
            st.dataframe([account_card(account)],hide_index=True,width="stretch")
        except (ValueError,KeyError,TypeError,ArithmeticError):
            st.caption("모의 성적표 산출 자료 부족")
        coverage=rec["coverage"]
        st.caption("기록된 매수 심사 · "+" · ".join(f"{k} {coverage.get(k,0)}" for k in ("PASS","HOLD","ERROR","UNKNOWN")))
        st.caption("과거 장부의 미호출·시점 누락은 미확인입니다. 개별 단계의 통과나 Gemini 반영을 추정하지 않습니다.")
        with st.expander("검색 단계와 로컬봇 · Astra 입력 품질"):
            st.dataframe(rec["steps"],hide_index=True,width="stretch")
            st.text(rec.get("note") or "스캔 상세 원인 미기록")
            st.caption("로컬봇 · 모델 입력값과 예측 시각이 함께 기록된 자료만 학습할 수 있습니다.")
            st.caption("Astra · 수신 시각과 사용 기록이 없는 과거 자문은 복기 전용으로 분리했습니다.")
            if market=="UPBIT":
                read_probe(st)
    st.markdown("#### 비용 차감 가상 복기 · 독립 연구")
    root=Path.home()/".mv-review"/"swing"
    if not root.is_dir():
        st.caption("검증 가능한 스윙 입력 자료 대기 · 기존 모델 유지")
        return
    options={}
    for f in sorted(root.glob("*/*summary*.json"),key=lambda path:path.stat().st_mtime,reverse=True)[:100]:
        try:
            r=json.loads(f.read_text(encoding="utf-8"))
            if r["market"]!=market or r["schema"]!="swing-study-1":
                continue
            label=("합성" if r["kind"]=="synthetic" else "시세 복기")+" · "+r["strategy"]+" · "+r["asof"][:16]+" · "+r["sha"][:9]
            options[label]=r
        except (ValueError,KeyError,OSError,TypeError):
            continue
    if not options:
        st.caption("해당 시장 확정 결과 없음 · 기존 모델 유지")
        return
    r=options[st.selectbox("연구 표본",list(options),key="mv_shadow_file_"+market)]
    st.caption("사전 등록 홀드아웃" if r["frozen"] else "탐색 자료 · 승격 근거로 사용 불가")
    horizon=st.selectbox("보유 거래일",list(r["horizons"]),key="mv_shadow_days_"+market)
    card=r["horizons"][horizon]
    st.caption(f"전략 {r['strategy']} · 입력 지문 {r['sha'][:14]} · 후보 전략 {r['attempted_arms']}개 · 필수 입력 누락 {r['invalid_or_missing_inputs']}건")
    st.caption("단계별 관측 "+str(r["by_stage"])+" · 결과 "+str(card["counts"]))
    st.dataframe([dict(구분=k,**v) for k,v in card["cohorts"].items()],hide_index=True,width="stretch")
    show=lambda cards:st.dataframe([{"전략":a,"체결":c["fills"],"최대낙폭(%)":c["drawdown_pct"],
        "기대값":c["expectancy"],"비용":c["cost"],"순수익(%)":c["return_pct"],"초과(%)":c["excess_pct"],
        "평균 이익":c["avg_win"],"평균 손실":c["avg_loss"],"손익비":c["payoff"],
        "평균 손익 95% 구간":str(c["ci95"] or "미산정")} for a,c in cards.items()],hide_index=True,width="stretch")
    show({"고정 진입·청산 복기":card["virtual"]})
    st.caption("로컬 후보 모델 · "+card["proposal"]["local"]+" / Astra 경험 참고 규칙 · "+card["proposal"]["memory"])
    st.caption("memory는 과거 사례 평균을 적용한 실험 규칙입니다. 실제 Astra 재호출 성적은 별도 응답 기록이 필요합니다.")
    with st.expander("로컬 모델 보정과 Astra 복기 · 검증 구간"):
        for fold in card["folds"]:
            if fold.get("stress"):
                st.json(fold["stress"],expanded=False)
            st.caption(f"{fold['period']} · 학습 후보 {fold['train']}건 · 검증 {fold['validation']}건 · 경험 조건 통과 {fold['context_count']}건")
            for key,view in fold["views"].items():
                st.caption(f"{key} · 공통 표본 {view['paired']}건 · 차이 구간 {view['delta_ci'] or '미산정'}")
                if key=="local":
                    st.caption(f"브라이어 오차 · 기존 {view['local_brier']} / 별도 후보 {view['trial_brier']} (낮을수록 양호)")
                if view["paired"]:
                    show(view["cards"])
        st.json(r["coverage"],expanded=False)
    with st.expander("후보 순위 · 국면 · 비용 민감도"):
        analysis=card["shadow"]
        st.caption(f"조건 충족 후보 {analysis['eligible']}건 · 비교 가능 {analysis['paired']}건 · 회전율 {analysis['turnover']}")
        st.json(analysis["factors"],expanded=False)
        for key,v in (("표준",analysis["comparison"]),("비용 2배",card["double_cost"])):
            if v.get("paired"):
                st.caption(f"{key} · 무작위 20개 평균 {v['random_mean']:.3f}%")
                show(v["cards"])
            else:
                st.caption(key+" · 동일 시점 비교 자료 부족")
