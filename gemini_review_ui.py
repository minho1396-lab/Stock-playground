"""Read-only paper sidecar. No Streamlit callback can submit or run work."""
import sqlite3
from datetime import datetime, timedelta, timezone

from gemini_review import location, report

KST = timezone(timedelta(hours=9))
STATUS = {"pending":"대기", "running":"분석 중", "limit":"한도 대기", "retry":"재시도 대기",
          "done":"완료", "expired":"만료", "error":"오류"}


def stamp(ts):
    if ts is None:
        return "미기록"
    return datetime.fromtimestamp(ts, KST).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def reflection(row):
    if row["cutoff"] is None:
        return "판정 미기록"
    if row["used"]:
        return "반영 기록 있음"
    if row["late"]:
        return "미반영 · 판정 후 도착"
    return "미반영"


def render(st):
    st.subheader("Gemini 별도 자문 · 모의 연구")
    st.caption("연구 표본 전용입니다. 기존 봇의 주문 판정과 분리됩니다. 시간은 한국 기준입니다.")
    mode = st.radio("자문 자료", ["합성 실험", "격리 연구"], horizontal=True, key="mv_advice_source")
    path = location("demo" if mode == "합성 실험" else "isolated")
    if not path.is_file():
        st.info("저장된 연구 요청이 없습니다.")
        return
    try:
        stats, rows = report(path)
    except (sqlite3.Error, OSError):
        st.warning("연구 기록을 읽을 수 없습니다.")
        return
    st.caption(f"요청 {stats['requests']}건 · 고유 근거 {stats['jobs']}건 · 완료 캐시 조회 {stats['hits']}건 · "
               f"호출 예약 {stats['calls']}회 · 비용 미확인 {stats['unknown_cost']}회")
    st.caption(f"토큰 확인분 유료 기준 추정액 ${stats['estimated'] or 0:.8f} · 실제 청구액 미확인")
    st.caption("최근 요청 200건 · 같은 작업의 지연과 비용은 여러 심사에 표시돼도 한 번만 집계합니다.")
    market = st.radio("자문 시장", ["전체", "KRX", "US", "UPBIT"], horizontal=True, key="mv_advice_market")
    for row in rows:
        if market != "전체" and row["market"] != market:
            continue
        state = STATUS.get(row["status"], "미확인")
        if row["status"] == "done" and row["expires"] <= datetime.now(KST).timestamp():
            state += " · 재사용 만료"
        with st.expander(f"{row['market']} · {row['ticker']} · {stamp(row['at'])} · {state} · {reflection(row)}"):
            st.text(f"모의 심사 {row['decision']} · 시세 {stamp(row['quote'])}")
            st.text(f"요청 {stamp(row['at'])} · 최초 등록 {stamp(row['requested'])}")
            st.text(f"판정 {stamp(row['cutoff'])} · Astra 모의 판정(표본 입력값) {row['verdict'] or '미기록'}")
            st.text(f"자문 수신 {stamp(row['finished']) if row['note'] else '미수신'} · 유효 기한 {stamp(row['expires'])}")
            st.text(f"입력 근거 {row['evidence']} · 지문 {row['fingerprint'][:16]}")
            st.text(f"{row['model']} · {row['version']} · 완료 캐시 조회 {'사용' if row['reused'] else '미사용'}")
            st.text(row["note"] or "저장된 자문 없음")
            st.text(f"시도 {row['attempts']}회 · 원인 {row['error'] or '없음'}")
            if row["status"] in ("limit", "retry"):
                st.text(f"다음 가능 시각 {stamp(min(row['due'],row['expires']))} (만료 시 중단)")
            if row["ms"] is not None:
                st.text(f"최근 시도 {row['ms']:.0f}ms · 누적 실행 {row['total_ms']:.0f}ms")
            if row["inputs"] is not None:
                st.text(f"최근 입력 {row['inputs']} · 출력 등 {row['outputs']} 토큰")
            if row["known_cost"] is not None:
                st.text(f"작업 추정 비용(확인분) ${row['known_cost']:.8f}")
