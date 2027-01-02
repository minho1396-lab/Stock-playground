"""Independent Gwacheon-si Breaking Alert Watcher for the approved Telegram group.

Periodically polls free, official/reputable public sources for Gwacheon-si:
  1. 과천시청 공식 새소식/공지 & 보도자료 (www.gccity.go.kr)
  2. 기상청 과천시 공식 기상특보·영향예보 (www.kma.go.kr, code=4129052000)
  3. 신뢰할 수 있는 주요·지역 언론 RSS (화이트리스트 매체 한정, 커뮤니티·소문 차단)

Design guarantees:
  - Strictly decoupled from trading bots, ML learning, morning briefing, and fill notifier.
  - Zero paid API calls (100% free public sources + deterministic precision classifier).
  - First boot seeds all currently visible items/warnings without sending historical spam.
  - Incident-level deduplication across outlets + follow-up alerts ONLY on material status changes
    (e.g., 주의보→경보 격상, 특보 해제, 통제 해제/복구 완료, 대피/전면 통제 전환).
  - Strictly excludes promotional PR, simple events/recruiting, and unverified rumors.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from dotenv import load_dotenv
import requests

from telegram_fill_notifier import (
    sanitize_text,
    send_telegram_group_message,
    validate_telegram_group_config,
)

LOGGER = logging.getLogger("minho.gwacheon_alerts")
KST = ZoneInfo("Asia/Seoul")

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "gwacheon_alerts.sqlite3"
GWACHEON_KMA_CODE = "4129052000"

GCCITY_BASE = "https://www.gccity.go.kr"
GCCITY_NOTICE_URL = "https://www.gccity.go.kr/portal/bbs/list.do?ptIdx=111&mId=0301010000"
GCCITY_PRESS_URL = "https://www.gccity.go.kr/portal/newsList/list.do?mId=0301140100"
KMA_GWACHEON_URL = f"https://www.kma.go.kr/w/wnuri-fct2021/main/current-weather.do?code={GWACHEON_KMA_CODE}"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
}

# Reputable Korean national, broadcast, economic, and Gyeonggi/Gwacheon regional outlets only.
# Unverified blogs, cafes, forums, YouTube, and unknown sites are excluded automatically.
TRUSTED_MEDIA_OUTLETS: frozenset[str] = frozenset(
    {
        "연합뉴스", "연합인포맥스", "연합뉴스TV", "뉴시스", "뉴스1",
        "KBS", "KBS 뉴스", "MBC", "MBC 뉴스", "SBS", "SBS 뉴스", "YTN",
        "JTBC", "MBN", "채널A", "TV조선",
        "조선일보", "중앙일보", "동아일보", "한겨레", "경향신문", "한국일보", "국민일보", "서울신문", "세계일보",
        "매일경제", "한국경제", "서울경제", "서울경제TV", "머니투데이", "이데일리", "파이낸셜뉴스",
        "아시아경제", "헤럴드경제", "전자신문", "노컷뉴스", "뉴스핌", "비즈니스포스트",
        "경기일보", "경인일보", "중부일보", "인천일보", "경기신문", "기호일보", "과천시대",
        "과천시청", "기상청", "경기도청", "행정안전부", "소방청", "경찰청",
    }
)

GWACHEON_SCOPE_TERMS: tuple[str, ...] = (
    "과천", "과천시", "과천선", "과천대로", "관문사거리", "지식정보타운",
    "별양동", "원문동", "중앙동", "부림동", "문원동", "갈현동", "주암동",
    "정부과천청사", "선바위역", "경마공원역", "대공원역", "과천역", "남태령",
)

# Hard emergency signals (always override promo exclusion unless clearly educational/drill)
EMERGENCY_OVERRIDE_TERMS: tuple[str, ...] = (
    "긴급재난", "재난문자", "대피령", "주민 대피", "화재 발생", "산불", "건물 화재", "터널 화재",
    "단수", "정전", "가스 누출", "가스누출", "열수송관", "상수도 파열", "싱크홀", "땅꺼짐", "붕괴",
    "전면 통제", "도로 통제", "교통 통제", "통행 제한", "운행 중단", "열차 지연", "무정차 통과",
    "한파경보", "한파 경보", "대설경보", "대설 경보", "호우경보", "호우 경보", "태풍경보", "폭염경보",
    "한파주의보", "한파 주의보", "대설주의보", "대설 주의보", "호우주의보", "호우 주의보", "강풍주의보",
    "미세먼지 비상저감", "지진 발생", "휴교",
)

# Promo / simple event / non-urgent administrative notices to exclude
EXCLUDE_NOISE_TERMS: tuple[str, ...] = (
    "모집", "수강생", "공연", "음악회", "전시회", "축제", "박람회", "강좌", "아카데미", "특강",
    "캠페인", "기부", "성금", "봉사", "시상식", "수상", "협약식", "MOU", "간담회", "작가와의 만남",
    "SNS", "10대 뉴스", "홍보", "체험", "장학금", "채용", "공모전", "이벤트", "서포터즈",
    "무료 개방", "효행장려금", "임시운영", "개관", "도서관", "어린이집", "돌봄센터", "동아리",
    "바자회", "플리마켓", "국민행동요령", "예방 홍보", "훈련 안내", "모의훈련", "인사발령",
    "방한용품", "취약계층", "키트", "꾸러미", "나눔", "후원", "전달식",
    "포토", "화보", "칼럼", "사설", "인터뷰", "기념식", "송년", "신년사", "시무식", "종무식",
)

# Category matching rules (ordered by urgency)
CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "재난·기상특보",
        (
            "기상특보", "주의보", "경보", "재난문자", "화재", "산불", "폭설 피해", "폭우", "호우 피해",
            "침수", "한파 피해", "동파", "폭염 피해", "태풍", "지진", "대피", "붕괴", "싱크홀", "땅꺼짐",
            "비상저감", "긴급재난", "산사태",
        ),
    ),
    (
        "단수·정전·인프라",
        (
            "단수", "정전", "가스 누출", "가스누출", "가스 차단", "난방 중단", "열수송관",
            "상수도 파열", "수도관 파열", "통신 장애", "긴급 복구", "누수 사고", "급수 재개", "전력 복구",
        ),
    ),
    (
        "교통 통제·사고",
        (
            "도로 통제", "도로통제", "교통 통제", "교통통제", "전면 통제", "부분 통제", "차량 통제",
            "통제 해제", "통행 제한", "통행 재개", "교통사고", "추돌", "전복",
            "운행 중단", "운행중단", "운행 재개", "열차 지연", "무정차", "우회 운행",
            "터널 화재", "터널 통제", "신호 장애", "정체 극심",
        ),
    ),
)

POLICY_ACTION_TERMS: tuple[str, ...] = (
    "최종 반영", "확정", "전면 시행", "긴급 조치", "휴교", "운행 개시", "노선 확정",
    "착공", "개통", "요금 인상", "전면 개편", "긴급 지원", "전면 중단", "승인 확정",
)
POLICY_DOMAIN_TERMS: tuple[str, ...] = (
    "철도", "GTX", "위례과천선", "지하철", "4호선", "과천선", "광역버스", "노선",
    "교통", "도로", "학교", "재건축", "지식정보타운", "과천지구", "상수도", "하수도", "안전", "재난",
)

# Material status transitions that justify a follow-up alert on an existing incident
STATUS_ESCALATED_TERMS: tuple[str, ...] = (
    "경보 격상", "경보로 격상", "경보 발효", "확대", "전면 통제", "대피령", "주민 대피",
    "추가 붕괴", "운행 전면 중단", "2단계", "비상 2단계", "비상 3단계", "장기화",
)
STATUS_RESOLVED_TERMS: tuple[str, ...] = (
    "특보 해제", "주의보 해제", "경보 해제", "통제 해제", "통행 재개", "운행 재개",
    "정상화", "복구 완료", "긴급 복구 완료", "완진", "초진 완료", "진화 완료", "급수 재개", "전력 복구",
)
STATUS_CHANGED_TERMS: tuple[str, ...] = (
    "일정 변경", "계획 수정", "노선 변경", "연기", "취소", "재통제", "연장 통제",
)

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    item_id TEXT PRIMARY KEY,
    incident_key TEXT NOT NULL,
    category TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    published_kst TEXT NOT NULL,
    link TEXT NOT NULL,
    status_tag TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    delivery_status TEXT NOT NULL,
    first_seen_at REAL NOT NULL,
    sent_at REAL,
    telegram_message_id INTEGER,
    last_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_incident ON alerts(incident_key, first_seen_at);
CREATE TABLE IF NOT EXISTS kma_warnings (
    hazard TEXT PRIMARY KEY,
    level TEXT NOT NULL,
    active INTEGER NOT NULL,
    raw_label TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Helpers & Precision Classifier
# ---------------------------------------------------------------------------


def _clean_url(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if not parsed.query:
            return raw
        kept = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k != ".tsrc"
        ]
        return urlunparse(parsed._replace(query=urlencode(kept)))
    except Exception:
        return raw


def _normalize_outlet(source: str) -> str:
    s = str(source or "").strip()
    return s


def is_trusted_source(source: str, *, official: bool = False) -> bool:
    if official:
        return True
    s = _normalize_outlet(source)
    if not s:
        return False
    if s in TRUSTED_MEDIA_OUTLETS:
        return True
    return any(outlet in s for outlet in TRUSTED_MEDIA_OUTLETS)


def detect_status_tag(text: str) -> str:
    """Classify the lifecycle state of an incident for follow-up update detection."""
    t = str(text or "")
    if any(k in t for k in STATUS_RESOLVED_TERMS):
        return "resolved"
    if any(k in t for k in STATUS_ESCALATED_TERMS):
        return "escalated"
    if any(k in t for k in STATUS_CHANGED_TERMS):
        return "changed"
    return "initial"


def classify_gwacheon_alert(
    title: str,
    summary: str = "",
    *,
    source: str = "",
    board_category: str = "",
    official: bool = False,
) -> tuple[bool, str, str]:
    """Return (accepted, category, reason) with high precision (promo/event/rumor rejected)."""
    t = " ".join(str(title or "").split())
    s = " ".join(str(summary or "").split())
    combined = f"{t} {s}".strip()
    if not t:
        return False, "", "empty_title"

    if not is_trusted_source(source, official=official):
        return False, "", f"untrusted_source:{source}"

    # Non-official news MUST explicitly mention Gwacheon scope
    if not official and not any(term in combined for term in GWACHEON_SCOPE_TERMS):
        return False, "", "out_of_gwacheon_scope"

    # Official board categories that are pure events/hiring
    if board_category and any(b in board_category for b in ("문화", "행사", "채용", "입찰")):
        if not any(em in combined for em in EMERGENCY_OVERRIDE_TERMS):
            return False, "", f"excluded_board_category:{board_category}"

    has_hard_emergency = any(em in combined for em in EMERGENCY_OVERRIDE_TERMS)
    has_drill_or_guide = any(k in combined for k in ("국민행동요령", "예방 홍보", "모의훈련", "훈련 안내", "대비 요령"))

    if has_drill_or_guide:
        return False, "", "educational_or_drill_notice"

    if not has_hard_emergency and any(noise in t for noise in EXCLUDE_NOISE_TERMS):
        return False, "", "promotional_or_simple_event"

    # Match high-urgency operational categories first (check title primarily, summary for emergency)
    for cat_name, kws in CATEGORY_RULES:
        if any(kw in t for kw in kws) or (has_hard_emergency and any(kw in combined for kw in kws)):
            return True, cat_name, "matched_urgent_category"

    # Match high-impact regional policy / transit / safety decisions
    if any(act in t for act in POLICY_ACTION_TERMS) and any(dom in combined for dom in POLICY_DOMAIN_TERMS):
        return True, "주요 지역 정책·생활", "matched_major_policy"

    return False, "", "not_urgent_breaking"


def build_incident_key(category: str, title: str, day_hint: str = "") -> str:
    """Build a cross-outlet normalized incident key to deduplicate the same event across sources."""
    # Strip trailing " - 언론사명" from Google News titles
    clean = re.sub(r"\s*[-–|]\s*[가-힣A-Za-z0-9\s]{2,20}$", "", str(title or "")).strip()
    # Strip status transition & generic filler words so initial & follow-up map to the SAME incident_key
    strip_words = {
        "속보", "긴급", "단독", "과천시", "과천", "경기도", "발생", "안내", "공지", "인근", "일대",
        "해제", "격상", "복구", "완료", "재개", "정상화", "확대", "추가", "변경", "연기", "취소",
        "주의보", "경보", "발효", "최종", "반영", "확정", "본격화", "총력전", "총력",
        "도로", "통제", "부분", "전면", "차량", "통행", "운행", "중단", "지연", "사고",
    }
    tokens = re.findall(r"[가-힣A-Za-z0-9]{2,}", clean)
    core: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            continue
        # Strip common trailing Korean postpositions for stable stem matching (e.g. 파열로 -> 파열)
        stem = re.sub(r"(으로|에서|까지|부터|로|에|의|이|가|을|를|은|는|도|및)$", "", tok)
        if len(stem) < 2:
            stem = tok
        if stem in strip_words or tok in strip_words:
            continue
        norm = stem.lower()
        if norm not in core:
            core.append(norm)
    sig_tokens = sorted(core[:5])[:4]
    if not sig_tokens:
        sig_tokens = [re.sub(r"\s+", "", clean)[:20]]
    # Bucket by month (YYYY-MM) for policy news, exact day for fast incidents (category-agnostic across water/traffic overlap)
    bucket = day_hint[:7] if category == "주요 지역 정책·생활" else day_hint[:10]
    raw = f"{bucket}|{'_'.join(sig_tokens)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _extract_sentences(text: str, max_sentences: int = 2, max_chars: int = 220) -> str:
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[.!?다요])\s+", cleaned)
    chosen = " ".join(p.strip() for p in parts[:max_sentences] if p.strip())
    if not chosen:
        chosen = cleaned
    if len(chosen) > max_chars:
        chosen = chosen[: max_chars - 3].rstrip() + "..."
    return chosen


# ---------------------------------------------------------------------------
# Free Official & Reputable Collectors
# ---------------------------------------------------------------------------


def fetch_kma_gwacheon_warnings(
    *,
    session: Any = requests,
    now_kst: datetime | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch active KMA official weather warnings for Gwacheon-si (code=4129052000)."""
    now = (now_kst or datetime.now(KST)).astimezone(KST)
    observed_at = now.strftime("%m.%d %H:%M KST")
    active_warnings: dict[str, dict[str, str]] = {}
    ok = False

    try:
        r = session.get(KMA_GWACHEON_URL, headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code == 200 and r.text:
            ok = True
            soup = BeautifulSoup(r.text, "html.parser")
            joined = " | ".join(t.strip() for t in soup.stripped_strings if t.strip())
            m_obs = re.search(r"(\d{2}\.\d{2}\.\([월화수목금토일]\)\s*\d{2}:\d{2})", joined)
            if m_obs:
                observed_at = f"{m_obs.group(1)} KST"

            raw_labels: list[str] = []
            for m_w in re.finditer(r"해당지역에\s*\|\s*(.{2,120}?)\s*\|\s*발효중", joined):
                for part in re.split(r"[|,]", m_w.group(1)):
                    lbl = " ".join(part.split()).strip()
                    if lbl and len(lbl) >= 2 and lbl not in raw_labels:
                        raw_labels.append(lbl)

            for lbl in raw_labels:
                # Only official weather warnings (주의보 / 경보 / 특보); skip general non-warning advisories unless severe
                m_lvl = re.search(r"([가-힣]{2,6})\s*(주의보|경보|특보)", lbl)
                if not m_lvl:
                    continue
                hazard = m_lvl.group(1).strip()
                level = m_lvl.group(2).strip()
                active_warnings[hazard] = {
                    "hazard": hazard,
                    "level": level,
                    "raw_label": f"{hazard} {level}",
                    "observed_at": observed_at,
                    "link": f"https://www.kma.go.kr/w/index.do#dong/{GWACHEON_KMA_CODE}",
                }
    except Exception as exc:
        LOGGER.warning("기상청 과천 특보 조회 보류(%s)", type(exc).__name__)

    return {"ok": ok, "observed_at": observed_at, "warnings": active_warnings}


def _fetch_gccity_detail_summary(url: str, *, session: Any = requests, timeout: float = 6.0) -> str:
    try:
        r = session.get(url, headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code != 200 or not r.text:
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        for sel in (".bod_view .view_cont", ".view_cont", ".board_view_con", ".bbs_content", "article"):
            el = soup.select_one(sel)
            if el:
                txt = " ".join(el.get_text(" ", strip=True).split())
                if len(txt) >= 15:
                    return _extract_sentences(txt, max_sentences=2, max_chars=210)
    except Exception:
        pass
    return ""


def fetch_gccity_official_items(
    *,
    session: Any = requests,
    limit_per_board: int = 15,
    fetch_detail_for_accepted: bool = True,
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Fetch official notices and press releases from Gwacheon City Hall (www.gccity.go.kr)."""
    items: list[dict[str, Any]] = []

    # 1) 과천소식 (공지/새소식)
    try:
        r = session.get(GCCITY_NOTICE_URL, headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code == 200 and r.text:
            soup = BeautifulSoup(r.text, "html.parser")
            for tr in soup.select("table tbody tr")[:limit_per_board]:
                tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                if len(tds) < 3 or "등록된 게시물이 없습니다" in " ".join(tds):
                    continue
                board_cat = tds[1] if len(tds) > 1 else ""
                title = tds[2] if len(tds) > 2 else ""
                dept = tds[4] if len(tds) > 4 else ""
                date_txt = next((x for x in tds if re.fullmatch(r"\d{4}-\d{2}-\d{2}", x)), "미확인")
                a = tr.find("a")
                onclick = a.get("onclick", "") if a else ""
                href = a.get("href", "") if a else ""
                m_id = re.search(r"goTo\.view\(\s*'[^']*'\s*,\s*'(\d+)'\s*,\s*'(\d+)'\s*,\s*'(\d+)'\s*\)", onclick)
                if m_id:
                    b_idx, pt_idx, m_id_val = m_id.groups()
                    link = f"{GCCITY_BASE}/portal/bbs/view.do?bIdx={b_idx}&ptIdx={pt_idx}&mId={m_id_val}"
                    item_id = f"gccity:bbs:{pt_idx}:{b_idx}"
                elif href and href != "#":
                    link = urljoin(GCCITY_BASE, href)
                    item_id = f"gccity:bbs:{hashlib.sha256(title.encode()).hexdigest()[:12]}"
                else:
                    link = GCCITY_NOTICE_URL
                    item_id = f"gccity:bbs:{hashlib.sha256(title.encode()).hexdigest()[:12]}"

                accepted, cat, _ = classify_gwacheon_alert(
                    title, "", source="과천시청", board_category=board_cat, official=True
                )
                summary = ""
                if accepted and fetch_detail_for_accepted and "view.do" in link:
                    summary = _fetch_gccity_detail_summary(link, session=session, timeout=6.0)
                if not summary:
                    summary = f"과천시청({dept or '공식 공지'}) 게시: {title}"

                items.append(
                    {
                        "item_id": item_id,
                        "source": f"과천시청 ({dept})" if dept else "과천시청",
                        "official": True,
                        "board_category": board_cat,
                        "title": title,
                        "summary": summary,
                        "published_kst": f"{date_txt} (공지일)" if date_txt != "미확인" else "미확인",
                        "day_hint": date_txt if date_txt != "미확인" else datetime.now(KST).strftime("%Y-%m-%d"),
                        "link": link,
                    }
                )
    except Exception as exc:
        LOGGER.warning("과천시청 공지 조회 보류(%s)", type(exc).__name__)

    # 2) 과천시청 보도자료
    try:
        r2 = session.get(GCCITY_PRESS_URL, headers=HTTP_HEADERS, timeout=timeout)
        if r2.status_code == 200 and r2.text:
            soup2 = BeautifulSoup(r2.text, "html.parser")
            for tr in soup2.select("table tbody tr")[:limit_per_board]:
                tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                if len(tds) < 4 or "등록된 게시물이 없습니다" in " ".join(tds):
                    continue
                title = tds[1]
                dept = tds[2]
                date_txt = tds[3] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", tds[3]) else "미확인"
                a = tr.find("a")
                onclick = a.get("onclick", "") if a else ""
                m_idx = re.search(r"fn_go_view\(\s*(\d+)\s*\)", onclick)
                if m_idx:
                    idx_val = m_idx.group(1)
                    link = f"{GCCITY_BASE}/portal/newsList/view.do?mId=0301140100&idx={idx_val}"
                    item_id = f"gccity:press:{idx_val}"
                else:
                    link = GCCITY_PRESS_URL
                    item_id = f"gccity:press:{hashlib.sha256(title.encode()).hexdigest()[:12]}"

                accepted, cat, _ = classify_gwacheon_alert(title, "", source="과천시청", official=True)
                summary = ""
                if accepted and fetch_detail_for_accepted and "view.do" in link:
                    summary = _fetch_gccity_detail_summary(link, session=session, timeout=6.0)
                if not summary:
                    summary = f"과천시청 보도자료({dept}): {title}"

                items.append(
                    {
                        "item_id": item_id,
                        "source": f"과천시청 보도자료 ({dept})" if dept else "과천시청 보도자료",
                        "official": True,
                        "board_category": "보도자료",
                        "title": title,
                        "summary": summary,
                        "published_kst": f"{date_txt} (발표일)" if date_txt != "미확인" else "미확인",
                        "day_hint": date_txt if date_txt != "미확인" else datetime.now(KST).strftime("%Y-%m-%d"),
                        "link": link,
                    }
                )
    except Exception as exc:
        LOGGER.warning("과천시청 보도자료 조회 보류(%s)", type(exc).__name__)

    return items


def fetch_gwacheon_trusted_news(
    *,
    session: Any = requests,
    max_age_hours: float = 48.0,
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Fetch recent Gwacheon breaking/urgent news from Google News RSS filtered to trusted outlets."""
    feeds = [
        "https://news.google.com/rss/search?q=when:2d+%EA%B3%BC%EC%B2%9C+(%ED%99%94%EC%9E%AC+OR+%ED%86%B5%EC%A0%9C+OR+%EB%8B%A8%EC%88%98+OR+%EC%A0%95%EC%A0%84+OR+%EC%82%AC%EA%B3%A0+OR+%ED%8A%B9%EB%B3%B4+OR+%EC%9E%AC%EB%82%9C+OR+%EB%8C%80%ED%94%BC+OR+4%ED%98%B8%EC%84%A0+OR+%EA%B3%BC%EC%B2%9C%EC%84%A0)&hl=ko&gl=KR&ceid=KR:ko",
        "https://news.google.com/rss/search?q=when:2d+%EA%B3%BC%EC%B2%9C%EC%8B%9C+(%EA%B8%B4%EA%B8%89+OR+%EC%9E%AC%EB%82%9C%EB%AC%B8%EC%9E%90+OR+%EC%B2%A0%EB%8F%84+OR+GTX+OR+%EC%9C%84%EB%A1%80%EA%B3%BC%EC%B2%9C%EC%84%A0+OR+%ED%9C%B4%EA%B5%90+OR+%EA%B0%80%EC%8A%A4+OR+%EB%82%9C%EB%B0%A9)&hl=ko&gl=KR&ceid=KR:ko",
    ]
    now_ts = time.time()
    seen_links: set[str] = set()
    items: list[dict[str, Any]] = []

    for url in feeds:
        try:
            r = session.get(url, headers=HTTP_HEADERS, timeout=timeout)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            for node in root.findall(".//item")[:20]:
                raw_title = (node.findtext("title") or "").strip()
                link = _clean_url(node.findtext("link") or "")
                pub_raw = (node.findtext("pubDate") or "").strip()
                src_el = node.find("source")
                outlet = (src_el.text.strip() if (src_el is not None and src_el.text) else "")
                if not raw_title or not link or link in seen_links:
                    continue
                seen_links.add(link)

                # Strip trailing " - 언론사명" from title
                clean_title = re.sub(rf"\s*[-–|]\s*{re.escape(outlet)}\s*$", "", raw_title).strip() if outlet else raw_title
                pub_kst = "미확인"
                day_hint = datetime.now(KST).strftime("%Y-%m-%d")
                if pub_raw:
                    try:
                        dt = parsedate_to_datetime(pub_raw)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if max_age_hours is not None and (now_ts - dt.timestamp()) > max_age_hours * 3600.0:
                            continue
                        dt_kst = dt.astimezone(KST)
                        pub_kst = dt_kst.strftime("%Y.%m.%d %H:%M KST")
                        day_hint = dt_kst.strftime("%Y-%m-%d")
                    except Exception:
                        pass

                desc_raw = (node.findtext("description") or "").strip()
                desc_clean = " ".join(re.sub(r"<[^>]+>", " ", desc_raw).split())
                if not desc_clean or desc_clean.startswith(clean_title[:20]):
                    summary = f"{outlet or '지역 언론'} 보도: {clean_title}"
                else:
                    summary = _extract_sentences(desc_clean, max_sentences=2, max_chars=200)

                item_id = f"news:{hashlib.sha256(link.encode('utf-8')).hexdigest()[:16]}"
                items.append(
                    {
                        "item_id": item_id,
                        "source": outlet or "미확인 언론",
                        "official": False,
                        "board_category": "",
                        "title": clean_title,
                        "summary": summary,
                        "published_kst": pub_kst,
                        "day_hint": day_hint,
                        "link": link,
                    }
                )
        except Exception as exc:
            LOGGER.warning("과천 지역 뉴스 RSS 조회 보류(%s)", type(exc).__name__)

    return items


# ---------------------------------------------------------------------------
# Alert Message Formatting
# ---------------------------------------------------------------------------


def format_gwacheon_alert_message(
    *,
    category: str,
    title: str,
    summary: str,
    published_kst: str,
    source: str,
    link: str,
    is_followup: bool = False,
) -> str:
    """Format a concise, verified Gwacheon-si breaking alert for the approved Telegram group."""
    header = (
        f"🔄 [과천시 속보 · 후속 업데이트 | {category}]"
        if is_followup
        else f"🚨 [과천시 속보 | {category}]"
    )
    lines = [
        header,
        title.strip(),
        "",
        f"• 내용: {_extract_sentences(summary or title, max_sentences=2, max_chars=220)}",
        f"• 시각: {published_kst or '미확인'}",
        f"• 출처: {source or '미확인'}",
        f"• 원문: {link or '미확인'}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Persistent Watcher with First-Boot Seeding, Dedup & Significant Follow-Up Updates
# ---------------------------------------------------------------------------


class GwacheonAlertWatcher:
    """Independent, idempotent Gwacheon-si breaking alert watcher."""

    def __init__(
        self,
        *,
        db_path: str | Path = DEFAULT_DB_PATH,
        token: str | None = None,
        group_chat_id: str | None = None,
        sender: Callable[[str, str, str], tuple[str, int | None, int | None, str]] = send_telegram_group_message,
        kma_fetcher: Callable[[], dict[str, Any]] | None = None,
        gccity_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
        news_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = Path(db_path)
        self._token = token
        self._group_chat_id = group_chat_id
        self.sender = sender
        self.kma_fetcher = kma_fetcher or fetch_kma_gwacheon_warnings
        self.gccity_fetcher = gccity_fetcher or fetch_gccity_official_items
        self.news_fetcher = news_fetcher or fetch_gwacheon_trusted_news
        self.clock = clock
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as db, db:
            db.executescript(DB_SCHEMA)
        if os.name != "nt" and self.db_path.exists():
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    def _credentials(self) -> tuple[str, str]:
        tok = self._token if self._token is not None else os.getenv("TELEGRAM_TOKEN", "")
        gid = self._group_chat_id if self._group_chat_id is not None else os.getenv("TELEGRAM_GROUP_CHAT_ID", "")
        return tok.strip(), gid.strip()

    def _is_seeded(self) -> bool:
        with closing(self._connect()) as db:
            return db.execute("SELECT 1 FROM meta WHERE key='seeded_baseline'").fetchone() is not None

    def _mark_seeded(self, now_ts: float) -> None:
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('seeded_baseline', ?)", (str(now_ts),))

    def _process_kma_warnings(self, *, seeded_mode: bool, dry_run: bool, now_ts: float) -> list[dict[str, Any]]:
        """Detect new KMA warnings, level escalations (주의보→경보), and cancellations (해제)."""
        events_to_send: list[dict[str, Any]] = []
        res = self.kma_fetcher()
        if not res or not res.get("ok"):
            return events_to_send

        obs = str(res.get("observed_at") or "미확인")
        current: dict[str, dict[str, str]] = res.get("warnings") or {}

        with closing(self._connect()) as db:
            prev_rows = {r["hazard"]: dict(r) for r in db.execute("SELECT * FROM kma_warnings").fetchall()}

        # Check newly activated or level-changed warnings
        for hazard, info in current.items():
            lvl = info["level"]
            raw_lbl = info["raw_label"]
            link = info.get("link") or KMA_GWACHEON_URL
            prev = prev_rows.get(hazard)

            if seeded_mode:
                with closing(self._connect()) as db, db:
                    db.execute(
                        """INSERT OR REPLACE INTO kma_warnings(hazard, level, active, raw_label, observed_at, updated_at)
                           VALUES (?, ?, 1, ?, ?, ?)""",
                        (hazard, lvl, raw_lbl, obs, now_ts),
                    )
                continue

            if prev is None or int(prev["active"]) == 0:
                events_to_send.append(
                    {
                        "kind": "kma",
                        "hazard": hazard,
                        "new_level": lvl,
                        "new_active": 1,
                        "raw_label": raw_lbl,
                        "observed_at": obs,
                        "is_followup": False,
                        "category": "재난·기상특보",
                        "title": f"과천시 {raw_lbl} 발효",
                        "summary": f"기상청이 경기도 과천시 지역에 {raw_lbl}를 발효했습니다. 외출 및 안전 관리에 유의하시기 바랍니다.",
                        "published_kst": obs,
                        "source": "기상청 공식 특보",
                        "link": link,
                    }
                )
            elif prev["level"] != lvl:
                events_to_send.append(
                    {
                        "kind": "kma",
                        "hazard": hazard,
                        "new_level": lvl,
                        "new_active": 1,
                        "raw_label": raw_lbl,
                        "observed_at": obs,
                        "is_followup": True,
                        "category": "재난·기상특보",
                        "title": f"과천시 {hazard} 특보 변경 ({prev['level']} → {lvl})",
                        "summary": f"경기도 과천시 {hazard} 특보가 기존 {prev['level']}에서 {lvl}로 변경 발효되었습니다.",
                        "published_kst": obs,
                        "source": "기상청 공식 특보",
                        "link": link,
                    }
                )

        # Check previously active warnings that were lifted (해제)
        for hazard, prev in prev_rows.items():
            if int(prev["active"]) == 1 and hazard not in current:
                if seeded_mode:
                    with closing(self._connect()) as db, db:
                        db.execute("UPDATE kma_warnings SET active=0, updated_at=? WHERE hazard=?", (now_ts, hazard))
                    continue
                events_to_send.append(
                    {
                        "kind": "kma",
                        "hazard": hazard,
                        "new_level": prev["level"],
                        "new_active": 0,
                        "raw_label": prev["raw_label"],
                        "observed_at": obs,
                        "is_followup": True,
                        "category": "재난·기상특보",
                        "title": f"과천시 {prev['raw_label']} 해제",
                        "summary": f"경기도 과천시에 발효 중이던 {prev['raw_label']}가 해제되었습니다.",
                        "published_kst": obs,
                        "source": "기상청 공식 특보",
                        "link": f"https://www.kma.go.kr/w/index.do#dong/{GWACHEON_KMA_CODE}",
                    }
                )

        if not dry_run and not seeded_mode:
            # State updates are persisted only after send attempt in check_once()
            pass
        return events_to_send

    def check_once(self, *, dry_run: bool = False, max_send_per_run: int = 4) -> dict[str, Any]:
        """Run one poll cycle: filter, deduplicate, detect follow-ups, and send only confirmed new alerts."""
        now_ts = self.clock()
        first_boot = not self._is_seeded()
        stats: dict[str, Any] = {
            "first_boot_seed": first_boot,
            "fetched_total": 0,
            "accepted": 0,
            "filtered_out": 0,
            "duplicates_skipped": 0,
            "seeded": 0,
            "sent": 0,
            "followups_sent": 0,
            "failed": 0,
            "preview": [],
        }

        kma_events = self._process_kma_warnings(seeded_mode=(first_boot and not dry_run), dry_run=dry_run, now_ts=now_ts)

        raw_items: list[dict[str, Any]] = []
        try:
            raw_items.extend(self.gccity_fetcher() or [])
        except Exception as exc:
            LOGGER.warning("과천시청 수집 격리 오류(%s)", type(exc).__name__)
        try:
            raw_items.extend(self.news_fetcher() or [])
        except Exception as exc:
            LOGGER.warning("과천 언론 수집 격리 오류(%s)", type(exc).__name__)

        stats["fetched_total"] = len(raw_items)

        pending_alerts: list[dict[str, Any]] = list(kma_events)
        batch_incidents: dict[str, str] = {}

        for item in raw_items:
            accepted, category, _reason = classify_gwacheon_alert(
                item.get("title", ""),
                item.get("summary", ""),
                source=item.get("source", ""),
                board_category=item.get("board_category", ""),
                official=bool(item.get("official", False)),
            )
            if not accepted:
                stats["filtered_out"] += 1
                continue
            stats["accepted"] += 1

            item_id = str(item.get("item_id") or hashlib.sha256(str(item.get("link") or item.get("title")).encode()).hexdigest()[:16])
            day_hint = str(item.get("day_hint") or datetime.fromtimestamp(now_ts, tz=KST).strftime("%Y-%m-%d"))
            # Ignore stale pinned notices older than 7 days for live breaking alerts (still allowed in first-boot seed)
            if not first_boot and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_hint):
                try:
                    item_day = datetime.strptime(day_hint, "%Y-%m-%d").replace(tzinfo=KST).date()
                    today_d = datetime.fromtimestamp(now_ts, tz=KST).date()
                    if (today_d - item_day).days > 7:
                        stats["filtered_out"] += 1
                        continue
                except ValueError:
                    pass
            inc_key = build_incident_key(category, item["title"], day_hint=day_hint)
            status_tag = detect_status_tag(f"{item['title']} {item.get('summary', '')}")
            content_hash = hashlib.sha256(f"{category}|{item['title']}|{status_tag}".encode("utf-8")).hexdigest()[:20]

            # Dedup within the same batch across multiple news outlets
            if batch_incidents.get(inc_key) == status_tag:
                stats["duplicates_skipped"] += 1
                continue

            with closing(self._connect()) as db:
                by_id = db.execute("SELECT 1 FROM alerts WHERE item_id=?", (item_id,)).fetchone()
                if by_id is not None:
                    stats["duplicates_skipped"] += 1
                    continue
                prior_inc = db.execute(
                    """SELECT status_tag, delivery_status FROM alerts
                       WHERE incident_key=? AND first_seen_at >= ?
                       ORDER BY first_seen_at DESC LIMIT 1""",
                    (inc_key, now_ts - 7 * 86400.0),
                ).fetchone()

            is_followup = False
            if prior_inc is not None:
                prev_tag = str(prior_inc["status_tag"])
                # Same incident with same status -> duplicate! Only allow material follow-up change!
                if status_tag == prev_tag or status_tag == "initial":
                    stats["duplicates_skipped"] += 1
                    continue
                is_followup = True

            batch_incidents[inc_key] = status_tag

            if first_boot and not dry_run:
                with closing(self._connect()) as db, db:
                    db.execute(
                        """INSERT OR IGNORE INTO alerts
                           (item_id, incident_key, category, source, title, summary, published_kst, link, status_tag, content_hash, delivery_status, first_seen_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'seeded', ?)""",
                        (
                            item_id, inc_key, category, item.get("source", ""),
                            item["title"], item.get("summary", ""), item.get("published_kst", "미확인"),
                            item.get("link", ""), status_tag, content_hash, now_ts,
                        ),
                    )
                stats["seeded"] += 1
                continue

            pending_alerts.append(
                {
                    "kind": "item",
                    "item_id": item_id,
                    "incident_key": inc_key,
                    "status_tag": status_tag,
                    "content_hash": content_hash,
                    "is_followup": is_followup,
                    "category": category,
                    "title": item["title"],
                    "summary": item.get("summary", ""),
                    "published_kst": item.get("published_kst", "미확인"),
                    "source": item.get("source", "미확인"),
                    "link": item.get("link", ""),
                }
            )

        if first_boot and not dry_run:
            self._mark_seeded(now_ts)
            return stats

        # Format & deliver (or preview in dry_run)
        token, gid = self._credentials()
        cfg_ok, cfg_reason = validate_telegram_group_config(token, gid)

        for ev in pending_alerts[:max_send_per_run]:
            msg = format_gwacheon_alert_message(
                category=ev["category"],
                title=ev["title"],
                summary=ev["summary"],
                published_kst=ev["published_kst"],
                source=ev["source"],
                link=ev["link"],
                is_followup=ev["is_followup"],
            )
            if dry_run:
                stats["preview"].append(msg)
                continue

            if not cfg_ok:
                stats["failed"] += 1
                LOGGER.warning("과천 속보 발송 설정 보류: %s", cfg_reason)
                continue

            outcome, mid, retry_after, detail = self.sender(token, gid, msg)
            if outcome == "retry":
                time.sleep(min(10.0, float(retry_after or 3.0)))
                outcome, mid, _, detail = self.sender(token, gid, msg)

            if outcome == "sent":
                stats["sent"] += 1
                if ev["is_followup"]:
                    stats["followups_sent"] += 1
                with closing(self._connect()) as db, db:
                    if ev["kind"] == "kma":
                        db.execute(
                            """INSERT OR REPLACE INTO kma_warnings(hazard, level, active, raw_label, observed_at, updated_at)
                               VALUES (?, ?, ?, ?, ?, ?)""",
                            (ev["hazard"], ev["new_level"], ev["new_active"], ev["raw_label"], ev["observed_at"], self.clock()),
                        )
                    else:
                        db.execute(
                            """INSERT OR REPLACE INTO alerts
                               (item_id, incident_key, category, source, title, summary, published_kst, link, status_tag, content_hash, delivery_status, first_seen_at, sent_at, telegram_message_id, last_error)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'sent', ?, ?, ?, NULL)""",
                            (
                                ev["item_id"], ev["incident_key"], ev["category"], ev["source"],
                                ev["title"], ev["summary"], ev["published_kst"], ev["link"],
                                ev["status_tag"], ev["content_hash"], now_ts, self.clock(), mid,
                            ),
                        )
            else:
                stats["failed"] += 1
                LOGGER.warning("과천 속보 발송 실패(%s): %s", ev["title"][:30], sanitize_text(detail))

        return stats


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT_DIR / ".env", override=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Independent Gwacheon-si breaking news/disaster watcher")
    parser.add_argument("--dry-run", action="store_true", help="Poll and print matched breaking alerts without sending.")
    parser.add_argument("--seed-only", action="store_true", help="Seed current items/warnings into DB without sending.")
    parser.add_argument("--send", action="store_true", help="Poll and send only confirmed new alerts to approved group.")
    args = parser.parse_args(argv)

    watcher = GwacheonAlertWatcher()
    if args.seed_only:
        res = watcher.check_once(dry_run=False)
        print(json.dumps({k: v for k, v in res.items() if k != "preview"}, ensure_ascii=False))
        return 0

    if args.send:
        res = watcher.check_once(dry_run=False)
        summary = {k: v for k, v in res.items() if k != "preview"}
        if res["sent"] or res["failed"] or res["first_boot_seed"]:
            LOGGER.info("과천시 속보 감시 결과: %s", json.dumps(summary, ensure_ascii=False))
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if res["failed"] == 0 else 1

    # Default or --dry-run
    res = watcher.check_once(dry_run=True)
    print(json.dumps({k: v for k, v in res.items() if k != "preview"}, ensure_ascii=False))
    for i, msg in enumerate(res["preview"], 1):
        print(f"\n========== PREVIEW {i}/{len(res['preview'])} ==========")
        print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
