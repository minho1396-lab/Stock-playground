"""Unit tests for the independent Gwacheon-si breaking alert watcher."""

from __future__ import annotations

import pytest

import gwacheon_alert_watcher as gaw

VALID_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"
VALID_GROUP_ID = "-1001234567890"
PERSONAL_CHAT_ID = "987654321"


def test_precision_filter_accepts_urgent_and_rejects_promo_events_rumors():
    # Accepted urgent items
    ok1, cat1, _ = gaw.classify_gwacheon_alert("과천대로 관문사거리 인근 상수도 파열로 단수 및 2개 차로 통제", source="연합뉴스")
    assert ok1 is True and cat1 in {"재난·기상특보", "교통 통제·사고", "단수·정전·인프라"}

    ok2, cat2, _ = gaw.classify_gwacheon_alert("지하철 4호선 과천선 열차 지연 및 일부 구간 운행 중단", source="KBS")
    assert ok2 is True and cat2 == "교통 통제·사고"

    ok3, cat3, _ = gaw.classify_gwacheon_alert("과천시 갈현동 일대 정전 발생 긴급 복구 중", source="과천시청", official=True)
    assert ok3 is True and cat3 == "단수·정전·인프라"

    ok4, cat4, _ = gaw.classify_gwacheon_alert("위례과천선 의왕 연장, 제5차 국가철도망 구축계획에 최종 반영", source="과천시청", official=True)
    assert ok4 is True and cat4 == "주요 지역 정책·생활"

    # Rejected: promotional PR, simple events, hiring, educational guides, out-of-scope, untrusted rumor
    reject_cases = [
        ("2027년 다함께돌봄센터 신규 이용아동 모집공고", "과천시청", "보건.복지", True),
        ("정보과학도서관 작가와의 만남 개최", "과천시청", "문화.행사", True),
        ("겨울철 자연재난 대비 국민행동요령 등 홍보", "과천시청", "행정.공지", True),
        ("과천시 원문동 이웃돕기 성금 111만원 기부받아", "과천시청", "보도자료", True),
        ("과천시 새해 첫날 공영주차장 46곳 무료 개방", "과천시청", "보도자료", True),
        ("과천시 한파 대비 예방 홍보 캠페인 개최", "경기일보", "", False),
        ("과천시, 한파 취약계층에 방한용품 키트 1,000개 지원", "과천시청", "보도자료", True),
        ("강남역 인근 도로 통제 발생", "연합뉴스", "", False),  # out of Gwacheon scope
        ("과천 정전 났다는 소문이 있네요", "네이버카페익명", "", False),  # untrusted source
    ]
    for title, src, bcat, off in reject_cases:
        ok, _, _ = gaw.classify_gwacheon_alert(title, source=src, board_category=bcat, official=off)
        assert ok is False, f"Should have rejected: {title}"


def test_first_boot_seeds_silently_then_dedups_and_sends_only_new_and_material_followups(tmp_path):
    db_path = tmp_path / "gwacheon.sqlite3"
    sent_msgs: list[tuple[str, str]] = []

    def fake_send(token: str, gid: str, text: str):
        sent_msgs.append((gid, text))
        return "sent", 700 + len(sent_msgs), None, "ok"

    now = [1_798_900_000.0]
    kma_state = {
        "ok": True,
        "observed_at": "01.02.(토) 14:50 KST",
        "warnings": {"한파": {"hazard": "한파", "level": "주의보", "raw_label": "한파 주의보", "observed_at": "01.02.(토) 14:50 KST", "link": "https://kma.go.kr/test"}},
    }
    gccity_items = [
        {
            "item_id": "gccity:press:2716",
            "source": "과천시청 보도자료",
            "official": True,
            "board_category": "보도자료",
            "title": "위례과천선 의왕 연장, 제5차 국가철도망 구축계획에 최종 반영",
            "summary": "위례과천선 의왕 연장이 국가철도망 구축계획에 최종 반영되었습니다.",
            "published_kst": "2026-12-30 (발표일)",
            "day_hint": "2026-12-30",
            "link": "https://www.gccity.go.kr/portal/newsList/view.do?mId=0301140100&idx=2716",
        }
    ]
    news_items: list[dict] = []

    watcher = gaw.GwacheonAlertWatcher(
        db_path=db_path,
        token=VALID_TOKEN,
        group_chat_id=VALID_GROUP_ID,
        sender=fake_send,
        kma_fetcher=lambda: kma_state,
        gccity_fetcher=lambda: list(gccity_items),
        news_fetcher=lambda: list(news_items),
        clock=lambda: now[0],
    )

    # 1) First boot: seeds existing KMA warning & official press item with ZERO Telegram messages
    r0 = watcher.check_once()
    assert r0["first_boot_seed"] is True
    assert r0["seeded"] == 1
    assert r0["sent"] == 0
    assert sent_msgs == []

    # 2) Same state polled again -> 0 messages sent
    now[0] += 600
    r1 = watcher.check_once()
    assert r1["first_boot_seed"] is False
    assert r1["sent"] == 0
    assert r1["duplicates_skipped"] == 1

    # 3) New breaking incident reported by TWO outlets simultaneously -> only 1 alert sent (deduped!)
    now[0] += 600
    news_items.extend(
        [
            {
                "item_id": "news:out1",
                "source": "연합뉴스",
                "official": False,
                "title": "과천대로 관문사거리 인근 상수도 파열로 도로 통제",
                "summary": "관문사거리 방향 2개 차로가 긴급 통제 중입니다.",
                "published_kst": "2027.01.02 15:10 KST",
                "day_hint": "2027-01-02",
                "link": "https://example.com/yna-water",
            },
            {
                "item_id": "news:out2",
                "source": "경기일보",
                "official": False,
                "title": "과천대로 관문사거리 상수도 파열 도로 통제 발생",
                "summary": "상수도관 파열로 부분 통제되고 있습니다.",
                "published_kst": "2027.01.02 15:12 KST",
                "day_hint": "2027-01-02",
                "link": "https://example.com/ki-water",
            },
        ]
    )
    r2 = watcher.check_once()
    assert r2["sent"] == 1
    assert r2["duplicates_skipped"] >= 1
    assert "🚨 [과천시 속보 | 교통 통제·사고]" in sent_msgs[-1][1] or "🚨 [과천시 속보 | 단수·정전·인프라]" in sent_msgs[-1][1]
    assert "https://example.com/yna-water" in sent_msgs[-1][1]

    # 4) Material follow-up: 통제 해제 / 복구 완료 + KMA 한파 주의보 → 경보 격상
    now[0] += 1800
    kma_state["warnings"]["한파"]["level"] = "경보"
    kma_state["warnings"]["한파"]["raw_label"] = "한파 경보"
    news_items.append(
        {
            "item_id": "news:out3",
            "source": "연합뉴스",
            "official": False,
            "title": "과천대로 관문사거리 상수도 파열 복구 완료 및 통제 해제",
            "summary": "긴급 복구 완료로 전 차로 통행이 재개되었습니다.",
            "published_kst": "2027.01.02 15:40 KST",
            "day_hint": "2027-01-02",
            "link": "https://example.com/yna-water-resolved",
        }
    )
    r3 = watcher.check_once()
    assert r3["sent"] == 2
    assert r3["followups_sent"] == 2
    recent_texts = "\n".join(m[1] for m in sent_msgs[-2:])
    assert "후속 업데이트" in recent_texts
    assert "주의보 → 경보" in recent_texts
    assert "복구 완료" in recent_texts

    # 5) KMA warning lifted (해제) -> 1 follow-up alert
    now[0] += 3600
    kma_state["warnings"] = {}
    r4 = watcher.check_once()
    assert r4["sent"] == 1 and r4["followups_sent"] == 1
    assert "한파 경보 해제" in sent_msgs[-1][1]

    # 6) Positive personal chat ID is strictly rejected (group chat only)
    bad = gaw.GwacheonAlertWatcher(
        db_path=tmp_path / "bad.sqlite3",
        token=VALID_TOKEN,
        group_chat_id=PERSONAL_CHAT_ID,
        kma_fetcher=lambda: {"ok": False, "warnings": {}},
        gccity_fetcher=lambda: [],
        news_fetcher=lambda: [news_items[0]],
    )
    bad._mark_seeded(now[0])
    r_bad = bad.check_once()
    assert r_bad["sent"] == 0 and r_bad["failed"] == 1
