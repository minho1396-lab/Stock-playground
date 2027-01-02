"""Isolated tests for shared unified home 3-card PNG generator, 09:00 auto-push, command replies, and text fallback."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image
import pytest

import telegram_fill_notifier as tfn
import unified_home_image as uhi

KST = ZoneInfo("Asia/Seoul")
VALID_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"
VALID_CHAT_ID = "987654321"
VALID_GROUP_ID = "-1001234567890"


@pytest.fixture(autouse=True)
def _clean_tg_env(monkeypatch):
    for key in ("TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_GROUP_CHAT_ID", "TELEGRAM_NOTIFIER_DB_PATH"):
        monkeypatch.delenv(key, raising=False)


def _sample_ledgers() -> dict[str, dict]:
    return {
        "KRX": {
            "initial_capital": 10_000_000.0,
            "cash": 7_500_000.0,
            "holdings": {
                "009420": {"ticker": "009420", "name": "한올바이오파마", "shares": 30, "buy_price": 61_743.0, "current_price": 65_800.0},
                "005930": {"ticker": "005930", "name": "삼성전자", "shares": 10, "buy_price": 70_000.0, "current_price": 68_400.0},
            },
            "history": [{"date": f"202612{i:02d}", "return_pct": (i - 10) * 0.2} for i in range(1, 16)],
            "session": {"checked": "2027-01-02T15:30:00+09:00", "scan_note": "ADMIN_INTERNAL_LOG_DO_NOT_SHOW"},
            "ai_decisions": [{"reason": "SECRET_ADMIN_REASON"}],
            "broker_orders": [{"api_key": "SHOULD_NEVER_LEAK"}],
        },
        "US": {
            "initial_capital": 10_000.0,
            "cash": 7_900.0,
            "holdings": {
                "TSLA": {"ticker": "TSLA", "name": "테슬라", "shares": 5.0, "buy_price": 420.0, "current_price": 448.5},
            },
            "history": [{"date": f"202612{i:02d}", "return_pct": 0.4 + i * 0.1} for i in range(1, 16)],
            "session": {"quotes_at": "2027-01-02T06:00:00+09:00"},
        },
        "UPBIT": {
            "initial_capital": 10_000_000.0,
            "cash": 10_000_000.0,
            "holdings": {},
            "history": [{"date": f"202612{i:02d}", "return_pct": 0.0} for i in range(1, 10)],
            "session": {"checked": "2027-01-02T08:59:00+09:00"},
        },
    }


def _write_ledgers(data_dir: Path, ledgers: dict[str, dict]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for mkt, payload in ledgers.items():
        (data_dir / tfn.DEFAULT_LEDGER_FILES[mkt]).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )


def test_unified_home_card_data_excludes_admin_info_and_renders_valid_png(tmp_path):
    ledgers = _sample_ledgers()
    now = datetime(2027, 1, 2, 9, 0, tzinfo=KST)

    data = uhi.build_unified_home_card_data(ledgers, now=now)
    assert data["rendered_at"] == "2027.01.02 09:00 KST"
    assert [c["market"] for c in data["cards"]] == ["KRX", "US", "UPBIT"]

    # Strictly verify NO admin/internal/cash fields are exposed in card snapshot
    serialized = json.dumps(data, ensure_ascii=False)
    for forbidden in ("ADMIN_INTERNAL_LOG", "SECRET_ADMIN_REASON", "SHOULD_NEVER_LEAK", "cash", "quota", "admin", "pin"):
        assert forbidden not in serialized

    kr, us, coin = data["cards"]
    assert kr["return_pct"] == pytest.approx(1.58, abs=0.05)
    assert len(kr["holdings"]) == 2
    assert kr["updated_at"] == "27.01.02 15:30 KST"
    assert us["holdings"][0]["ticker"] == "TSLA"
    assert coin["holdings"] == []

    # Render PNG and verify valid image dimensions & persistence
    out_file = tmp_path / "home.png"
    png_bytes = uhi.render_unified_home_image(ledgers, now=now, output_path=out_file)
    assert png_bytes.startswith(b"\x89PNG")
    assert out_file.read_bytes() == png_bytes
    with Image.open(BytesIO(png_bytes)) as im:
        assert im.format == "PNG"
        assert im.width == 1024
        assert im.height == 1536


def test_missing_korean_font_raises_for_clean_text_fallback(monkeypatch):
    monkeypatch.setattr(uhi, "find_korean_font_paths", lambda: (None, None))
    with pytest.raises(RuntimeError, match="한글 폰트"):
        uhi.render_unified_home_image(_sample_ledgers())


def test_shared_image_used_for_commands_and_0900_schedule_with_strict_chat_auth(tmp_path):
    data_dir = tmp_path / "data"
    _write_ledgers(data_dir, _sample_ledgers())
    db_path = tmp_path / "notifier.sqlite3"

    render_calls: list[str] = []
    personal_photos: list[tuple[str, int, str]] = []
    group_photos: list[tuple[str, int, str]] = []
    personal_texts: list[tuple[str, str]] = []
    group_texts: list[tuple[str, str]] = []

    def tracking_renderer(ledgers, *, now=None, output_path=None):
        render_calls.append(str(now))
        return uhi.render_unified_home_image(ledgers, now=now, output_path=output_path)

    def fake_p_photo(tok, cid, png, *, caption=""):
        personal_photos.append((cid, len(png), caption))
        return "sent", 501, None, "ok"

    def fake_g_photo(tok, gid, png, *, caption=""):
        group_photos.append((gid, len(png), caption))
        return "sent", 601, None, "ok"

    def fake_p_text(tok, cid, text):
        personal_texts.append((cid, text))
        return "sent", 701, None, "ok"

    def fake_g_text(tok, gid, text):
        group_texts.append((gid, text))
        return "sent", 801, None, "ok"

    batches = [
        [],  # initial seed
        [
            {"update_id": 10, "message": {"chat": {"id": int(VALID_CHAT_ID), "type": "private"}, "from": {"id": int(VALID_CHAT_ID), "is_bot": False}, "text": "/account"}},
            {"update_id": 11, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": 444, "is_bot": False}, "text": "/status@MMASTRA_bot"}},
            {"update_id": 12, "message": {"chat": {"id": -1009999999999, "type": "supergroup"}, "from": {"id": 555, "is_bot": False}, "text": "/status"}},
            {"update_id": 13, "message": {"chat": {"id": 111222333, "type": "private"}, "from": {"id": 111222333, "is_bot": False}, "text": "계좌현황"}},
        ],
        [
            {"update_id": 14, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": 444, "is_bot": False}, "text": "계좌현황"}},
        ],
    ]

    ts_0900 = datetime(2027, 1, 2, 9, 0, tzinfo=KST).timestamp()
    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        group_chat_id=VALID_GROUP_ID,
        sender=fake_p_text,
        group_sender=fake_g_text,
        photo_sender=fake_p_photo,
        group_photo_sender=fake_g_photo,
        image_renderer=tracking_renderer,
        update_fetcher=lambda _t, _o: batches.pop(0) if batches else [],
        clock=lambda: ts_0900,
    )

    # 1. Strict photo sender validation rejects mismatched chat types
    assert tfn.send_telegram_bot_photo(VALID_TOKEN, VALID_GROUP_ID, b"\x89PNG" + b"0" * 120)[0] == "failed"
    assert tfn.send_telegram_group_photo(VALID_TOKEN, VALID_CHAT_ID, b"\x89PNG" + b"0" * 120)[0] == "failed"

    # 2. Commands (/account in personal, /status in approved group; unauthorized chats blocked!)
    notifier.poll_commands()  # seed offset
    r1 = notifier.poll_commands()
    assert r1["replied"] == 2
    assert r1["group_replied"] == 1
    assert r1["unauthorized"] == 2
    assert len(render_calls) == 1  # shared single render for batch
    assert len(personal_photos) == 1 and personal_photos[0][0] == VALID_CHAT_ID and personal_photos[0][1] > 10_000
    assert len(group_photos) == 1 and group_photos[0][0] == VALID_GROUP_ID and group_photos[0][1] > 10_000
    assert personal_texts == [] and group_texts == []

    # 3. Korean '계좌현황' in approved group also uses shared image generator
    r2 = notifier.poll_commands()
    assert r2["group_replied"] == 1
    assert len(group_photos) == 2
    assert len(render_calls) == 2

    # 4. 09:00 KST scheduled snapshot uses the EXACT same shared renderer & deduplicates per day
    s1 = notifier.send_scheduled_home_snapshot()
    assert s1["image_ok"] is True
    assert s1["personal"]["sent"] is True and s1["personal"]["mode"] == "photo"
    assert s1["group"]["sent"] is True and s1["group"]["mode"] == "photo"
    assert "09시 정기" in personal_photos[-1][2]
    assert len(render_calls) == 3

    # Duplicate 09:00 trigger on same day -> skipped (no re-render, no double push!)
    s2 = notifier.send_scheduled_home_snapshot()
    assert s2["personal"]["sent"] is False and s2["personal"]["detail"] == "already_sent_today"
    assert s2["group"]["sent"] is False and s2["group"]["detail"] == "already_sent_today"
    assert len(render_calls) == 3


def test_image_render_or_upload_failure_falls_back_to_existing_text_response(tmp_path):
    data_dir = tmp_path / "data"
    _write_ledgers(data_dir, _sample_ledgers())
    db_path = tmp_path / "notifier.sqlite3"

    p_texts: list[str] = []
    g_texts: list[str] = []

    def broken_renderer(*_a, **_kw):
        raise RuntimeError("font renderer crash")

    batches = [
        [],
        [
            {"update_id": 1, "message": {"chat": {"id": int(VALID_CHAT_ID), "type": "private"}, "from": {"id": int(VALID_CHAT_ID), "is_bot": False}, "text": "/status"}},
            {"update_id": 2, "message": {"chat": {"id": int(VALID_GROUP_ID), "type": "supergroup"}, "from": {"id": 999, "is_bot": False}, "text": "/account"}},
        ],
    ]
    ts = datetime(2027, 1, 2, 9, 0, tzinfo=KST).timestamp()
    notifier = tfn.TelegramFillNotifier(
        data_dir=data_dir,
        db_path=db_path,
        token=VALID_TOKEN,
        chat_id=VALID_CHAT_ID,
        group_chat_id=VALID_GROUP_ID,
        sender=lambda _t, _c, txt: (p_texts.append(txt) or ("sent", 1, None, "ok")),
        group_sender=lambda _t, _c, txt: (g_texts.append(txt) or ("sent", 2, None, "ok")),
        photo_sender=lambda *_a, **_kw: pytest.fail("photo_sender must not be called when renderer fails"),
        group_photo_sender=lambda *_a, **_kw: pytest.fail("group_photo_sender must not be called when renderer fails"),
        image_renderer=broken_renderer,
        update_fetcher=lambda _t, _o: batches.pop(0) if batches else [],
        clock=lambda: ts,
    )

    # Case A: Image render fails -> commands seamlessly fall back to text
    notifier.poll_commands()
    res = notifier.poll_commands()
    assert res["replied"] == 2 and res["group_replied"] == 1
    assert len(p_texts) == 1 and "📊 민호뷰 모의투자 계좌현황" in p_texts[0]
    assert len(g_texts) == 1 and "📊 민호뷰 모의투자 계좌현황" in g_texts[0]

    # Case B: 09:00 auto-snapshot when renderer fails -> seamlessly falls back to text
    s_fail = notifier.send_scheduled_home_snapshot()
    assert s_fail["image_ok"] is False
    assert s_fail["personal"]["sent"] is True and s_fail["personal"]["mode"] == "text_fallback"
    assert s_fail["group"]["sent"] is True and s_fail["group"]["mode"] == "text_fallback"
    assert len(p_texts) == 2 and len(g_texts) == 2

    # Case C: Renderer succeeds, but Telegram sendPhoto fails -> seamlessly falls back to text!
    notifier.image_renderer = uhi.render_unified_home_image
    notifier.photo_sender = lambda *_a, **_kw: ("failed", None, None, "HTTP 400: bad photo")
    notifier.group_photo_sender = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("upload boom"))
    s_up_fail = notifier.send_scheduled_home_snapshot(force=True)
    assert s_up_fail["image_ok"] is True
    assert s_up_fail["personal"]["sent"] is True and s_up_fail["personal"]["mode"] == "text_fallback"
    assert s_up_fail["group"]["sent"] is True and s_up_fail["group"]["mode"] == "text_fallback"
    assert len(p_texts) == 3 and len(g_texts) == 3


def test_mobile_card_labels_and_overflow(monkeypatch):
    ledgers = _sample_ledgers()
    ledgers["KRX"]["holdings"] = {
        str(i): dict(name="아주긴종목명"*10, shares=1, buy_price=10, current_price=9)
        for i in range(9)
    }
    labels = []
    original = uhi.ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):
        labels.append(text)
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(uhi.ImageDraw.ImageDraw, "text", capture)
    uhi.render_unified_home_image(ledgers)
    assert "민호봇 통합현황" in labels and "외 3종목" in labels
    assert all(code in labels for code in ("KRX", "US", "UPBIT"))
    assert not any("PAPER" in t or "모의투자" in t for t in labels)
    assert labels.count("보유종목 없음")==1
    for scheduled in (False, True):
        assert "가상계좌" in tfn.format_home_image_caption(scheduled=scheduled)
