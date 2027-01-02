"""Global pytest isolation fixtures preventing synthetic tests from touching production data."""

from __future__ import annotations

from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def _isolate_production_swing_lab_and_telegram_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect swing_lab.LAB to a per-test tmp_path and clear Telegram env secrets for every test.

    Without this global guard, trader unit tests that call `update_account()` (which invokes
    `lab.annotate()`, `lab.archive()`, `lab.link_fill()`, `lab.record_candidate_event()`) would
    write synthetic `fixture` rows (e.g. KRW-ETH 12,345원, 005930 1,000원) directly into the
    live production SQLite database `data/swing_lab/paper.sqlite3`.
    """
    import swing_lab as lab

    isolated_lab = tmp_path / "_isolated_swing_lab"
    monkeypatch.setattr(lab, "LAB", isolated_lab)
    lab._INITIALIZED_DBS.discard(str((isolated_lab / "paper.sqlite3").resolve()))
    monkeypatch.setenv("GPT_SHADOW_LEDGER_PATH", str(tmp_path / "_isolated_gpt_ledger.json"))

    for key in (
        "TELEGRAM_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_GROUP_CHAT_ID",
        "TELEGRAM_NOTIFIER_DB_PATH",
    ):
        monkeypatch.delenv(key, raising=False)
