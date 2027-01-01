"""Persistent server-side brute-force protection and security audit log.

Prevents session-reset brute-force attacks against APP_ACCESS_PASSWORD and
APP_ADMIN_PIN by persisting failure counts and exponential lockouts on disk
with file locking and strict 0600 permissions on POSIX systems.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Generator
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")
DEFAULT_SECURITY_STATE_PATH = Path(__file__).resolve().parent / "data" / "security_state.json"
DEFAULT_SECURITY_AUDIT_PATH = Path(__file__).resolve().parent / "data" / "security_audit.jsonl"

MAX_AUTH_ATTEMPTS = 5
LOCKOUT_STAGES_SECONDS: tuple[int, ...] = (300, 900, 1800)  # 5m -> 15m -> 30m
MAX_AUDIT_EVENTS = 500


@contextmanager
def _file_lock(path: Path) -> Generator[None, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _restrict_posix_mode(path: Path, mode: int = 0o600) -> None:
    if os.name != "nt":
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def _load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {"scopes": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("scopes", {})
            return data
    except Exception:
        pass
    return {"scopes": {}}


def _save_state(state: dict[str, Any], state_path: Path) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=state_path.parent,
            prefix=f".{state_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            temp_path = tmp.name
            json.dump(state, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        _restrict_posix_mode(Path(temp_path), 0o600)
        os.replace(temp_path, state_path)
        _restrict_posix_mode(state_path, 0o600)
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def check_auth_lockout(
    scope: str = "dashboard_login",
    *,
    now: float | None = None,
    state_path: Path = DEFAULT_SECURITY_STATE_PATH,
) -> tuple[bool, int]:
    """Return (is_locked, remaining_seconds) for the given auth scope."""
    now_ts = time.time() if now is None else float(now)
    path = Path(state_path)
    if not path.exists():
        return False, 0
    state = _load_state(path)
    entry = (state.get("scopes") or {}).get(scope) or {}
    until = float(entry.get("locked_until", 0.0) or 0.0)
    if now_ts < until:
        return True, max(1, int(until - now_ts + 0.999))
    return False, 0


def record_auth_failure(
    scope: str = "dashboard_login",
    *,
    max_attempts: int = MAX_AUTH_ATTEMPTS,
    now: float | None = None,
    state_path: Path = DEFAULT_SECURITY_STATE_PATH,
    audit_path: Path = DEFAULT_SECURITY_AUDIT_PATH,
) -> dict[str, Any]:
    """Increment persistent failure count; trigger escalating lockout on threshold."""
    now_ts = time.time() if now is None else float(now)
    path = Path(state_path)
    with _file_lock(path):
        state = _load_state(path)
        scopes = state.setdefault("scopes", {})
        entry = scopes.setdefault(scope, {"fails": 0, "lockout_level": 0, "locked_until": 0.0})
        if now_ts < float(entry.get("locked_until", 0.0)):
            rem = max(1, int(float(entry["locked_until"]) - now_ts + 0.999))
            return {"locked": True, "remaining_sec": rem, "fails": int(entry.get("fails", 0)), "max_attempts": max_attempts}

        fails = int(entry.get("fails", 0)) + 1
        entry["fails"] = fails
        entry["last_fail_ts"] = now_ts
        locked = False
        remaining_sec = 0
        if fails >= max_attempts:
            level = int(entry.get("lockout_level", 0))
            duration = LOCKOUT_STAGES_SECONDS[min(level, len(LOCKOUT_STAGES_SECONDS) - 1)]
            entry["locked_until"] = now_ts + duration
            entry["lockout_level"] = min(level + 1, len(LOCKOUT_STAGES_SECONDS) - 1)
            entry["fails"] = 0
            locked = True
            remaining_sec = duration
        _save_state(state, path)

    if locked:
        append_security_event(
            f"{scope.upper()}_LOCKOUT",
            f"연속 {max_attempts}회 인증 실패 — {remaining_sec // 60}분간 서버 단위 잠금 발동",
            severity="CRITICAL",
            audit_path=audit_path,
        )
    else:
        append_security_event(
            f"{scope.upper()}_FAIL",
            f"인증 실패 ({fails}/{max_attempts})",
            severity="WARNING",
            audit_path=audit_path,
        )
    return {"locked": locked, "remaining_sec": remaining_sec, "fails": fails, "max_attempts": max_attempts}


def reset_auth_failures(
    scope: str = "dashboard_login",
    *,
    state_path: Path = DEFAULT_SECURITY_STATE_PATH,
) -> None:
    """Clear persistent failure & lockout counters after successful authentication."""
    path = Path(state_path)
    with _file_lock(path):
        state = _load_state(path)
        scopes = state.setdefault("scopes", {})
        scopes[scope] = {"fails": 0, "lockout_level": 0, "locked_until": 0.0}
        _save_state(state, path)


def append_security_event(
    event_type: str,
    detail: str,
    *,
    severity: str = "INFO",
    audit_path: Path = DEFAULT_SECURITY_AUDIT_PATH,
) -> dict[str, Any]:
    """Append a structured, secret-free security audit entry to disk."""
    entry = {
        "timestamp": datetime.now(KST).isoformat(timespec="seconds"),
        "severity": severity.upper(),
        "event": event_type.strip().upper(),
        "detail": str(detail).strip()[:240],
    }
    path = Path(audit_path)
    with _file_lock(path):
        lines: list[str] = []
        if path.exists():
            try:
                lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            except Exception:
                lines = []
        lines.append(json.dumps(entry, ensure_ascii=False))
        trimmed = "\n".join(lines[-MAX_AUDIT_EVENTS:]) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(trimmed)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _restrict_posix_mode(path, 0o600)
    return entry


def get_recent_security_events(
    limit: int = 20,
    *,
    audit_path: Path = DEFAULT_SECURITY_AUDIT_PATH,
) -> list[dict[str, Any]]:
    """Read latest security audit events (newest first)."""
    path = Path(audit_path)
    if not path.exists():
        return []
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except Exception:
        return []
    events: list[dict[str, Any]] = []
    for ln in reversed(lines[-max(1, limit):]):
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                events.append(obj)
        except Exception:
            continue
    return events
