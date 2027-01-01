"""Independent research queue. No account imports or trading callbacks."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PROMPT = "입력은 시세 자료입니다. 수치에 근거한 위험 요인 한 문장만 한국어로 답하세요. 매매 지시는 금지합니다."
VERSION = "risk-v1-" + hashlib.sha256(PROMPT.encode()).hexdigest()[:12]
MODEL = "gemini-2.5-flash-lite"
MARKETS = {"KRX": r"[0-9]{6}", "US": r"[A-Z][A-Z0-9.-]{0,14}", "UPBIT": r"KRW-[A-Z0-9]{1,15}"}
FIELDS = {"price", "volume", "rsi", "atr", "volume_ratio", "return_pct", "stop", "target"}
TTL, MAX_TRIES, LEASE = 300, 3, 30
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, market TEXT, ticker TEXT, quote REAL, fingerprint TEXT,
 model TEXT, version TEXT, evidence TEXT, requested REAL, expires REAL,
 status TEXT, due REAL, attempts INTEGER DEFAULT 0, finished REAL, note TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS attempts(
 id TEXT, seq INTEGER, started REAL, ended REAL, ms REAL, status TEXT,
 inputs INTEGER, outputs INTEGER, usd REAL, PRIMARY KEY(id,seq));
CREATE INDEX IF NOT EXISTS by_start ON attempts(started);
CREATE INDEX IF NOT EXISTS by_due ON jobs(status,due);
CREATE TABLE IF NOT EXISTS requests(
 decision TEXT PRIMARY KEY, id TEXT, at REAL, reused INTEGER,
 cutoff REAL, verdict TEXT, used INTEGER);
CREATE TABLE IF NOT EXISTS cooldown(until_ts REAL);
"""


def canonical(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def identity(snapshot, now):
    market, ticker = snapshot["market"], snapshot["ticker"]
    if market not in MARKETS or not re.fullmatch(MARKETS[market], ticker):
        raise ValueError("invalid market or ticker")
    quote = datetime.fromisoformat(snapshot["quote_at"].replace("Z", "+00:00"))
    if quote.tzinfo is None or not 0 <= now - quote.timestamp() < TTL:
        raise ValueError("missing timezone, future or stale quote")
    evidence = snapshot["evidence"]
    if not isinstance(evidence, dict) or set(evidence) - FIELDS or "price" not in evidence:
        raise ValueError("numeric evidence required")
    if not all(type(v) in (float, int) and math.isfinite(v) for v in evidence.values()) or evidence["price"] <= 0:
        raise ValueError("invalid input")
    # Derivatives must come from the same point-in-time snapshot as the quote.
    if set(snapshot) != {"market","ticker","quote_at","evidence"}:
        raise ValueError("unexpected snapshot metadata")
    return market, ticker, quote.timestamp(), digest(evidence)


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)


def available(db, key, cutoff):
    row = db.execute("""SELECT note FROM jobs WHERE id=? AND status='done'
        AND quote<=? AND requested<=? AND finished<=? AND expires>?""", (key, cutoff, cutoff, cutoff, cutoff)).fetchone()
    return row[0] if row else None


class Queue:
    def __init__(self, path, *, clock=time.time, rpm=2, daily=10, jitter=random.uniform):
        if type(rpm) is not int or type(daily) is not int or min(rpm, daily) <= 0:
            raise ValueError("positive caps required")
        self.path = Path(path)
        self.clock, self.rpm, self.daily, self.jitter = clock, rpm, daily, jitter
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(SCHEMA)

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            yield db

    def submit(self, decision, snapshot, model=MODEL, version=VERSION, *, verdict=None):
        if not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,96}", decision):
            raise ValueError("paper decision identifier required")
        if verdict is not None and verdict not in ("approve", "hold", "reject"):
            raise ValueError("invalid paper verdict")
        with self.transaction() as db:
            now = self.clock()
            fields = identity(snapshot, now)
            key = digest([*fields, model, version])
            old = db.execute("SELECT id, verdict FROM requests WHERE decision=?", (decision,)).fetchone()
            if old and old[0] != key:
                raise ValueError("decision already bound")
            db.execute("""INSERT OR IGNORE INTO jobs
                (id,market,ticker,quote,fingerprint,model,version,evidence,requested,expires,status,due)
                VALUES(?,?,?,?,?,?,?,?,?,?,'pending',?)""",
                (key, *fields, model, version, canonical(snapshot["evidence"]), now, fields[2]+TTL, now))
            hit = available(db, key, now)
            db.execute("INSERT OR IGNORE INTO requests(decision,id,at,reused) VALUES(?,?,?,?)",
                       (decision, key, now, int(hit is not None)))
            if verdict is not None:
                if old and old[1] != verdict:
                    raise ValueError("cannot revise a recorded decision")
                if not old:
                    db.execute("UPDATE requests SET cutoff=?,verdict=?,used=0 WHERE decision=?",
                               (now, verdict, decision))
            return key

    def seal(self, decision, verdict, used_key=None):
        """Freeze a paper decision once. Do not infer use from availability."""
        if verdict not in ("approve", "hold", "reject"):
            raise ValueError("paper verdict required")
        with self.transaction() as db:
            now = self.clock()
            row = db.execute("SELECT * FROM requests WHERE decision=?", (decision,)).fetchone()
            if not row or row["cutoff"] is not None or now < row["at"]:
                raise ValueError("unknown or sealed decision")
            if used_key is not None and (used_key != row["id"] or not available(db, used_key, now)):
                raise ValueError("no eligible advice")
            db.execute("UPDATE requests SET cutoff=?,verdict=?,used=? WHERE decision=?",
                       (now, verdict, int(used_key is not None), decision))

    def claim(self):
        with self.transaction() as db:
            now = self.clock()
            # Delivery is ambiguous after worker loss. Keep the reservation and never replay it.
            db.execute("UPDATE attempts SET status='unknown' WHERE status='running' AND started<=?", (now-LEASE,))
            db.execute("""UPDATE jobs SET status='error',error='unknown_delivery',finished=?
                WHERE status='running' AND due<=?""", (now, now))
            db.execute("""UPDATE jobs SET status='expired',finished=?
                WHERE status IN ('pending','limit','retry') AND expires<=?""", (now, now))
            job = db.execute("""SELECT * FROM jobs WHERE status IN ('pending','limit','retry')
                AND due<=? AND attempts<? ORDER BY due,requested,id LIMIT 1""", (now, MAX_TRIES)).fetchone()
            if not job:
                return None
            day = datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles")).replace(
                hour=0,minute=0,second=0,microsecond=0)
            used = db.execute("SELECT count(*) FROM attempts WHERE started>=?", (day.timestamp(),)).fetchone()[0]
            recent, first = db.execute("SELECT count(*),min(started) FROM attempts WHERE started>?", (now-60,)).fetchone()
            wait = db.execute("SELECT max(until_ts) FROM cooldown").fetchone()[0] or 0
            # Report the restriction with the latest release time.
            cause = "provider"
            if recent >= self.rpm and first+60 > wait:
                wait, cause = first+60, "rpm"
            midnight = (day + timedelta(days=1)).timestamp()
            if used >= self.daily and midnight >= wait:
                wait, cause = midnight, "daily"
            if wait > now:
                db.execute("UPDATE jobs SET status='limit',due=?,error=? WHERE id=?",
                           (wait+self.jitter(.1, 1), cause, job["id"]))
                return None
            seq = job["attempts"] + 1
            db.execute("UPDATE jobs SET status='running',due=?,attempts=? WHERE id=?", (now+LEASE,seq,job["id"]))
            db.execute("INSERT INTO attempts(id,seq,started,status) VALUES(?,?,?,'running')",(job["id"],seq,now))
            return dict(job, seq=seq, started=now)

    def work(self, send):
        job = self.claim()
        if not job:
            return "idle"
        key, seq = job["id"], job["seq"]
        status, error, note = "error", None, None
        inputs = outputs = usd = None
        retry_after = 0
        try:
            if job["version"] != VERSION or job["model"] != MODEL:
                raise ValueError("version")
            prompt = PROMPT + canonical([job["market"], job["ticker"], job["quote"], json.loads(job["evidence"])])
            code, response, retry_after = send(prompt)
            if code in (429, 500, 502, 503, 504):
                status = "limit" if code == 429 else "retry"
                error = str(code)
            elif code != 200:
                error = str(int(code))
            else:
                usage = response.get("usageMetadata") or {}
                inputs = usage.get("promptTokenCount")
                total = usage.get("totalTokenCount")
                if type(inputs) is int and type(total) is int and 0 <= inputs <= total:
                    outputs = total-inputs
                    usd = (inputs*.10 + outputs*.40)/1_000_000
                else:
                    inputs = None
                parts = response["candidates"][0]["content"]["parts"]
                note = " ".join(p["text"] for p in parts if not p.get("thought") and p.get("text")).strip()
                if not note:
                    error = "empty"
                else:
                    status = "done"
        except Exception as exc:
            # Never persist provider error payloads, URLs, credentials or tracebacks.
            error = type(exc).__name__
        with self.transaction() as db:
            now = self.clock()
            if now >= job["started"]+LEASE or now < job["started"]:
                status, error = "error", "unknown_delivery"
            due = now
            if status in ("limit", "retry"):
                due += max(float(retry_after), 2**seq) + self.jitter(.1, 1)
                if status == "limit":
                    due = max(due, db.execute("SELECT max(until_ts) FROM cooldown").fetchone()[0] or 0)
                    db.execute("DELETE FROM cooldown")
                    db.execute("INSERT INTO cooldown VALUES(?)", (due,))
                if seq >= MAX_TRIES:
                    status = "error"
            if now >= job["expires"]:
                status = "expired"
            end = None if status in ("limit","retry") else now
            ok = db.execute("""UPDATE jobs SET status=?,error=?,note=?,finished=?,due=?
                WHERE id=? AND status='running' AND attempts=?""", (status,error,note,end,due,key,seq))
            if not ok.rowcount:
                return "lost_lease"
            db.execute("""UPDATE attempts SET ended=?,ms=?,status=?,inputs=?,outputs=?,usd=?
                WHERE id=? AND seq=?""", (now,round((now-job["started"])*1000,2),status,inputs,outputs,usd,key,seq))
            return status


def report(path, now=None):
    now = time.time() if now is None else now
    with closing(readonly(path)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT r.*,j.*,a.ms,a.inputs,a.outputs,a.usd,
            (SELECT sum(ms) FROM attempts WHERE id=j.id) AS total_ms,
            (SELECT sum(usd) FROM attempts WHERE id=j.id) AS known_cost
            FROM requests r JOIN jobs j ON j.id=r.id
            LEFT JOIN attempts a ON a.id=j.id AND a.seq=j.attempts
            ORDER BY r.at DESC,r.rowid DESC LIMIT 200""").fetchall()
        stats = dict(db.execute("""SELECT count(*) calls,sum(usd) estimated,
            count(*)-count(usd) unknown_cost FROM attempts""").fetchone())
        stats.update(dict(db.execute("""SELECT count(*) requests,count(DISTINCT id) jobs,
            coalesce(sum(reused),0) hits FROM requests""").fetchone()))
    result = []
    for row in rows:
        d = dict(row)
        if now >= d["expires"] and d["status"] in ("pending","limit","retry"):
            d["status"] = "expired"
        d["late"] = d["cutoff"] is not None and d["note"] and d["finished"] > d["cutoff"]
        result.append(d)
    return stats, result


def isolated_send(prompt):
    """Explicit dedicated research project only. Never read the production key."""
    import httpx
    with httpx.Client(timeout=8, trust_env=False) as client:
        reply = client.post("https://generativelanguage.googleapis.com/v1beta/models/"+MODEL+":generateContent",
            headers={"x-goog-api-key": os.environ["MV_RESEARCH_GEMINI_KEY"]},
            json={"contents":[{"role":"user","parts":[{"text":prompt}]}],
                  "generationConfig":{"maxOutputTokens":240,"temperature":0.1}})
    delay = reply.headers.get("retry-after", "")
    if delay and not delay.isdigit():
        from email.utils import parsedate_to_datetime
        try:
            delay = str(max(0, math.ceil(parsedate_to_datetime(delay).timestamp()-time.time())))
        except (ValueError, TypeError, OverflowError):
            delay = ""
    return reply.status_code, reply.json() if reply.status_code == 200 else {}, int(delay) if delay.isdigit() else 0


def demo_send(prompt):
    return 200, {"usageMetadata":{"promptTokenCount":500,"totalTokenCount":580},
                 "candidates":[{"content":{"parts":[{"text":"모의 자문 · 거래량 대비 가격 변동을 복기합니다."}]}}]}, 0


def location(mode):
    if mode not in ("demo","isolated"):
        raise ValueError("unknown sandbox")
    return Path.home() / ".mv-review" / mode / "advice.sqlite3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["submit","worker","report","demo"])
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--isolated", action="store_true", help="separate billable research project")
    args = parser.parse_args()
    path = location("isolated" if args.isolated else "demo")
    if args.command == "report":
        print(json.dumps(report(path)[0]))
        return
    if args.isolated and args.command == "demo":
        parser.error("demo requires offline mode")
    if args.command == "submit" and not args.snapshot:
        parser.error("snapshot file required")
    if args.command == "worker" and args.isolated:
        if not os.getenv("MV_RESEARCH_GEMINI_KEY", "").strip() or os.getenv("MV_RESEARCH_GEMINI_KEY")==os.getenv("GEMINI_API_KEY"):
            parser.error("dedicated key required")
    limits = {}
    if args.command == "worker" and args.isolated:
        for field in ("rpm", "daily"):
            value = os.getenv("MV_RESEARCH_" + field.upper(), "")
            if not value.isdecimal() or int(value) <= 0:
                parser.error("explicit research RPM and daily caps required")
            limits[field] = min(int(value), {"rpm": 2, "daily": 10}[field])
    if args.command == "worker" and not path.exists():
        print("idle")
        return
    queue = Queue(path, **limits)
    if args.command == "submit":
        data = json.loads(args.snapshot.read_text(encoding="utf-8"))
        queue.submit(data["decision"], data["snapshot"], verdict=data["verdict"])
    elif args.command == "worker":
        print(queue.work(isolated_send if args.isolated else demo_send))
    else:
        stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        sample = dict(market="KRX", ticker="005930", quote_at=stamp, evidence={"price":100,"rsi":75})
        queue.submit(stamp+"-1", sample, verdict="hold")
        queue.work(demo_send)
        key = queue.submit(stamp+"-2", sample)
        advice = lookup(path, sample)
        queue.seal(stamp+"-2", "hold", key if advice and advice[0] == key else None)
        print(json.dumps(report(path)[0]))


def lookup(path, snapshot, *, cutoff=None):
    """Point-in-time read without credentials, retries, mutations or network."""
    now = time.time()
    cutoff = now if cutoff is None else cutoff
    if not math.isfinite(cutoff) or cutoff > now:
        raise ValueError("invalid cutoff")
    key = digest([*identity(snapshot, cutoff), MODEL, VERSION])
    with closing(readonly(path)) as db:
        note = available(db, key, cutoff)
    return (key, note) if note else None


if __name__ == "__main__":
    main()
