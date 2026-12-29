import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import kr_intraday_replay as replay
import kr_snapshot_collector as collector
from test_kr_intraday_replay import fixture, time


def inputs():
    plan = fixture()
    plan["sources"] = {field: "synthetic" for field in collector.LIMIT}
    event = plan["events"][0]
    rows = [dict(event.pop(k), kind="kr_point_v1", source="synthetic",
                 ticker=event["ticker"], field="price" if k == "next_tick" else k)
            for k in (*collector.LIMIT, "next_tick")]
    return plan, rows


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.plan, self.rows = inputs()
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            args = [sys.executable, "-I", "-S", collector.__file__]
            archive = Path(folder) / "sample.research.sqlite"
            data = "".join(json.dumps(r) + "\n" for r in reversed(self.rows)).encode()
            for added in (5, 0):
                stats = json.loads(subprocess.check_output(args + ["ingest", archive], input=data))
                self.assertEqual((stats["added"], stats["duplicates"]), (added, 5 - added))
            snapshot = subprocess.check_output(args + ["export", archive], input=json.dumps(self.plan).encode())
            report = subprocess.check_output([sys.executable, "-I", "-S", replay.__file__], input=snapshot)
            self.assertEqual(json.loads(report)["events"][0]["status"], "virtual_buy")

    def test_no_leak(self):
        self.rows.append(dict(self.rows[2], value=-999, known_at=time("10:00:01")))
        self.rows.append(dict(self.rows[0], source="other", value=1, at=time("10:00:00"),
                              known_at=time("10:00:00")))
        collector.ingest(self.db, self.rows)
        self.plan["asof"] = time("10:00:01")
        event = collector.export(self.db, self.plan)["events"][0]
        self.assertEqual(event["foreign"]["value"], 5)
        self.assertEqual(event["price"]["value"], 1000)
        self.assertIsNone(event["next_tick"])

    def test_quality(self):
        self.rows[2].update(value=None, status="unknown", at=time("09:10:00"))
        self.assertEqual(collector.normalize(self.rows[2])["flags"], ["missing", "stale", "unconfirmed"])
        collector.ingest(self.db, self.rows)
        event = replay.replay(collector.export(self.db, self.plan))["events"][0]
        self.assertEqual(event["status"], "excluded")

    def test_conflict(self):
        with self.assertRaises(ValueError):
            collector.ingest(self.db, self.rows + [dict(self.rows[0], value=9)])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM kr_points_v1").fetchone()[0], 0)

    def test_mode_and_time(self):
        with self.assertRaises(ValueError):
            collector.export(self.db, dict(self.plan, mode="live"))
        with self.assertRaises(ValueError):
            collector.normalize(dict(self.rows[0], known_at="2026-03-04T10:00:00"))
