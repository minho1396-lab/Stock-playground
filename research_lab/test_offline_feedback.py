"""Synthetic fixtures only."""
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import offline_feedback as fb


def decision(ticker="A", at="2025-01-02T00:00:00Z"):
    vote = dict(approved=True, at=at, model="fixture-1")
    return dict(kind="shadow_v1", ticker=ticker, at=at, features_at=at,
                market="UPBIT", horizon="300_seconds", quality="ok",
                snapshot_id="fixture-" + ticker, ml_score=0.6, ml_version="v1",
                quant=vote, gemini=dict(vote, prompt="g1", usd=0.01),
                astra=dict(vote, prompt="a1", usd=0.02))


def prices(row):
    times = fb.snapshot(row, {})
    return [dict(kind="mark_v1", ticker=row["ticker"], market="UPBIT",
                 at=t.isoformat(), known_at=t.isoformat(), quality="ok", price=p)
            for t, p in zip(times, [100, 110])]


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.row = decision()
        self.quotes = prices(self.row)
        self.at = fb.timestamp(self.row["at"])
        self.end = self.at + timedelta(seconds=301)

    def run_report(self, rows=None, quotes=None, split=None, asof=None):
        return fb.report(rows or [self.row], self.quotes if quotes is None else quotes,
                         {}, split or self.at, asof or self.end, 1, 2)

    def test_boundary(self):
        self.assertFalse(self.run_report(asof=self.end - timedelta(seconds=1))["labels"])
        self.assertTrue(self.run_report()["labels"])
        self.assertFalse(self.run_report(split=self.end, asof=self.end + timedelta(days=1))["labels"])

    def test_duplicates_and_gaps(self):
        self.assertFalse(self.run_report([self.row] * 2)["labels"])
        for data in ([], self.quotes[:1], self.quotes * 2):
            self.assertFalse(self.run_report(quotes=data)["reports"])

    def test_invalid(self):
        for change in (dict(kind="real"), dict(quality="stale"), dict(horizon="1_second"),
                       dict(features_at=self.end.isoformat()), dict(astra=None),
                       dict(ml_score=float("nan"))):
            self.assertFalse(self.run_report([dict(self.row, **change)])["labels"])
        self.quotes[1]["known_at"] = (self.end + timedelta(seconds=1)).isoformat()
        self.assertFalse(self.run_report()["labels"])

    def test_calendar(self):
        times = [self.at + timedelta(days=i) for i in range(35)
                 if (self.at + timedelta(days=i)).weekday() < 5]
        for market, n in (("KR", 3), ("US", 20)):
            self.assertEqual(fb.window(market, self.at, {market: [(t - timedelta(hours=6), t) for t in times]}), (times[1], times[1+n]))

    def test_kr_after_close(self):
        days = ["03", "06", "07", "08", "09"]
        sessions = [(fb.timestamp(f"2025-01-{d}T09:00:00+09:00"),
                     fb.timestamp(f"2025-01-{d}T15:30:00+09:00")) for d in days]
        row = decision("KRX", "2025-01-03T16:10:00+09:00")
        row.update(market="KR", horizon="3_sessions", features_at=sessions[0][1].isoformat())
        quotes = [dict(kind="mark_v1", ticker="KRX", market="KR", at=t.isoformat(),
                       known_at=t.isoformat(), quality="ok", price=100) for _, t in sessions]
        def replay(data):
            return fb.report([row], data, {"KR": sessions}, self.at, sessions[-1][1], 0, 0)
        self.assertFalse(replay([quotes[0], quotes[-1]])["labels"])
        label = replay(quotes)["labels"][0]
        self.assertEqual(label["entry"], quotes[1]["at"])
        self.assertEqual(label["phase"], "outside_session")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            log, marks, calendar = [Path(folder) / k for k in ("log", "marks", "cal")]
            calendar.write_text("{}")
            rows = [decision(k) for k in "ABC"] + [decision("D", "2025-01-01T00:00:00Z")]
            rows[1]["gemini"]["approved"] = False
            rows[2]["astra"]["approved"] = False
            for row in rows:
                fb.append_snapshot(log, row, {})
            marks.write_text("".join(json.dumps(q) + "\n" for r in rows for q in prices(r)))
            output = subprocess.check_output([
                sys.executable, "-I", "-S", fb.__file__, log, marks, calendar,
                "--split", self.at.isoformat(), "--asof", self.end.isoformat(),
                "--fee", "1", "--slip", "2"])
            result = json.loads(output)
            self.assertEqual(len(result["labels"]), 4)
            self.assertIn("UPBIT/validation/continuous", result["reports"])
            stats = result["reports"]["UPBIT/holdout/continuous"]
            self.assertEqual([stats[s]["selected"] for s in fb.STAGES], [3, 2, 1])
            self.assertAlmostEqual(stats["astra"]["replay_api_usd"], 0.07)
            self.assertAlmostEqual(stats["quant"]["mean_per_candidate"], 1.1*.9997/1.0003-1)
