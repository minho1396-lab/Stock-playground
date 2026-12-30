import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

import kr_intraday_replay as kr


def time(clock):
    return "2026-03-04T" + clock + "+09:00"


def point(value, clock="09:59:59", status="observed"):
    return dict(value=value, at=time(clock), known_at=time(clock), status=status)


def fixture():
    row = dict(kind="intraday_candidate", ticker="000001", signal_id="fixture",
               signal_at=time("10:00:00"), baseline_at=time("08:00:00"),
               price_floor=990, min_volume=100, price=point(1000), volume=point(200),
               foreign=point(5, "09:59:00", "provisional"),
               institution=point(10, "09:59:00", "provisional"),
               next_tick=dict(point(1010, "10:00:02"), ticker="000001"))
    return dict(kind="kr_intraday_paper_v1", mode="paper", trading_day=True,
                open=time("09:00:00"), close=time("15:30:00"), asof=time("16:10:00"),
                fee_bps=1, slip_bps=3, events=[row])


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.row = self.data["events"][0]

    def result(self):
        return kr.replay(self.data)["events"][0]

    def test_isolated_cli(self):
        source = Path(kr.__file__)
        modules = {n.module for n in ast.walk(ast.parse(source.read_text())) if isinstance(n, ast.ImportFrom)}
        modules.update(a.name for n in ast.walk(ast.parse(source.read_text()))
                       if isinstance(n, ast.Import) for a in n.names)
        self.assertEqual(modules, {"__future__", "datetime", "sys", "json", "math"})
        output = subprocess.check_output([sys.executable, "-I", "-S", source],
                                         input=json.dumps(self.data).encode())
        event = json.loads(output)["events"][0]
        self.assertEqual(event["status"], "virtual_buy")
        self.assertAlmostEqual(event["unit_cost_krw"], 1010 * 1.0003 * 1.0001)

    def test_quality(self):
        del self.row["price"]
        self.row["volume"]["known_at"] = time("10:00:01")
        self.row["foreign"]["status"] = "final"
        self.row["institution"] = point(3, "09:40:00", "provisional")
        self.assertEqual(self.result()["quality"], dict(price="missing", volume="future",
                         foreign="unconfirmed", institution="stale"))

    def test_duplicate(self):
        self.data["events"].extend([self.row, dict(self.row, signal_at=time("10:00:03"))])
        events = kr.replay(self.data)["events"]
        self.assertEqual([e["status"] for e in events], ["virtual_buy", "excluded", "excluded"])

    def test_flow_and_volume(self):
        self.row["foreign"]["value"] = -1
        self.assertEqual(self.result()["status"], "rejected")
        self.data["events"].append(dict(self.row, signal_at=time("10:00:01"), volume=point(180)))
        self.assertEqual(kr.replay(self.data)["events"][1]["quality"]["volume"], "decreasing")

    def test_session_and_tick(self):
        for clock in ("09:59:59", "10:00:00", "10:00:11", "16:10:00"):
            self.row["next_tick"] = dict(point(1000, clock), ticker="000001")
            self.assertEqual(self.result()["status"], "qualified")
        self.row["signal_at"] = time("16:10:00")
        self.assertEqual(self.result()["status"], "excluded")
        self.row.update(signal_at=time("10:00:00"), kind="daily")
        self.assertEqual(self.result()["status"], "excluded")

    def test_guards(self):
        for change in (dict(mode="live"), dict(trading_day=False), dict(fee_bps=-1),
                       dict(slip_bps=float("nan")), dict(kind="shadow_v1")):
            with self.assertRaises(ValueError):
                kr.replay(dict(self.data, **change))
        self.data["asof"] = time("10:00:01")
        self.assertEqual(self.result()["tick_quality"], "future")
