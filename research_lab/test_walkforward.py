"""Deterministic, synthetic data only."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import walkforward as wf


def sample(market="UPBIT"):
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    step = timedelta(minutes=1) if market == "UPBIT" else timedelta(days=1)
    size = 340 if market == "KR" else 960
    times = [(start+i*step).isoformat() for i in range(size)]
    symbols = ("A", "B", "C", "D", "INDEX")
    prices, rows = [], []
    for i, t in enumerate(times):
        for j, symbol in enumerate(symbols):
            price = 100 + 5*math.sin(i*.23 + j*1.5) + math.sin(i*.061+j)
            prices.append(dict(kind="mark_v1", market=market, ticker=symbol, at=t, known_at=t,
                               quality="ok", price=price))
            if j < 4 and i >= 20:
                rows.append(dict(kind="shadow_v1", market=market, strategy="fixture", ticker=symbol,
                                 at=t, features_at=t, snapshot_id=f"{symbol}-{i}", quality="ok",
                                 quant=dict(approved=j < 3, at=t, model="fixed")))
    return dict(kind="research_v2", market=market, strategy="fixture", closes=times, asof=times[-1],
                benchmark="INDEX", quant_version="fixed", fee_bps=1, slip_bps=2,
                boundaries=[times[i*size//10] for i in range(5, 9)], decisions=rows, prices=prices)


class WalkTest(unittest.TestCase):
    def test_horizons(self):
        for market in wf.H:
            data = sample(market)
            rows, times, dropped = wf.dataset(data)
            self.assertEqual(set(rows[0]["labels"]), set(wf.H[market]))
            self.assertEqual(rows[0]["entry"], times[21])
            self.assertTrue(dropped)
            for h, label in rows[0]["labels"].items():
                self.assertEqual(label["end"], times[21+h].isoformat())
                a, b = [data["prices"][i*5]["price"] for i in (21, 21+h)]
                self.assertAlmostEqual(label["net"], b/a*.9997/1.0003-1)

    def test_embargo(self):
        data = sample()
        rows, times, _ = wf.dataset(data)
        train = wf.purge(rows, times[170], times, 30)
        self.assertTrue(train)
        self.assertLess(max(r["available"] for r in train), times[140])
        data["prices"][20*5]["known_at"] = data["closes"][21]
        self.assertEqual(wf.dataset(data)[2]["late_features"], 1)

    def test_reject(self):
        data = sample()
        for change in (dict(kind="live"), dict(closes=data["closes"][::2]),
                       dict(decisions=data["decisions"]*2), dict(fee_bps=-1)):
            with self.assertRaises(ValueError):
                wf.dataset(dict(data, **change))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d)/"data.json", Path(d)/"report.json"
            data = sample()
            src.write_text(json.dumps(data))
            cmd = [sys.executable, wf.__file__, src, out]
            subprocess.run(cmd, check=True)
            result = json.loads(out.read_text())
            self.assertEqual(set(wf.MODELS), {x["model"] for x in result["validation"]})
            self.assertTrue(result["holdout"]["all"]["n"])
            horizon = result["winner"]["h"]
            rows, _, _ = wf.dataset(data)
            boundary = wf.timestamp(data["boundaries"][-1])
            holdout = [row for row in rows if row["at"] >= boundary]
            quant = result["holdout_quant_baseline"]["all"]
            expected = sum(row["labels"][horizon]["net"] for row in holdout if row["base"])
            self.assertEqual(quant["n"], len(holdout))
            self.assertAlmostEqual(quant["mean"], expected / len(holdout))
            self.assertAlmostEqual(result["holdout_mean_delta"]["all"],
                                   result["holdout"]["all"]["mean"] - quant["mean"])
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            for q in data["prices"]:
                if q["at"] > data["boundaries"][-1]:
                    q["price"] *= 1.01
            src.write_text(json.dumps(data))
            cmd[-1] = Path(d)/"other.json"
            subprocess.run(cmd, check=True)
            self.assertEqual(result["validation"], json.loads(cmd[-1].read_text())["validation"])


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        json.dump(sample(sys.argv[2] if len(sys.argv) > 2 else "UPBIT"), out)
