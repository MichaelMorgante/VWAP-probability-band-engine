from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.strategy_probe import csv_pair, report
from src.adaptive_clock import BidBar, Quote
from src.strategy_execution import Action, Book, Rules


class Probe(unittest.TestCase):
    def test_bounds(self):
        b = Book(Rules(0, 30000))
        for i, t in enumerate((0, 1, 5002)):
            b.advance(t, (Quote(t, i, 100, 101),))
            if not i:
                b.decide(Action.LONG)
        x = report(b)
        self.assertEqual((x["loss_lower"], x["loss_upper"]), (0, 1))
        self.assertIsNone(x["session_points"])
        self.assertIsNone(x["mean_attempt"])

    def test_csv(self):
        day = date(2025, 6, 3)
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()/str(day)
            root.mkdir()
            meta = dict(session=str(day), source="fixture", timezone="UTC",
                        symbol="US100.cash", server="FTMO-Server", unit="ms",
                        bar="bid_M1_open", order="native_sequence")
            (root/"metadata.json").write_text(json.dumps(meta))
            p = root/"quotes.csv"
            p.write_text("timestamp_ms,sequence,bid,ask\n1,0,100,101\n")
            (root/"bars.csv").write_text("open_ms,open,high,low,close,tick_volume\n0,100,100,100,100,1\n")
            args = root, day, "fixture", (Quote(1,0,100,101),), (BidBar(0,100,100,100,100,1),)
            self.assertEqual(len(csv_pair(*args)), 2)
            p.write_text(p.read_text().replace("101", "105"))
            with self.assertRaises(ValueError):
                csv_pair(*args)