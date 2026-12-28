import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from src.adaptive_clock import BidBar, SessionClock
from src.adaptive_journal import JournalSession, FeedBatch
from src.adaptive_snapshot import snapshot
from test_adaptive_coordinator import fixture


class HistoryTests(unittest.TestCase):
    def test_history_rebuilt_from_commits(self):
        d = date(2025, 7, 9)
        c = SessionClock(d)
        t = c.context_ms
        bars = tuple(BidBar(t+i*60000, 100, 102, 99, 100+i%2, 60+i)
                     for i in range(98))
        with TemporaryDirectory() as tmp:
            def opened():
                return JournalSession(Path(tmp)/"test.sqlite", fixture(d),
                                      symbol="US100.cash", source_id="fixture", model_id="test")
            with opened() as j:
                j.append(FeedBatch(c.anchor_ms, (), bars[:90]))
                self.assertEqual(j.structural_history, ())
                j.append(FeedBatch(c.at(9,8), (), bars[90:]))
                saved = j.structural_history
                self.assertEqual(tuple(p.publication_ms for p in saved),
                                 tuple(c.at(9,i) for i in range(1,9)))
                self.assertEqual(tuple(j.solid_publications), saved[-6:])
                self.assertEqual(saved[-1].levels, snapshot(j)["structural"]["levels"])
                j.append(FeedBatch(c.at(9,8)+5000, (), ()))
                self.assertEqual(j.structural_history, saved)
                with self.assertRaises(ValueError):
                    j.append(FeedBatch(c.at(9,9), (), ()))
                with self.assertRaises(RuntimeError):
                    _ = j.structural_history
            with opened() as j:
                self.assertEqual(j.structural_history, saved)
                self.assertEqual(tuple(j.solid_publications), saved[-6:])