import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.adaptive_clock import SessionClock, Quote, BidBar
from src.adaptive_journal import FeedBatch, JournalSession
from test_adaptive_coordinator import fixture
from contextlib import closing


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"input.sqlite"
        self.d = date(2025,7,9)
        self.t = SessionClock(self.d).context_ms
        self.opts = dict(symbol="US100.cash",source_id="fixture",model_id="fixture-v1")

    def open(self, **kwargs):
        return JournalSession(self.path,fixture(self.d),**(self.opts|kwargs))

    def test_restart_and_writer_conflict(self):
        t = self.t
        one = FeedBatch(t+29999,(Quote(t,0,100,101),Quote(t+1000,1,101,102),
                                  Quote(t+1000,2,102,103)),())
        two = FeedBatch(t+60000,(Quote(t+60000,3,103,104),),
                        (BidBar(t,100,103,99,102,4),))
        with self.open() as a:
            a.append(one)
            with self.open() as b:
                self.assertEqual(b.watermark,one.through_ms)
                self.assertEqual(a.append(two),b.engine.advance(two.through_ms,quotes=two.quotes,bars=two.bars))
                with self.assertRaises(RuntimeError):
                    b.append(two)
        with self.open() as a:
            self.assertEqual(tuple(a.iter_batches()),(one,two))
            self.assertEqual(a.engine.solid["RMS15"].last.close,102)
            self.assertEqual(a.engine.events.last_sequence,3)
        with self.assertRaises(ValueError):
            self.open(model_id="changed")

    def test_failed_append_not_durable_and_corruption(self):
        t=self.t
        with self.open() as a:
            one=FeedBatch(t,(Quote(t,0,100,101),),())
            a.append(one)
            with self.assertRaises(ValueError):
                a.append(FeedBatch(t+60000,(),()))
            with self.assertRaises(RuntimeError):
                a.append(FeedBatch(t+1000,(),()))
        with self.open() as a:
            self.assertEqual(a.watermark,t)
        with closing(sqlite3.connect(self.path)) as db:
            with db:
                db.execute("UPDATE batches SET payload='{}' WHERE id=1")
        with self.assertRaises(ValueError):
            self.open()

if __name__=="__main__": unittest.main()