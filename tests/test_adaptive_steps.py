from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.adaptive_clock import BidBar, SessionClock
from src.adaptive_journal import FeedBatch, JournalSession
from src.adaptive_overlay import archive_steps, overlay_payload, write_archive_steps
from src.adaptive_snapshot import snapshot
from test_adaptive_coordinator import fixture


class StepTests(unittest.TestCase):
    def test_window_and_restart(self):
        day = date(2025, 7, 9)
        c = SessionClock(day)
        bars = tuple(BidBar(c.context_ms+i*60000, 100, 102, 99, 100+i%2, i+1)
                     for i in range(123))
        with TemporaryDirectory() as tmp:
            def opened():
                return JournalSession(Path(tmp)/"j", fixture(day), symbol="US100.cash",
                                      source_id="test", model_id="test")
            with opened() as j:
                j.append(FeedBatch(c.anchor_ms, (), bars[:90]))
                self.assertEqual(archive_steps(j, snapshot(j)).split("|")[0], "P7OV1")
                j.append(FeedBatch(c.at(9,1), (), bars[90:91]))
                self.assertEqual(len(archive_steps(j, snapshot(j)).split("|")), 46)
                j.append(FeedBatch(c.at(9,33), (), bars[91:]))
                v = snapshot(j)
                base = overlay_payload(j, v, offset_minutes=0)
                self.assertEqual(archive_steps(j, v, history_minutes=0), base)
                out = Path(tmp)/"adaptive_overlay.frame"
                write_archive_steps(out, j, v)
                f = out.read_text(encoding="ascii").split("|")
                self.assertEqual((f[0], len(f), f[-1]), ("P7OV2", 286, "END"))
                self.assertEqual(f[1:45], base.split("|")[1:45])
                self.assertEqual(int(f[45]), c.at(9,3))
                self.assertEqual(int(f[-9]), c.at(9,32))
                for i, p in enumerate(j.structural_history[-31:-1]):
                    start = 45+i*8
                    self.assertEqual(f[start:start+8], [str(p.publication_ms)] +
                                     [f"{x:.10f}" for x in (p.reference, *p.levels)])
                j.append(FeedBatch(c.at(9,33)+5000, (), ()))
                with self.assertRaises(ValueError):
                    archive_steps(j, v)
                self.assertEqual(archive_steps(j, snapshot(j)).split("|")[45:], f[45:])
            with opened() as j:
                v = snapshot(j)
                self.assertEqual(archive_steps(j, v).split("|")[45:], f[45:])
                for kw in ({"mode": "provisional_shadow"}, {"journal_digest": "wrong"}):
                    with self.assertRaises(ValueError):
                        archive_steps(j, v | kw)
                with self.assertRaises(ValueError):
                    archive_steps(j, v, history_minutes=31)