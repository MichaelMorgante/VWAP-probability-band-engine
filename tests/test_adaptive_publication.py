from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.adaptive_publication import ArchiveDisplay
from src.adaptive_clock import BidBar, SessionClock
from src.adaptive_journal import FeedBatch, JournalSession
from test_adaptive_coordinator import fixture


class PublicationTests(unittest.TestCase):
    def test_current_pair_and_recovery(self):
        d = date(2025, 7, 9)
        c = SessionClock(d)
        bars = tuple(BidBar(c.context_ms+i*60000,100,102,99,101,70+i)
                     for i in range(98))
        with TemporaryDirectory() as tmp, JournalSession(
                Path(tmp)/"j", fixture(d), symbol="US100.cash",
                source_id="fixture", model_id="fixture") as j:
            j.append(FeedBatch(c.at(9,8), (), bars))
            display = ArchiveDisplay(j, tmp)
            self.assertTrue(display.publish())
            v, f = display.read_pair()
            self.assertEqual((f[0], len(f)), ("P7OV2", 46+7*8))
            self.assertEqual(int(f[6]), v["generated_utc_ms"])
            self.assertFalse(display.publish())
            self.assertEqual(display.read_pair(), (v, f))
            display.frame.write_text("wrong", encoding="ascii")
            with self.assertRaises(ValueError):
                display.read_pair()
            j.append(FeedBatch(c.at(9,8)+5000, (), ()))
            with self.assertRaises(ValueError):
                display.read_pair()
            with patch("scripts.adaptive_publication.write_atomic_text", side_effect=OSError):
                with self.assertRaises(OSError):
                    display.publish()
            self.assertEqual(display.frame.read_text(), "P7OV1|INVALID|END")
            self.assertTrue(display.publish())
            fresh, frame = display.read_pair()
            self.assertEqual(fresh["watermark_ms"], c.at(9,8)+5000)
            self.assertEqual(frame[45:], f[45:])
            self.assertTrue(display.publish(history_minutes=0))
            self.assertEqual(display.read_pair()[1][0], "P7OV1")
            self.assertEqual(len(j.structural_history), 8)


class GhostChecks(unittest.TestCase):
    def test_method_time_and_wire(self):
        from scripts.adaptive_publication import check_archive_ghost
        from src.adaptive_occupancy import MODEL

        g = dict(model=MODEL, publication_ms=10000, native_price="midpoint",
                 target="descriptive_occupancy", levels=[94, 96, 98, 102, 104, 106],
                 status="raw_gaussian_fallback", release_date=None)
        v = dict(session="2025-07-09", ghost=g, ghost_ready=True, quote_ready=True,
                 watermark_ms=10000, quote_timestamp_ms=5000, age_limit_s=5,
                 session_complete=False)
        f = [""]*46
        f[13], f[15], f[44] = "1", "10000", "GAUSS"
        f[23:29] = [format(x, ".10f") for x in g["levels"]]
        check_archive_ghost(v, f)
        for change in (dict(watermark_ms=10001), dict(quote_ready=False),
                       dict(watermark_ms=15000, quote_timestamp_ms=15000)):
            with self.assertRaises(ValueError):
                check_archive_ghost({**v, **change}, f)
        for i, value in ((23, "99"), (44, "EMP"), (15, "5000")):
            with self.assertRaises(ValueError):
                check_archive_ghost(v, f[:i]+[value]+f[i+1:])
        g.update(status="empirical_descriptive", release_date="2025-07-01")
        f[44] = "EMP"
        check_archive_ghost(v, f)
        g["release_date"] = "2025-08-01"
        with self.assertRaises(ValueError):
            check_archive_ghost(v, f)