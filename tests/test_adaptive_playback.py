from datetime import date
from math import sin
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scripts.adaptive_playback import advance_archive
from src.adaptive_clock import SessionClock, BidBar
from src.adaptive_journal import JournalSession
from src.adaptive_overlay import overlay_payload
from src.adaptive_snapshot import snapshot
from test_adaptive_coordinator import fixture


class PlaybackTests(unittest.TestCase):
    def test_five_second_cut_restart_and_late_start(self):
        day = date(2025, 7, 9)
        clock = SessionClock(day)
        t = clock.context_ms
        # Two quotes at the completed minute and a later row beyond the cut.
        at = clock.at(9, 7)
        times = np.array([t+i*1000 for i in range(5821)] + [at, at+5000, at+5001])
        prices = [100+sin(i/7) for i in range(5821)] + [101., 102., 123.]
        asks = [p+.2 for p in prices]
        bars = []
        for i in range(0, 5820, 60):
            x = prices[i:i+60]
            bars.append(BidBar(t+i*1000, x[0], max(x), min(x), x[-1], 71+i))
        data = times, prices, asks, bars

        def view(j):
            v = snapshot(j)
            fields = overlay_payload(j, v, offset_minutes=0).split("|")
            # Different partitions can change the sequence and digest.
            for key in ("sequence", "journal_digest", "generated_utc_ms"):
                del v[key]
            return v, fields[:4]+fields[5:6]+fields[7:]

        with TemporaryDirectory() as tmp:
            def opened(name):
                return JournalSession(Path(tmp)/name, fixture(day),
                                      symbol="US100.cash", source_id="fixture", model_id="test")
            with opened("paused") as j:
                self.assertEqual(advance_archive(j, *data, at-1), 5820)
                self.assertEqual(snapshot(j)["structural"]["publication_ms"], at-60000)
                self.assertEqual(advance_archive(j, *data, at), 5822)
                v = snapshot(j)
                self.assertEqual(v["source_quote_sequence"], 5821)
                self.assertEqual(v["structural"]["publication_ms"], at)
                self.assertEqual(v["ghost"]["publication_ms"], at)
                self.assertAlmostEqual(v["ghost"]["midpoint"], 101.1)
                last = list(j.iter_batches())[-1]
                self.assertEqual([q.sequence for q in last.quotes], [5820, 5821])
                self.assertEqual(last.bars, (bars[-1],))
                saved = j.last_id, j.last_digest, view(j)
                self.assertEqual(advance_archive(j, *data, at), 5822)
                self.assertEqual((j.last_id, j.last_digest, view(j)), saved)
                with self.assertRaisesRegex(ValueError, "rewind"):
                    advance_archive(j, *data, at-1)
            with opened("paused") as j:
                self.assertEqual((j.last_id, j.last_digest, view(j)), saved)
                self.assertEqual(advance_archive(j, *data, at+5000), 5823)
                resumed = view(j)
                self.assertEqual(resumed[0]["structural"], v["structural"])
                self.assertEqual(resumed[0]["ghost"]["publication_ms"], at+5000)
            with opened("late") as j:
                advance_archive(j, times[:-1], prices[:-1], asks[:-1], bars, at+5000)
                self.assertEqual(view(j), resumed)
            with opened("direct") as j:
                advance_archive(j, *data, at+5000)
                self.assertEqual(view(j), resumed)