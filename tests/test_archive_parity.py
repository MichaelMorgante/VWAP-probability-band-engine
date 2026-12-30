"""Archive structural parity across an intraminute cut and journal restart."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.adaptive_playback import advance_archive
from scripts.adaptive_publication import ArchiveDisplay
from src.adaptive_clock import BidBar, SessionClock
from src.adaptive_journal import JournalSession
from test_adaptive_coordinator import fixture


class ReplayParity(unittest.TestCase):
    def test_restart_and_split(self):
        day = date(2025, 7, 9)
        c = SessionClock(day)
        start = c.context_ms
        at = c.at(10, 0)
        ms = [start + i*5000 for i in range(1803)]
        ms.insert(1802, at+5000)
        bid = [100 + (i % 19)/100 for i in range(len(ms))]
        ask = [x+.1 for x in bid]
        bars = []
        for i in range(150):
            x = bid[i*12:i*12+12]
            bars.append(BidBar(start+i*60000, x[0], max(x), min(x), x[-1], 12))

        def session(name):
            return JournalSession(Path(tmp)/name, fixture(day), symbol="US100.cash",
                                  source_id="fixture", model_id="fixture")

        def capture(j):
            display = ArchiveDisplay(j, tmp)
            display.publish()
            v, f = display.read_pair()
            self.assertEqual(f[:2], ["P7OV2", "A"])
            self.assertEqual(int(f[14]), at)
            self.assertEqual(len(f), 46+30*8)
            self.assertEqual(list(map(int, f[45:-1:8])), list(range(at-1800000, at, 60000)))
            self.assertEqual(v["journal_digest"], j.last_digest)
            return f[:4]+f[5:6]+f[7:]

        with TemporaryDirectory() as tmp:
            with session("direct") as j:
                count = advance_archive(j, ms, bid, ask, bars, at+5000)
                self.assertEqual(count, len(ms)-1)
                direct = capture(j)
                digest = j.last_digest
            with session("direct") as j:
                self.assertEqual(j.last_digest, digest)
                self.assertEqual(capture(j), direct)
            with session("split") as j:
                advance_archive(j, ms, bid, ask, bars, at-1234)
                advance_archive(j, ms, bid, ask, bars, at+5000)
                self.assertEqual(capture(j), direct)
                from src.adaptive_journal import FeedBatch
                current = ArchiveDisplay(j, tmp)
                for age in (0, 5000, 5001):
                    if age:
                        j.append(FeedBatch(at+5000+age, (), ()))
                    current.publish()
                    state, frame = current.read_pair()
                    geometry = frame[16:23]+frame[29:37]+frame[45:]
                    if not age:
                        fixed = geometry
                    self.assertEqual(geometry, fixed)
                    self.assertEqual(state["structural_ready"], True)
                    self.assertEqual(state["ghost_ready"], age <= 5000)
                    self.assertEqual(frame[44], "GAUSS" if age <= 5000 else "N/A")
                    if age > 5000:
                        self.assertEqual(frame[23:29], ["NA"]*6)