"""Synthetic release routing through the canonical archive display."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.adaptive_playback import advance_archive
from scripts.adaptive_publication import ArchiveDisplay
from src.adaptive_calibration import CalibrationCatalogue
from src.adaptive_clock import BidBar, SessionClock
from src.adaptive_empirical_releases import EmpiricalCalibrations
from src.adaptive_journal import JournalSession
from src.adaptive_occupancy import OccupancyRelease
from src.adaptive_seasonality import SeasonalProfile


class ArchiveOccupancy(unittest.TestCase):
    def test_release_boundary_and_restart(self):
        day = date(2025, 7, 9)
        c = SessionClock(day)
        profile = SeasonalProfile(day, date(2025, 7, 8), 100, "fixture",
                                  (1.,)*26, (1.,)*26, (1.,)*20)

        def release(effective, last, scale):
            return OccupancyRelease(date(2025, 7, effective), date(2025, 7, last),
                                    80, 10000, "fixture",
                                    tuple(scale*x for x in (-3., -2., -1., .8, 1.7, 2.4)))

        old = release(3, 2, .9)
        current = release(9, 8, 1.)
        future = release(10, 9, 2.)
        invalid = release(8, 8, 3.)

        def select(profiles, releases):
            catalogue = CalibrationCatalogue(
                profiles=profiles, contact_scales={}, occupancy=releases,
                economic_shapes=(), held_shapes=(), har=(), fine=(), common_path=(),
                reach=(), midpoint=(), empirical=EmpiricalCalibrations((), (), "fixture"),
                completed_laws=(), raw_competing=(), scheduled_midpoint=(),
                scheduled_bid=(), held_ghost=(), held_structural=())
            return catalogue.for_session(day)

        releases = (old, invalid, current, future)
        self.assertEqual(select({}, releases).occupancy, ())
        self.assertEqual(select({day: profile}, (future,)).occupancy, ())
        cal = select({day: profile}, releases)
        self.assertEqual(cal.occupancy, (old, current))
        start, stop = c.context_ms, c.at(9, 7)+5000
        ms = list(range(start, stop+1, 5000))
        bid = [100+(i % 19)/100 for i in range(len(ms))]
        ask = [x+.1 for x in bid]
        bars = []
        for i in range(97):
            x = bid[i*12:i*12+12]
            bars.append(BidBar(start+i*60000, x[0], max(x), min(x), x[-1], 12))

        with TemporaryDirectory() as tmp:
            for restart in (False, True):
                with JournalSession(Path(tmp)/"test.sqlite", cal, symbol="US100.cash",
                                    source_id="fixture", model_id="synthetic-occupancy") as j:
                    if not restart:
                        advance_archive(j, ms, bid, ask, bars, stop)
                    view = ArchiveDisplay(j, tmp)
                    view.publish()
                    v, f = view.read_pair()
                    g = v["ghost"]
                    self.assertEqual(j.engine.latest_occupancy.release, current)
                    self.assertEqual(g["status"], "empirical_descriptive")
                    self.assertEqual(g["release_date"], day.isoformat())
                    self.assertEqual(f[44], "EMP")
                    self.assertEqual(int(f[15]), stop)
                    expected = [g["centre"]+g["width"]*k for k in current.multipliers]
                    self.assertEqual(g["levels"], expected)
                    self.assertEqual(f[23:29], [format(x, ".10f") for x in expected])
                    self.assertFalse(v["m15_issuances"])
                    if not restart:
                        original = (j.last_digest, g)
                    self.assertEqual((j.last_digest, g), original)