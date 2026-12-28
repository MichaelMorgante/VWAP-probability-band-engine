import tempfile
import unittest
from datetime import date
from math import sin
from pathlib import Path

from scripts.adaptive_display import replay_header
from src.adaptive_clock import BidBar, Quote, SessionClock
from src.adaptive_journal import FeedBatch, JournalSession
from src.adaptive_m15_view import read_m15_snapshot, select_m15
from src.adaptive_overlay import write_overlay
from src.adaptive_seasonality import SeasonalProfile
from src.adaptive_snapshot import snapshot, write_snapshot
from test_adaptive_coordinator import fixture
from test_adaptive_path_release import fixture as path_fixture


class DisplayTests(unittest.TestCase):
    def test_daylight_saving_and_missing_quote(self):
        for month, day, uk in ((3, 7, "14:30"), (3, 10, "13:30"),
                               (3, 31, "14:30"), (10, 27, "13:30"),
                               (11, 3, "14:30")):
            d = date(2025, month, day)
            t = SessionClock(d).at(9, 30)
            v = dict(mode="archive_replay", candidate_id=None,
                     feed_status="admitted_archive_prefix", symbol="US100.cash",
                     session=str(d), session_complete=False, watermark_ms=t,
                     generated_utc_ms=t, quote_timestamp_ms=None, sequence=1,
                     age_limit_s=5, quote_ready=False, ghost=None, ghost_ready=False,
                     structural=None, structural_ready=False)
            self.assertIn("UK "+uk, replay_header(v)[1])
            self.assertIn("missing", replay_header(v)[3])
            self.assertIn("unavailable", replay_header(v)[2])
            for change in (dict(quote_timestamp_ms=t+1), dict(ghost_ready=True),
                           dict(mode="provisional_shadow"), dict(quote_ready=True)):
                with self.assertRaises(ValueError):
                    replay_header(v | change)

    def test_one_committed_prefix(self):
        d = date(2025, 7, 9)
        c = SessionClock(d)
        t = c.context_ms
        profile = SeasonalProfile(d, date(2025, 7, 8), 100, "fixture",
                                  (1.,)*26, (1.,)*26, (1.,)*20)
        cal = fixture(d, profile)
        cal.common_path = (path_fixture(),)

        def price(k):
            return 100 + .001*k + .1*sin(k/11)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state, frame = root/"state.json", root/"adaptive_overlay.frame"
            with JournalSession(root/"j.sqlite", cal, symbol="US100.cash",
                                source_id="fixture", model_id="fixture") as j:
                for i in range(0, 7200, 60):
                    lo = i+1 if i else 0
                    quotes = tuple(Quote(t+k*1000, k, price(k), price(k)+.1)
                                   for k in range(lo, i+61))
                    x = [price(k) for k in range(i, i+60)]
                    bar = BidBar(t+i*1000, x[0], max(x), min(x), x[-1], 71)
                    j.append(FeedBatch(t+(i+60)*1000, quotes, (bar,)))
                origin = c.at(9, 30)
                issued = j.m15_issuances
                self.assertEqual(len(issued), 2)
                for age in (321, 5000, 5001):
                    j.append(FeedBatch(origin+age, (), ()))
                    v = snapshot(j)
                    write_snapshot(state, v)
                    write_overlay(frame, j, v, offset_minutes=0)
                    saved, rows, asof = read_m15_snapshot(
                        state, model_id="fixture", candidate_id=None, now_ms=0)
                    header = replay_header(saved)
                    f = frame.read_text(encoding="ascii").split("|")
                    self.assertEqual(len(f), 46)
                    self.assertEqual(f[:7], ["P7OV1", "A", v["symbol"], str(d),
                                     str(j.last_id), str(asof), str(v["generated_utc_ms"])])
                    self.assertEqual(asof, origin+age)
                    self.assertIn(f"age {age} ms", header[3])
                    self.assertEqual(f[12:14], ["1", "1" if age <= 5000 else "0"])
                    self.assertAlmostEqual(float(f[16]), saved["structural"]["centre"], 9)
                    self.assertEqual(int(f[14]), origin)
                    if age <= 5000:
                        self.assertEqual(int(f[15]), origin + (age//5000)*5000)
                        for field, level in zip(f[23:29], saved["ghost"]["levels"], strict=True):
                            self.assertAlmostEqual(float(field), level, 9)
                    else:
                        self.assertEqual(f[23:29], ["NA"]*6)
                        self.assertIn("midpoint unavailable", header[4])
                    self.assertEqual(rows, issued)
                    self.assertEqual(select_m15(rows, asof), (issued[0],))
                    self.assertEqual(issued[0].expiry_ms, c.at(9, 45))
                    if age == 321:
                        print("SYNTHETIC DISPLAY CHECK", *header, f[42], sep="\n")

class OccupancyHeader(unittest.TestCase):
    def test_labels_and_inconsistent_releases(self):
        from src.adaptive_occupancy import MODEL

        d = date(2025, 7, 9)
        t = SessionClock(d).at(10, 0)
        g = dict(native_price="midpoint", publication_ms=t, model=MODEL,
                 target="descriptive_occupancy", release_date=None,
                 status="raw_gaussian_fallback")
        v = dict(mode="archive_replay", candidate_id=None,
                 feed_status="admitted_archive_prefix", symbol="US100.cash",
                 session=str(d), session_complete=False, watermark_ms=t,
                 generated_utc_ms=t, quote_timestamp_ms=t, sequence=1,
                 age_limit_s=5, quote_ready=True, ghost=g, ghost_ready=True,
                 structural=None, structural_ready=False)
        self.assertIn("GAUSS | Gaussian fallback", replay_header(v)[-1])
        g["release_date"] = "2025-07-01"
        with self.assertRaises(ValueError):
            replay_header(v)
        g["status"] = "empirical_descriptive"
        self.assertIn("EMP | effective 2025-07-01 | descriptive only", replay_header(v)[-1])
        for change in (dict(release_date="2025-07-10"), dict(release_date=None),
                       dict(target="terminal"), dict(status="unknown")):
            with self.assertRaises(ValueError):
                replay_header(v | dict(ghost=g | change))
        self.assertEqual(replay_header(v | dict(ghost_ready=False, ghost=None))[-1],
                         "Ghost occupancy unavailable")