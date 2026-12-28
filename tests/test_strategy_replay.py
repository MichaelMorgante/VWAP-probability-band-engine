from dataclasses import fields, replace
from datetime import date
import unittest

import numpy as np

from src.adaptive_calibration import SessionCalibration
from src.adaptive_clock import BidBar, Quote, SessionClock
from src.adaptive_path_release import PathRelease
from src.adaptive_replay import AdaptiveReplay
from src.adaptive_seasonality import SeasonalProfile
from src.strategy_execution import Rules
from src.strategy_replay import controls, simulate


def fixture():
    d, prior = date(2025, 6, 3), date(2025, 6, 2)
    clock = SessionClock(d)
    data = {f.name: () for f in fields(SessionCalibration)}
    profile = SeasonalProfile(d, prior, 80, "fixture", (1.,)*26, (1.,)*26, (1.,)*20)
    events = np.zeros((3, 4, 8))
    events[:, :, :2] = 1
    events[:, :, 3] = np.nan
    path = PathRelease(d, prior, 80, "fixture",
                       np.array([[-.1]*3, [0.]*3, [.1]*3]), events)
    data.update(session=d, profile=profile, status="profile_available",
                candidate_id=None, contact_scale=None, structural_transition=None,
                empirical_archive_sha256="fixture", common_path=(path,))
    t = clock.context_ms
    quotes = tuple(Quote(t+1000*i+100, i, 100+i%13, 101+i%13)
                   for i in range(8100))
    bars = tuple(BidBar(t+60000*i, 100, 112, 100, 100+(60*i+59)%13, 60)
                 for i in range(135))
    return SessionCalibration(**data), quotes, bars, Rules(clock.at(9,30), clock.at(9,32))


class Bridge(unittest.TestCase):
    def test_prefix(self):
        c, q, bars, r = fixture()
        end = r.close+r.cap
        one = simulate(c, q, bars, r, controls())
        altered = tuple(replace(x, bid=300, ask=301) if x.timestamp_ms > end else x for x in q)
        two = simulate(c, altered, bars, r, controls(), batch=17123)
        self.assertEqual(one[1:], two[1:])
        for k in one[0]:
            a, b = one[0][k], two[0][k]
            self.assertEqual((a.rows, a.equity), (b.rows, b.equity))
        self.assertEqual(one[0]["LONG"].rows[0]["entry"], r.start+100)
        self.assertEqual(one[0]["LONG"].rows[0]["exit"], r.close+100)
        self.assertEqual(one[0]["FLAT"].cash, 0.)
        direct = AdaptiveReplay(c, q, bars)
        updates = [u for u in direct.run(r.start) if u.timestamp_ms == r.start]
        u, = updates
        s, = [x for x in u.structural if x.model == "RMS15"]
        self.assertEqual(one[1][0]["u1"], u.occupancy.levels[3] if
                         one[1][0]["model"] != "RMS15" else s.levels[3])
        self.assertEqual(next(x["l1"] for x in one[1] if x["model"] != "RMS15"),
                         u.occupancy.levels[2])
        law = u.forecasts.bid_terminal.m5.require_law()
        m = next(x for x in one[2] if x["forecast"] == "m5")
        self.assertEqual(m["q05"], law.ppf(.05))
        self.assertEqual(m["expiry"], r.start+300000)