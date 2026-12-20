import unittest
from datetime import date
from pathlib import Path

from src.adaptive_clock import PreviousQuoteGrid, Quote, SessionClock
from src.adaptive_seasonality import SeasonalProfile
from src.adaptive_variation import HAR_ARCHIVE, load_har_releases, MidpointVariation, SeasonalEWMA


class VariationTests(unittest.TestCase):
    def test_seed_gap_positive(self):
        state=SeasonalEWMA(1,60)
        for _ in range(299): state.update(0.)
        self.assertIsNone(state.level)
        state.update(0.)
        self.assertAlmostEqual(state.level,2**-5)
        state.update(None)
        self.assertIsNone(state.level)

    def test_profile_and_original_har(self):
        d=date(2025,7,9); c=SessionClock(d)
        p=SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(5.,)*26,(1.,)*20)
        with self.assertRaises(ValueError):
            SeasonalProfile(d,d,100,"fixture",(1.,)*26,(5.,)*26,(1.,)*20)
        releases=load_har_releases(Path(HAR_ARCHIVE))
        v=MidpointVariation(c,p,5,releases)
        g={step:PreviousQuoteGrid(c,step_s=step) for step in (1,5)}
        for j in range(7201):
            q=Quote(c.context_ms+1000*j,j,100+j*.01,101+j*.01)
            for step in (1,5):
                g[step].observe(q)
                if j%step==0:
                    v.update(step,g[step].publish(q.timestamp_ms))
        f={x.model:x for x in v.issue(c.context_ms+7200000,300)}
        self.assertTrue(all(x.expected_rv>0 for x in f.values()))
        self.assertEqual(f["HAR-RV 5s"].release.effective.month,7)
        self.assertAlmostEqual(f["Past-level persistence"].expected_rv,.03,places=9)
        self.assertEqual(f["HAR-RV 5s"].target,"future_1s_realized_variation")


if __name__=="__main__":
    unittest.main()