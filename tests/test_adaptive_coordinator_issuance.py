import unittest
from datetime import date
from math import sin
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_coordinator import AdaptiveCoordinator
from src.adaptive_seasonality import SeasonalProfile
from test_adaptive_coordinator import fixture
from test_adaptive_path_release import fixture as path_fixture
from src.adaptive_economic_context import load_economic_shapes,CE_SHAPE_ARCHIVE

class IssuanceTests(unittest.TestCase):
    def test_first_scheduled_origin(self):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.context_ms
        profile=SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(1.,)*26,(1.,)*20)
        cal=fixture(d,profile)
        cal.common_path=(path_fixture(),)
        cal.economic_shapes=load_economic_shapes(CE_SHAPE_ARCHIVE)
        a=AdaptiveCoordinator(cal)
        q=tuple(Quote(t+i*1000,i,100.+.001*i+.1*sin(i/11),
                      100.5+.001*i+.1*sin(i/11)) for i in range(7201))
        bars=[]
        for i in range(0,7200,60):
            prices=[v.bid for v in q[i:i+60]]
            bars.append(BidBar(t+i*1000,prices[0],max(prices),min(prices),prices[-1],60))
        updates=a.advance(t+7200000,quotes=q,bars=bars)
        issue=updates[-1].forecasts
        self.assertEqual(issue.origin_ms,clock.at(9,30))
        self.assertEqual(len(issue.reach),6)
        self.assertEqual(len(issue.midpoint_terminal),18)
        self.assertEqual(len(issue.minute_variation),4)
        self.assertEqual(len(issue.structural_transition),4)
        self.assertIsNotNone(issue.bid_terminal)
        self.assertEqual(issue.bid_terminal.path.origin.native_bid,bars[-1].close)
        self.assertEqual(a.strict_bid.samples[-1].quote,q[-2])
        self.assertEqual(a.mid.samples[-1].quote,q[-1])
        self.assertEqual(len(issue.executable),2)
        self.assertTrue(all(r.path is issue.bid_terminal.path for r in issue.executable))
        self.assertTrue(issue.bid_terminal.path.ready)
        self.assertTrue(all(r.ready for r in issue.executable))
        before=issue.bid_terminal.path.origin
        a.advance(t+7201000,quotes=(Quote(t+7201000,7201,115.,115.5),))
        self.assertEqual(issue.bid_terminal.path.origin,before)

    def test_missing_profile_and_quotes(self):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.context_ms
        a=AdaptiveCoordinator(fixture(d))
        bars=tuple(BidBar(t+i*60000,100,101,99,100,1) for i in range(120))
        out=a.advance(t+7200000,bars=bars)[-1].forecasts
        self.assertIsNone(out.bid_terminal)
        self.assertEqual(out.midpoint_terminal,())
        self.assertEqual(len(out.reach),6)
        self.assertTrue(all(r.status=="state_unavailable" for r in out.reach))
        self.assertEqual(out.executable_status,"calibration_unavailable")

if __name__=="__main__":
    unittest.main()