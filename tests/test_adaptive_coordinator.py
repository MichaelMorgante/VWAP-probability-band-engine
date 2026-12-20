import unittest
from datetime import date
from types import SimpleNamespace
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_coordinator import AdaptiveCoordinator,PRIMARY_LOCAL
from src.adaptive_seasonality import SeasonalProfile


def fixture(d,profile=None):
    return SimpleNamespace(session=d,profile=profile,har=(),economic_shapes=(),
        contact_scale=None,structural_transition=None,occupancy=(),reach=(),
        reach_marginals=(),midpoint=(),midpoint_atoms=(),common_path=(),fine=(),
        raw_competing=(),completed_laws=(),scheduled_midpoint=(),scheduled_bid=(),
        held_shapes=(),held_ghost=(),held_structural=(),status="fixture")


class CoordinatorTests(unittest.TestCase):
    def test_ordering_and_shared_clock(self):
        d=date(2025,7,9); c=SessionClock(d); t=c.context_ms
        pr=SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(1.,)*26,(1.,)*20)
        a=AdaptiveCoordinator(fixture(d,pr))
        q=(Quote(t,0,100.,101.),Quote(t+5000,1,101.,102.),Quote(t+5000,2,102.,103.))
        out=a.advance(t+5000,quotes=q)
        self.assertIs(a.mid,a.variation.one)
        self.assertEqual(a.strict_bid.samples[-1].quote,q[0])
        self.assertEqual(a.mid.samples[-1].quote,q[-1])
        self.assertEqual(a.variation.five.samples[-1].quote,q[-1])
        self.assertEqual(a.latest_local[PRIMARY_LOCAL].quote_sequence,2)
        self.assertEqual(out[-1].quote_group,q[1:])
        b=BidBar(t,100,103,99,102,1)
        a.advance(t+60000,bars=(b,))
        self.assertIs(a.completed.structural,a.solid["RMS15"])
        self.assertIs(a.completed.minute,a.minute)
        self.assertEqual(a.solid["RMS15"].last.close,102)
        self.assertEqual(a.minute.closes[t+60000],102)
        self.assertFalse(a.mid.samples[-1].valid)

    def test_split_prefix_and_missing_profile(self):
        d=date(2025,7,9); c=SessionClock(d); t=c.context_ms
        a,b=(AdaptiveCoordinator(fixture(d)) for _ in range(2))
        q=tuple(Quote(t+i*1000,i,100.+i*.01,101.+i*.01) for i in range(61))
        bar=BidBar(t,100,101,99,100.59,10)
        one=a.advance(t+60000,quotes=q,bars=(bar,))
        split=b.advance(t+29999,quotes=q[:30])+b.advance(t+60000,quotes=q[30:],bars=(bar,))
        self.assertEqual(one,split)
        self.assertIsNone(b.minute)
        self.assertIsNone(b.variation)
        self.assertEqual(b.solid["RMS15"].last.close,100.59)