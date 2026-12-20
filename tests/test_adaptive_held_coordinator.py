import unittest
from datetime import date
from math import sin
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_coordinator import AdaptiveCoordinator
from src.adaptive_held_release import GHOST_TIMING_SHAPES,load_held_ghost_shapes
from test_adaptive_coordinator import fixture

class HeldCoordinatorTests(unittest.TestCase):
    def test_intrasecond_due_in_batch_and_partial_watermark(self):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.context_ms
        cal=fixture(d)
        cal.held_shapes=load_held_ghost_shapes(GHOST_TIMING_SHAPES)
        q=tuple(Quote(t+i*1000+123,i,100+sin(i/3),100.1+sin(i/3)) for i in range(7380))
        bars=[]
        for i in range(0,7380,60):
            p=[v.bid for v in q[i:i+60]]
            bars.append(BidBar(t+i*1000,p[0],max(p),min(p),p[-1],60))
        end=t+7380000
        a,b=AdaptiveCoordinator(cal),AdaptiveCoordinator(cal)
        full=a.advance(end,quotes=q,bars=bars)
        cut=t+7277550
        split=b.advance(cut,quotes=tuple(x for x in q if x.timestamp_ms<=cut),
                        bars=tuple(x for x in bars if x.completion_ms<=cut))
        split+=b.advance(end,quotes=tuple(x for x in q if x.timestamp_ms>cut),
                         bars=tuple(x for x in bars if x.completion_ms>cut))
        def summary(rows):
            return [(v.timestamp_ms,tuple((f.risk.origin.origin_ms,f.risk.side,
                     f.risk.scenario.name,f.model,f.status) for f in v.held_forecasts),
                     tuple((f.risk.origin.origin_ms,f.risk.side,f.risk.status) for f in v.held_outcomes))
                    for v in rows if v.held_forecasts or v.held_outcomes]
        self.assertEqual(summary(full),summary(split))
        origins=[o for v in full for o in v.held_origins if o.track=="ghost"]
        self.assertTrue(origins)
        self.assertTrue(any(v.timestamp_ms%1000==123 and v.held_forecasts for v in full))
        self.assertTrue(all(c.level_index<6 for v in full for c in v.raw_contacts))
        self.assertTrue(any(y.risk.origin.track=="ghost" for v in full for y in v.held_outcomes))

if __name__=="__main__": unittest.main()