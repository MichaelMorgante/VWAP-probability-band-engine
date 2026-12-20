import unittest
from datetime import date
from src.adaptive_clock import SessionClock,Quote,GridSample
from src.adaptive_geometry import LocalState,StructuralState
from src.adaptive_features import GeometryContext,NativeReturns
from src.adaptive_scheduled_release import *
from src.adaptive_scheduled_events import *

class ScheduledEvents(unittest.TestCase):
    def test_common_support_and_fresh_release(self):
        clock=SessionClock(date(2025,7,9))
        states={m:LocalState(clock,model=m) for m in GHOST_MODELS}
        contexts={m:GeometryContext(m) for m in GHOST_MODELS}
        history=NativeReturns(clock,step_s=1,age_limit_s=5,native_price="midpoint")
        for i in range(7201):
            t=clock.context_ms+1000*i
            bid=100.+.1*(i%7)
            sample=GridSample(clock.session,t,1,Quote(t,i,bid,bid+.5),True)
            history.update(sample)
            for m,state in states.items():
                if t==state.next_ms:
                    contexts[m].update(state.update(sample))
        o=scheduled_event_origin(history,contexts,t)
        self.assertTrue(o.common_ready)
        releases=load_scheduled_releases(GHOST_ARCHIVE,"midpoint")
        forecasts=issue_scheduled_events(o,releases)
        self.assertEqual(len(forecasts),6)
        for f in forecasts:
            self.assertEqual(f.status,"ready")
            self.assertEqual(f.release.effective,date(2025,7,1))
            self.assertAlmostEqual(sum(f.probabilities),1.)
            self.assertEqual(f.expiry_ms,t+60000)
        del contexts["m120_H60_5s"]
        bad=scheduled_event_origin(history,contexts,t)
        self.assertFalse(bad.common_ready)
        self.assertTrue(all(f.probabilities is None for f in issue_scheduled_events(bad,releases)))

    def test_structural_support_only(self):
        clock=SessionClock(date(2025,7,9))
        self.assertEqual(StructuralState(clock,half_life=5).model,"RMS5")
        self.assertEqual(GeometryContext("RMS5").step,60)