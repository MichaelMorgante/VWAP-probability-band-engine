import unittest
from datetime import date
from src.adaptive_clock import SessionClock,Quote,GridSample
from src.adaptive_contacts import RawContactState,BoundaryGeometry
from src.adaptive_held_release import load_held_ghost_shapes,GHOST_TIMING_SHAPES
from src.adaptive_features import NativeReturns
from src.adaptive_held_risk import held_price_context,held_origin_from_contact

class HeldOriginTests(unittest.TestCase):
    def test_exact_reference_contact_prior_occupation(self):
        clock=SessionClock(date(2025,7,9)); t=clock.at(9,30)
        shape=next(x for x in load_held_ghost_shapes(GHOST_TIMING_SHAPES)
                   if x.effective==date(2025,7,1))
        state=RawContactState(clock,"Local empirical",timing_history=True)
        history=NativeReturns(clock,step_s=1,age_limit_s=5,native_price="midpoint")
        q=[]; contacts=[]
        # Last minute strictly below centre; 300s of nonzero supported RV.
        for i in range(7201):
            ms=clock.context_ms+i*1000
            mid=100.1 if i==7200 else 99.7+.1*(i%2)
            quote=Quote(ms,i,mid-.05,mid+.05)
            q.append(quote)
            contacts=state.observe_group((quote,))
            if i%5==0:
                state.publish(BoundaryGeometry(clock.session,ms,state.system,100.,1.,
                    tuple(100.+v for v in shape.multipliers),1,shape,5))
            history.update(GridSample(clock.session,ms,1,quote,True))
        a=next(x for x in contacts if x.level_index==6)
        self.assertEqual(a.prior_occupation,1.)
        self.assertTrue(a.timing_geometry_ready)
        origin=held_origin_from_contact(a,held_price_context(history,q,t))
        self.assertTrue(origin.ready)
        self.assertEqual(origin.b0,100.)