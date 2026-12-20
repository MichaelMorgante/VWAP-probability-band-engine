import unittest
from datetime import date
from hashlib import sha256
import numpy as np
from src.adaptive_contacts import BoundaryGeometry
from src.adaptive_boundary_reach import ReachOrigin,ReachRelease,ReachMarginals,issue_reach,load_reach_releases,PARAMETERS

class BoundaryReach(unittest.TestCase):
    def test_tail_inclusion_and_release(self):
        dt=date(2025,7,9)
        g=BoundaryGeometry(dt,60000,"Structural",100.,1.,(97,98,99,101,102,103),None)
        o=ReachOrigin(dt,60000,g.system,"bid",5,g,100.,1.,(2,3))
        a=np.array([[-2.,0.,-1.],[-1.,1.,0.],[0.,2.,1.]],dtype="<f8")
        r=ReachRelease(g.system,date(2025,7,1),date(2025,6,30),300,60,3,
                       sha256(a.tobytes()).hexdigest(),"fixture",(.5,.5),(.5,.5),((.1,)*5,(.2,)*5))
        self.assertIsNone(issue_reach(o,300,[r]).fixed_empirical)
        q=issue_reach(o,300,[r],[ReachMarginals(r,a)])
        np.testing.assert_allclose(q.fixed_empirical,(2/3,2/3))
        self.assertEqual(q.moving_empirical_bins,(.1,.2))
        np.testing.assert_allclose(q.terminal_empirical_zones,(0.,0.,1/3,2/3,0.,0.,0.))
        self.assertAlmostEqual(sum(q.terminal_brownian_zones),1.)
        self.assertIsNone(issue_reach(o,300,[r]).terminal_empirical_zones)
        self.assertEqual(issue_reach(o,900,[r]).status,"control_only")
        with self.assertRaises(ValueError):
            ReachMarginals(r,a+1)

    def test_released_reach_parameters(self):
        releases=load_reach_releases(PARAMETERS)
        self.assertEqual(len(releases),52)
        for r in releases:
            if r.horizon_s==300 and r.system=="Structural" and r.effective==date(2025,4,3):
                self.assertEqual(r.training_paths,15145)
                self.assertAlmostEqual(r.moving_bins[0][0],.7952491261500563)

    def test_scheduled_origin_and_strict_neighbours(self):
        from src.adaptive_clock import SessionClock,Quote,GridSample
        from src.adaptive_contacts import RawContactState
        from src.adaptive_features import NativeReturns
        from src.adaptive_boundary_reach import reach_origin
        clock=SessionClock(date(2025,7,9))
        state=RawContactState(clock,"Structural")
        history=NativeReturns(clock,step_s=1,age_limit_s=5,native_price="bid")
        for i in range(7201):
            t=clock.context_ms+i*1000
            p=100.+.1*(i%2)
            q=Quote(t,i,p,p+.5)
            state.observe_group((q,))
            if i%60==0:
                state.publish(BoundaryGeometry(clock.session,t,state.system,100.,1.,
                              (97.,98.,99.,100.,101.,102.),None))
            history.update(GridSample(clock.session,t,1,q,True))
        origin=reach_origin(state,history,t)
        self.assertTrue(origin.ready)
        self.assertEqual(origin.nearest,(2,4)) # price equals index 3, so skip it
        self.assertAlmostEqual(origin.scale,np.sqrt(3.))
        self.assertAlmostEqual(origin.distances[0],1/np.sqrt(3.))