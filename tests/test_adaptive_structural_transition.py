import unittest
from datetime import date
import numpy as np
import pandas as pd
from src.adaptive_clock import SessionClock,BidBar
from src.adaptive_geometry import StructuralState
from src.adaptive_structural_transition import (
    TransitionProfile,TransitionFit,TransitionRelease,StructuralTransitionState,
    transition_panel,MODELS,COMMON)


class TransitionTests(unittest.TestCase):
    def test_prefix_and_common_support(self):
        d=date(2025,7,9); c=SessionClock(d)
        p=TransitionProfile(d,date(2025,7,8),100,(2.,)*20,(10.,)*20)
        fits=tuple(TransitionFit(d,p.latest_training_session,80,1000,h,m,
                  (0.,)*len(cols),(1.,)*len(cols),(0.,)*len(cols),.2)
                  for h in (15,30) for m,cols in MODELS.items())
        r=TransitionRelease(p,fits,"fixture")
        g=StructuralState(c); s=StructuralTransitionState(c,r)
        for i in range(150):
            t=c.context_ms+i*60000
            close=100.+np.sin(i/3)+i/100
            b=BidBar(t,close,close+.1,close-.1,close,10.)
            a=g.update(b,as_of_ms=b.completion_ms)
            s.update(b,a,g.cum_v)
        out=s.issue(b.completion_ms)
        self.assertEqual(len(out),4)
        self.assertTrue(all(f.status=="ready" for f in out))
        self.assertAlmostEqual(out[0].predicted_log_change,.2)
        self.assertAlmostEqual(out[0].predicted_log_future_mean_variance,
                               np.log(out[0].past_variance)+.2)
        ix=pd.date_range(pd.Timestamp(c.anchor_ms+60000,unit="ms",tz="UTC"),periods=len(s.rows),freq="min")
        frame=pd.DataFrame(s.rows,index=ix,columns=("close","width","reference_weight","tick_volume"))
        pd.testing.assert_frame_equal(transition_panel(frame,p).iloc[:50],transition_panel(frame.iloc[:50],p))
        frame.iloc[-1,frame.columns.get_loc("tick_volume")]=0
        self.assertTrue(np.isnan(transition_panel(frame,p).iloc[-1]["activity"]))