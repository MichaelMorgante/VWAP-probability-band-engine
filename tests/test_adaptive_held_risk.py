import unittest
from datetime import date
from math import log1p
import numpy as np
from src.adaptive_clock import SessionClock, Quote, GridSample
from src.adaptive_features import NativeReturns
from src.adaptive_contacts import BoundaryGeometry
from src.adaptive_executable_risk import QUOTE,STRESS
from src.adaptive_held_release import *
from src.adaptive_held_risk import *

class HeldRiskTests(unittest.TestCase):
    def make(self,track="ghost"):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.at(10,0)+1000
        native="midpoint" if track=="ghost" else "bid"
        h=NativeReturns(clock,step_s=1,age_limit_s=5,native_price=native)
        quotes=[]
        for j in range((t-clock.context_ms)//1000+1):
            ms=clock.context_ms+j*1000; p=100.+(j%2)*.5
            q=Quote(ms,j,p,p+.2); quotes.append(q); h.update(GridSample(d,ms,1,q,True))
        ctx=held_price_context(h,quotes,t)
        self.assertTrue(ctx.distance_ready)
        vals=dict(zip((GPRICE if track=="ghost" else SPRICE)[:-1],ctx.values))
        self.assertAlmostEqual(ctx.scale,np.sqrt(60 if track=="ghost" else 300)*.5)
        self.assertAlmostEqual(vals["ret5"],quotes[-1].bid-quotes[-6].bid)
        shape=None
        if track=="ghost":
            shape=next(r for r in load_held_ghost_shapes(GHOST_TIMING_SHAPES) if r.effective==date(2025,7,1))
        b=tuple(100.+v for v in shape.multipliers) if shape else (97.,98.,99.,101.,102.,103.)
        g=BoundaryGeometry(d,t-1000,"Local empirical" if shape else "Structural",100.,1.,b,
                           1 if shape else None,shape,5 if shape else None)
        o=HeldOrigin(track,ctx,g,6,1,.5,True)
        self.assertTrue(o.ready)
        return h,quotes,o

    def test_ghost_fill_survival_and_forecast(self):
        h,q,o=self.make()
        s=HeldRiskState(o,"long",STRESS)
        base=q[-1].bid
        for i in range(1,6):
            t=o.origin_ms+1000*i
            x=Quote(t,q[-1].sequence+1,base,base+.2)
            q.append(x); h.update(GridSample(o.session,t,1,x,True)); s.observe_group((x,))
        risk=s.advance(o.origin_ms+5000)
        self.assertEqual(risk.status,"AT_RISK")
        self.assertAlmostEqual(risk.entry_price,base+.7)
        now=held_price_context(h,q,risk.as_of_ms)
        shape=o.geometry.release
        g=BoundaryGeometry(o.session,risk.as_of_ms-1000,"Local empirical",100.,1.,
                          o.geometry.levels,1,shape,5)
        out=issue_held(risk,now,g,load_held_releases(GHOST_HELD_ARCHIVE,"ghost"))
        self.assertEqual(len(out),3)
        for f in out:
            self.assertEqual(f.status,"ready")
            self.assertEqual(f.expiry_ms,o.origin_ms+60000)
            self.assertAlmostEqual(sum(f.probabilities),1.)

    def test_fill_group_excluded_ties_gap_and_no_fill(self):
        _,q,o=self.make()
        start=o.origin_ms; p=q[-1].bid; i=q[-1].sequence
        s=HeldRiskState(o,"long",QUOTE)
        s.observe_group((Quote(start+100,i+1,p,p+.2),Quote(start+100,i+2,p-20,p-19.8)))
        self.assertEqual(s.status,"AT_RISK")
        s.observe_group((Quote(start+200,i+3,p+20,p+20.2),Quote(start+200,i+4,p-20,p-19.8)))
        self.assertEqual(s.advance(start+5000).status,"AMBIGUOUS")
        s=HeldRiskState(o,"short",STRESS)
        s.observe_group((Quote(start+100,i+1,p,p+.2),))
        self.assertEqual(s.advance(start+5000).status,"NO_FILL")
        s=HeldRiskState(o,"short",STRESS)
        s.observe_group((Quote(start+300,i+1,p,p+.2),))
        self.assertEqual(s.advance(start+15000).status,"CENSORED")

    def test_structural_next_completed_minute_and_price_context(self):
        h,q,o=self.make("structural")
        s=HeldRiskState(o,"short",QUOTE)
        t0=o.origin_ms; base=q[-1].bid
        for i in range(1,60):
            t=t0+i*1000
            x=Quote(t,q[-1].sequence+1,base,base+.2)
            q.append(x); h.update(GridSample(o.session,t,1,x,True)); s.observe_group((x,))
        risk=s.advance(t)
        self.assertEqual(risk.status,"AT_RISK")
        now=held_price_context(h,q,t)
        g=BoundaryGeometry(o.session,t,"Structural",100.,1.,o.geometry.levels,None)
        out=issue_held(risk,now,g,load_held_releases(SOLID_HELD_ARCHIVE,"structural"))
        self.assertEqual([f.model for f in out],["Pooled","Price"])
        self.assertTrue(all(f.status=="ready" for f in out))
        self.assertTrue(all(f.expiry_ms==t0+300000 for f in out))