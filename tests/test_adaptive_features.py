import unittest
from datetime import date

from src.adaptive_clock import Quote, SessionClock, PreviousQuoteGrid
from src.adaptive_features import NativeReturns, scheduled_price_context, GeometryContext, PriceContext
from src.adaptive_geometry import StructuralPublication


class FeatureTests(unittest.TestCase):
    def test_inclusive_and_strict_ties(self):
        c=SessionClock(date(2025,7,9)); t=c.context_ms
        inc=PreviousQuoteGrid(c,step_s=5)
        strict=PreviousQuoteGrid(c,step_s=5,strict_before=True)
        self.assertFalse(strict.publish(t).valid)
        q=Quote(t,0,100,102)
        inc.observe(q); strict.observe(q)
        self.assertEqual(inc.publish(t).quote,q)
        for j,b in ((1,101),(2,103)):
            inc.observe(Quote(t+5000,j,b,b+2))
        self.assertEqual(inc.publish(t+5000).quote.bid,103)
        self.assertEqual(strict.publish(t+5000).quote.bid,100)
        strict.observe(Quote(t+5000,1,101,103))
        strict.observe(Quote(t+5000,2,103,105))
        self.assertEqual(strict.publish(t+10000).quote.bid,103)
        with self.assertRaises(ValueError):
            strict.observe(Quote(t+4999,3,100,101))

    def test_native_returns_gap_and_prefix(self):
        c=SessionClock(date(2025,7,9)); t=c.context_ms
        grid=PreviousQuoteGrid(c,step_s=1)
        h=NativeReturns(c,step_s=1,age_limit_s=5,native_price="midpoint")
        for j in range(7216):
            if j<7201 or j>=7208:
                grid.observe(Quote(t+j*1000,j,100+j*.01,101+j*.01))
            h.update(grid.publish(t+j*1000))
            if j==7200:
                old=scheduled_price_context(h,t+j*1000)
                self.assertTrue(old.ready)
                self.assertAlmostEqual(old.values[5],1.)
        self.assertAlmostEqual(old.values[0],.005)
        self.assertIsNone(h.rv(60))
        self.assertFalse(scheduled_price_context(h,t+7215000).ready)

    def test_structural_context_anchor(self):
        c=SessionClock(date(2025,7,9)); origin=c.anchor_ms+180000
        group=GeometryContext("RMS15")
        for i in range(3):
            p=StructuralPublication(c.session,origin-(2-i)*60000,"RMS15",
                120.,100.+i,2.,tuple(),True,i==0,1.,0.)
            group.update(p)
        ctx=PriceContext(c.session,origin,"bid",5,25.,300,120.,1,(0.,)*7)
        z=group.features(ctx)
        self.assertAlmostEqual(z[0],18/25)
        self.assertAlmostEqual(z[2],1/60)
        self.assertEqual(z[3],0.)
        self.assertEqual(z[4],0.)
        other=GeometryContext("RMS15")
        for i,p in enumerate(group.rows):
            from dataclasses import replace
            other.update(replace(p,post_anchor=i>0))
        self.assertIsNone(other.features(ctx))


if __name__=="__main__":
    unittest.main()