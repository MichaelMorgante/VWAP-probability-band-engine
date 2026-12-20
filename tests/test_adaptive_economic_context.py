import unittest
from datetime import date
from pathlib import Path

from src.adaptive_clock import SessionClock,Quote,GridSample
from src.adaptive_geometry import LocalPublication,StructuralPublication
from src.adaptive_features import NativeReturns
from src.adaptive_economic_context import CommonOriginGeometry,load_economic_shapes,CE_SHAPE_ARCHIVE


def context_fixture(flat=False,gap=False):
    c=SessionClock(date(2025,7,9)); s=c.context_ms
    releases=load_economic_shapes(Path(CE_SHAPE_ARCHIVE))
    geo=CommonOriginGeometry(c,5,releases)
    bid=NativeReturns(c,step_s=1,age_limit_s=5,native_price="bid")
    mid=NativeReturns(c,step_s=1,age_limit_s=5,native_price="midpoint")
    for k in range(7201):
        o=s+k*1000; p=100. if flat else 100.+(k%2)
        q=Quote(o,k,p,p+1); seg=2 if gap and k>=7190 else 1
        sample=GridSample(c.session,o,seg,q,True,5,False)
        bid.update(sample); mid.update(sample)
        if k%60==0:
            geo.update_solid(StructuralPublication(c.session,o,"RMS15",p,100.,2.,
                (94.,96.,98.,102.,104.,106.),k>5400,False,None,None))
        if k%5==0:
            geo.update_ghost(LocalPublication(c.session,o,"m60_H60_5s",seg,q.midpoint,
                              100.,2.,o,k,5))
    return geo.issue(bid,mid,s+7200000)


class EconomicContextTests(unittest.TestCase):
    def test_original_releases_and_common_gate(self):
        a=context_fixture()
        self.assertTrue(a.common_ready)
        self.assertEqual(a.spread,1.)
        self.assertEqual(a.ghost_release.effective,date(2025,7,1))
        b=context_fixture(flat=True)
        self.assertTrue(b.bid_price_ready)
        self.assertFalse(b.mid_price_ready)
        self.assertFalse(b.common_ready)
        c=context_fixture(gap=True)
        self.assertTrue(c.ghost_state_ready)
        self.assertFalse(c.ghost_geometry_ready)
        self.assertFalse(c.common_ready)