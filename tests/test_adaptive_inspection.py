import unittest
from types import SimpleNamespace as NS
import numpy as np
from src.adaptive_inspection import issued_records,m15_heatmap,terminal_bins
from src.price_probability import PriceDistribution
from src.dynamic_distribution import Gaussian

class ViewTests(unittest.TestCase):
    def test_frozen_relative_bins_and_unavailable(self):
        f=NS(status="ready",law=PriceDistribution(100.,10.,Gaussian().freeze()))
        absent=NS(status="release_unavailable",law=None)
        g=NS(bid_terminal=NS(standalone_m15=f,path_m15=absent))
        h=NS(bid_terminal=NS(standalone_m15=absent,path_m15=f))
        p=NS(model="RMS15",publication_ms=1)
        u=lambda t,o,s: NS(timestamp_ms=t,forecasts=o,held_forecasts=(),structural=s,occupancy=None)
        seq=tuple(issued_records((u(1,g,(p,)),u(2,None,()),u(3,h,()))))
        self.assertEqual(len(seq),2)
        self.assertIs(seq[0].origin,g)
        self.assertIs(seq[0].structural,p)
        t,m=m15_heatmap(seq)
        self.assertEqual(t,(1,3))
        self.assertEqual(m.shape,(2,42))
        self.assertAlmostEqual(m[0].sum(),1.)
        self.assertTrue(np.isnan(m[1]).all())
        self.assertIsNone(terminal_bins(absent))
        np.testing.assert_equal(m15_heatmap(seq,route="common_path")[1][1],m[0])

if __name__=="__main__": unittest.main()