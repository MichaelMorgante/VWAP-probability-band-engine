import unittest
from datetime import date
from dataclasses import replace
import numpy as np
from scipy.special import stdtr

from test_adaptive_path_release import fixture
from src.adaptive_terminal_state import BidOriginFeatures,FineRelease
from src.adaptive_terminal import issue_terminal
from src.adaptive_geometry import StructuralPublication


class TerminalTests(unittest.TestCase):
    def test_all_routes_and_controls(self):
        r=fixture()
        f=FineRelease(r.effective,r.latest_training_session,5000,40,"fine","hash",6,
                      "Fine direct",0,(0,0,0),(0,0,0),(-10,-10,-10),(10,10,10),1)
        o=BidOriginFeatures(r.effective,1_000_000,5,100,2,10,10,100,110,True,True,None)
        for p,g,expected in ((True,True,"Fine direct"),(False,True,"Fine direct"),
                             (True,False,"Empirical fallback"),(False,False,"Unavailable")):
            issue=issue_terminal(replace(o,path_ready=p,fine_ready=g),(r,),(f,))
            self.assertEqual(issue.standalone_m15.route,expected)
            self.assertEqual(issue.path_m15.ready,p)
            self.assertEqual(issue.m5.ready,p)
            if g:
                law=issue.standalone_m15.require_law()
                self.assertAlmostEqual(law.cdf(110),stdtr(6,np.sqrt(6/4)))
                self.assertGreater(law.sf(1e8),0)
            if p:
                law=issue.m5.require_law()
                self.assertAlmostEqual(law.cdf(100),.6)
                self.assertEqual(len(issue.m5.diagnostic_grid()[1]),42)
                self.assertAlmostEqual(sum(issue.m5.diagnostic_grid()[1]),1)
        i=issue_terminal(o,(r,),(f,))
        j=issue_terminal(replace(o,native_bid=110),(r,),(f,))
        jnt=i.path.joint_endpoint_masses(((60,(100,)),(300,(100,)),(900,(100,))))
        for axis,f in enumerate((i.m1,i.m5,i.path_m15)):
            np.testing.assert_allclose(jnt.sum(axis=tuple(k for k in range(3) if k!=axis)),
                                       f.law.partition_masses((100,)))
        structural=StructuralPublication(o.session,o.origin_ms,"RMS15",100,100,2,
                                          (94,96,98,102,104,106),True,False,None,None)
        self.assertEqual(len(i.m5.structural_zones(structural)),7)
        self.assertAlmostEqual(sum(i.m5.structural_zones(structural)),1)
        with self.assertRaises(ValueError):
            i.m5.structural_zones(replace(structural,publication_ms=o.origin_ms+60000))
        with self.assertRaises(AttributeError):
            i.standalone_m15.law.distribution.df=2.1
        self.assertEqual(i.m5.law.location,100)
        self.assertEqual(j.m5.law.location,110)
        self.assertEqual(i.path_m15.law.distribution.sample.tolist(),[-5,-4,0,0,4])
        self.assertAlmostEqual(i.gaussian_control(300).law.scale,2*np.sqrt(22/5))
        self.assertFalse(issue_terminal(o,(),()).standalone_m15.ready)