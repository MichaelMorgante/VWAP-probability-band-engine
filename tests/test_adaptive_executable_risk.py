import unittest
from dataclasses import replace
import numpy as np

from test_adaptive_path_release import fixture
from src.adaptive_clock import Quote
from src.adaptive_terminal_state import BidOriginFeatures
from src.adaptive_path_query import issue_path
from src.adaptive_economic_context import CommonOrigin
from src.adaptive_executable_risk import (issue_executable_risk,QUOTE,STRESS,
    EMPIRICAL,NORMAL,SignedPayoffLaw)
from src.dynamic_distribution import Empirical
from src.price_probability import PriceDistribution


def risk_fixture(scenario=QUOTE,origin_ms=1000000,common_ready=True,path_ready=True):
    r=fixture()
    o=BidOriginFeatures(r.effective,origin_ms,5,100.,2.,10.,10.,100.,110.,
                        path_ready,True,None)
    c=CommonOrigin(o.session,o.origin_ms,5,Quote(origin_ms,1,100.,101.),1.,
                   common_ready,True,True,True,True,None)
    return issue_executable_risk(issue_path(o,(r,)),c,scenario)


class ExecutableRiskTests(unittest.TestCase):
    def test_exact_transfer_and_independent_readiness(self):
        q=risk_fixture()
        self.assertTrue(q.ready)
        long=q.require_law("long").law
        short=q.require_law("short").law
        np.testing.assert_array_equal(long.distribution.sample,[-3,0,0,2,3])
        np.testing.assert_array_equal(short.distribution.sample,[-3,-2,0,0,3])
        for side in ("long","short"):
            f=q.require_law(side); y=f.law.location+f.law.scale*f.law.distribution.sample
            d=f.downside()
            self.assertAlmostEqual(d.loss_probability,(y<0).mean())
            self.assertAlmostEqual(d.lower_partial_loss_moment,np.maximum(-y,0).mean())
            self.assertEqual(d.lower_expected_shortfall,min(y))
            g=q.require_law(side,NORMAL).downside()
            self.assertLessEqual(g.lower_expected_shortfall,g.lower_quantile)
            self.assertAlmostEqual(risk_fixture(STRESS).require_law(side).law.location,
                                   f.law.location-1.5)
        self.assertFalse(risk_fixture(common_ready=False).ready)
        self.assertFalse(risk_fixture(path_ready=False).ready)
        with self.assertRaises(ValueError):
            issue_executable_risk(q.path,replace(q.context,origin_ms=2),QUOTE)

    def test_fractional_tail_and_zero_mass(self):
        x=Empirical.from_atoms(np.arange(-12.,11.))
        f=SignedPayoffLaw("long",EMPIRICAL,PriceDistribution(0,1,x))
        d=f.downside()
        self.assertEqual(d.lower_quantile,-11.)
        self.assertAlmostEqual(d.lower_expected_shortfall,(-12-.15*11)/1.15)
        self.assertAlmostEqual(d.loss_probability,12/23)
        self.assertAlmostEqual(d.lower_partial_loss_moment,78/23)
        self.assertAlmostEqual(f.law.atom(0),1/23)