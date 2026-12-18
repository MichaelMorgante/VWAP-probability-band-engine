import unittest
from dataclasses import replace

from test_adaptive_executable_risk import risk_fixture
from test_adaptive_execution_labels import resolved_fixture
from src.adaptive_executable_risk import STRESS,EMPIRICAL,NORMAL
from src.adaptive_execution_labels import ExecutionAttempt,TimestampGroup
from src.adaptive_opportunity import summarize_opportunities,score_resolved


class OpportunityTests(unittest.TestCase):
    def test_bounds_and_matched_scoring(self):
        i,y=resolved_fixture(STRESS)
        j=risk_fixture(STRESS,2000000); b=ExecutionAttempt(j)
        no=b.advance(j.maturity_ms)
        k=risk_fixture(STRESS,3000000); b=ExecutionAttempt(k)
        b.observe(TimestampGroup(k.context.origin_ms+250,100,100,101,101))
        unk=b.advance(k.maturity_ms)
        s=summarize_opportunities((i,j,k),(y,no,unk),"short")
        self.assertEqual((s.issued,s.resolved,s.no_fill,s.filled_unresolved),(3,1,1,1))
        self.assertEqual((s.loss_fraction_lower,s.loss_fraction_upper),(1/3,2/3))
        self.assertIsNone(s.opportunity_mean)
        self.assertEqual(s.resolved_mean,-9.5)
        t=summarize_opportunities((i,j),(y,no),"short")
        self.assertEqual(t.opportunity_mean,-4.75)
        for model in (EMPIRICAL,NORMAL):
            sc=score_resolved(i,y,"short",model)
            self.assertGreaterEqual(sc["CRPS"],0.)
            self.assertGreaterEqual(sc["lower 5% pinball"],0.)
        with self.assertRaises(ValueError):
            score_resolved(j,no,"short",EMPIRICAL)
        with self.assertRaises(ValueError):
            summarize_opportunities((i,j),(y,),"short")
        with self.assertRaises(ValueError):
            summarize_opportunities((i,j),(y,replace(no,long_net=0.)),"long")