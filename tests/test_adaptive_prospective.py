import unittest
from datetime import date
from dataclasses import replace
from src.adaptive_release_policy import ProspectiveReleases,release_allowed
from src.adaptive_prospective import load_approved,ApprovedCandidate
from src.adaptive_terminal_state import BidOriginFeatures
from src.adaptive_terminal import issue_terminal
from src.adaptive_coordinator import AdaptiveCoordinator
from src.adaptive_clock import SessionClock,Quote
from src.adaptive_replay import AdaptiveReplay
from test_adaptive_path_release import fixture as path_fixture
from test_adaptive_coordinator import fixture

class CandidateTests(unittest.TestCase):
    def test_domain_and_frozen_law(self):
        r=path_fixture()
        d=date(2027,1,4)
        p=ProspectiveReleases(d,"a"*64,(r,))
        old=BidOriginFeatures(r.effective,1_000_000,5,100,2,10,10,100,110,True,True,None)
        o=replace(old,session=d)
        historical=issue_terminal(old,(r,),())
        self.assertFalse(issue_terminal(o,(r,),()).path.ready)
        self.assertFalse(release_allowed(date(2026,12,31),p))
        self.assertFalse(release_allowed(r.effective,p))
        candidate=issue_terminal(o,p,ProspectiveReleases(d,"a"*64,()))
        self.assertTrue(candidate.path.ready)
        self.assertEqual(candidate.m5.law.partition_masses((90,100,110)),
                         historical.m5.law.partition_masses((90,100,110)))
        self.assertIs(candidate.path.release,r)
        with self.assertRaises(ValueError):
            ProspectiveReleases(date(2026,12,31),"a"*64,(r,))
        with self.assertRaises(PermissionError):
            load_approved(".",None)

    def test_metadata(self):
        d=date(2027,1,4); clock=SessionClock(d)
        c=fixture(d); c.status="prospective_shadow_unvalidated"; c.candidate_id="a"*64
        with self.assertRaises(ValueError): AdaptiveReplay(c,(),())
        engine=AdaptiveCoordinator(c)
        x=engine.advance(clock.context_ms,quotes=(Quote(clock.context_ms,0,100,101),))
        self.assertTrue(x)
        self.assertTrue(all(u.issuance_mode=="provisional_shadow" and u.candidate_id==c.candidate_id for u in x))
        c.status="profile_available"
        with self.assertRaises(ValueError): AdaptiveCoordinator(c)

if __name__=="__main__": unittest.main()