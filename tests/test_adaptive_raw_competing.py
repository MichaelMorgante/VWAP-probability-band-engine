import unittest
from datetime import date
from src.adaptive_clock import SessionClock,Quote
from src.adaptive_contacts import BoundaryGeometry,RawBoundaryContact
from src.adaptive_raw_competing import *

class RawCompeting(unittest.TestCase):
    def test_released_principal_group(self):
        rs=load_competing_releases(PARAMETERS,GROUP_ARCHIVE)
        self.assertEqual(len(rs),52)
        d=date(2025,4,3); t=SessionClock(d).at(10,0)
        g=BoundaryGeometry(d,t-60000,"Structural",100.,1.,(97.,98.,99.,101.,102.,103.),None)
        c=RawBoundaryContact(d,t,1,g,3,1,101.,100.,.5,5,1)
        f=issue_raw_competing(c,300,rs)
        self.assertEqual(f.status,"ready")
        self.assertAlmostEqual(f.probabilities[0],.4686289154801462)
        self.assertAlmostEqual(sum(f.direction_given_event),1.)

    def test_first_event_ambiguity_gap_and_expiry(self):
        def state():
            return NativeFirstEvent(origin_ms=0,last_quote_ms=0,price=100.,approach=1,
                        distance=10.,horizon_s=5,age_limit_s=2,native_price="bid")
        s=state()
        a=s.observe_group((Quote(1000,1,110,110.5),Quote(1000,2,90,90.5)))
        self.assertEqual(a.status,"AMBIGUOUS")
        self.assertEqual(s.advance(5000),a)
        s=state(); s.observe_group((Quote(1000,1,101,101.5),))
        self.assertEqual(s.observe_group((Quote(4000,2,120,120.5),)).status,"CENSORED")
        s=state()
        for i in range(1,5):
            s.observe_group((Quote(1000*i,i,100,100.5),))
        self.assertEqual(s.observe_group((Quote(5000,5,110,110.5),)).status,"POSITIVE")
        s=state()
        for i in range(1,5):
            s.observe_group((Quote(1000*i,i,100,100.5),))
        self.assertEqual(s.advance(5000).status,"NONE")