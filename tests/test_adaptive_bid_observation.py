import unittest
from types import SimpleNamespace
from src.adaptive_clock import Quote,BidBar
from src.adaptive_tape import QuoteTape
from src.adaptive_bid_observation import MinuteEvidence,bid_window,path_slice,contact_from_window

class BidObservationTests(unittest.TestCase):
    def test_origin_and_expiry_resolution_are_distinct(self):
        o=120000; tape=QuoteTape(); minutes=MinuteEvidence(tape)
        for i in range(60,181):
            t=i*1000
            # origin quote crosses contact boundary, but is inside path's wide test barrier
            price=98 if i==120 else 100 if i<120 else 101 if i<180 else 150
            tape.append((Quote(t,i,price,price+.2),))
            if i==120:
                minutes.observe(BidBar(60000,100,100,100,100,1))
            if i==180:
                minutes.observe(BidBar(120000,98,101,98,101,1))
        c=SimpleNamespace(origin_ms=o,price=100.,level=99.,initial=1,direction=1,
                          lower=99.,upper=102.,pair_eligible=True)
        w=bid_window(tape,minutes,o,o+60000,5,contact=True,price=c.price)
        y=contact_from_window(w,c,60)
        self.assertEqual(y.status,"RESOLVED")
        self.assertEqual(y.ordered_recross_ms,o)
        self.assertIsNone(y.coarse_recross_ms)
        self.assertEqual(y.ordered_competition,"contacted")
        self.assertEqual(y.joint_category,"recross_without_terminal_penetration")
        p=path_slice(tape,minutes,SimpleNamespace(origin_ms=o,age_limit_s=5,native_bid=100.,base_m1=10.),60)
        self.assertEqual(p.status,"RESOLVED")
        self.assertEqual(p.terminal,101.)
        self.assertEqual(p.barriers[0].cause,"none") # exact expiry excluded
        self.assertEqual(p.normalized_terminal,.1)

if __name__=="__main__": unittest.main()