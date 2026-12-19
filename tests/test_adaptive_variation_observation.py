import unittest
from datetime import date
from types import SimpleNamespace
from math import log
from src.adaptive_clock import SessionClock,BidBar
from src.adaptive_tape import QuoteTape
from src.adaptive_outcomes import OutcomeBook

class VariationObservationTests(unittest.TestCase):
    def test_transition_and_minute_close_independent_of_raw_support(self):
        d=date(2025,7,9); t=SessionClock(d).at(10,0)
        tape=QuoteTape(); book=OutcomeBook(tape)
        for i in range(31):
            b=BidBar(t+(i-1)*60000,100+i,100+i,100+i,100+i,1)
            tape.advance(b.completion_ms); book.observe_native(b,())
        f=SimpleNamespace(past_variance=2.)
        r,=book.resolve(("transition",),t+1800000,"transition",(f,),1800)
        self.assertTrue(r.matched)
        self.assertEqual(r.label.realized_variation,30.)
        self.assertAlmostEqual(r.label.log_variance_change,log(.5))
        y,=book.resolve(("bid_close",),t+1800000,"bid_close",(f,),900)
        self.assertTrue(y.matched)
        self.assertEqual(y.label.terminal_price,130.)
        self.assertIsNone(y.label.realized_variation)

if __name__=="__main__": unittest.main()