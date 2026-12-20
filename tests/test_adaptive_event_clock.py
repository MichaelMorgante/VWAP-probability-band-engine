import unittest
from datetime import date
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_event_clock import SessionEventClock


class EventClockTests(unittest.TestCase):
    def test_boundary_group_and_batch_invariance(self):
        c=SessionClock(date(2025,7,9)); t=c.context_ms
        q=(Quote(t,0,100.,101.),Quote(t+5000,1,101.,102.),Quote(t+5000,2,102.,103.))
        a=SessionEventClock(c); b=SessionEventClock(c)
        one=a.admit(t+6000,quotes=q)
        split=b.admit(t+4999,quotes=q[:1])+b.admit(t+6000,quotes=q[1:])
        self.assertEqual(one,split)
        tie=next(e for e in one if e.timestamp_ms==t+5000)
        self.assertEqual(tie.quotes,q[1:])
        self.assertTrue(tie.strict_five)
        self.assertEqual(tie.inclusive_steps,(1,5))
        with self.assertRaises(ValueError):
            a.admit(t+7000,quotes=(Quote(t+6000,3,100,101),))

    def test_require_due_bar_before_mutating(self):
        c=SessionClock(date(2025,7,9)); t=c.context_ms
        a=SessionEventClock(c)
        with self.assertRaises(ValueError):
            a.admit(t+60000)
        self.assertEqual(a.watermark,t-1)
        bar=BidBar(t,100,101,99,100,1)
        out=a.admit(t+60000,bars=(bar,))
        self.assertEqual(out[-1].bar,bar)
        self.assertTrue(out[-1].strict_five)