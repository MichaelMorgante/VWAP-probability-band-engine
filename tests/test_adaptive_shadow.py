import tempfile
import unittest
from pathlib import Path
from datetime import date
from src.adaptive_clock import SessionClock,Quote,BidBar
from src.adaptive_journal import JournalSession,FeedBatch
from src.adaptive_shadow import ShadowPolicy,ShadowAdmission
from test_adaptive_coordinator import fixture

class Reader:
    def __init__(self,t):
        self.t=t
        self.q=tuple(Quote(t+i*1000,i,100+i*.01,101+i*.01) for i in range(121))
        self.b=tuple(BidBar(t+i*1000,self.q[i].bid,self.q[i+59].bid,self.q[i].bid,
                            self.q[i+59].bid,60) for i in (0,60))
    def candidate(self,p,t,seq):
        return FeedBatch(t,tuple(q for q in self.q if p<q.timestamp_ms<=t),
                         tuple(b for b in self.b if p<b.completion_ms<=t))

class ShadowTests(unittest.TestCase):
    def test_delay_restart_revision(self):
        d=date(2027,1,4); t=SessionClock(d).context_ms
        c=fixture(d); c.status="prospective_shadow_unvalidated"; c.candidate_id="a"*64
        r=Reader(t)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"j"
            def open_j():
                return JournalSession(path,c,symbol="fixture",source_id="fake",model_id="test")
            with open_j() as j:
                a=ShadowAdmission(j,r,ShadowPolicy())
                a.advance(t+63000,t+62000)
                a.advance(t+63000,t+62000)
                self.assertEqual(j.watermark,t+60000)
                with self.assertRaises(RuntimeError):
                    a.advance(t+70000,t+62000)
            with open_j() as j:
                a=ShadowAdmission(j,r,ShadowPolicy())
                a.advance(t+123000,t+122000)
                self.assertEqual(j.watermark,t+120000)
                old=r.q[60]
                r.q=r.q[:60]+(Quote(old.timestamp_ms,old.sequence,old.bid,old.ask+.1),)+r.q[61:]
                with self.assertRaises(RuntimeError):
                    a.advance(t+124000,t+123000)
            with open_j() as j:
                with self.assertRaises(RuntimeError):
                    ShadowAdmission(j,r,ShadowPolicy())

if __name__=="__main__": unittest.main()