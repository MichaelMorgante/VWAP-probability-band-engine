import unittest
from datetime import date
from math import sin
from src.adaptive_clock import SessionClock,BidBar
from src.adaptive_replay import AdaptiveReplay,native_quotes
from test_adaptive_coordinator import fixture

class ReplayTests(unittest.TestCase):
    def test_pause_resume_and_batch_invariance(self):
        d=date(2025,7,9); c=SessionClock(d); t=c.context_ms
        n=180; p=[100.+sin(i/10) for i in range(n)]
        ms=[t+i*1000 for i in range(n)]
        b=tuple(BidBar(t+i*1000,p[i],max(p[i:i+60]),min(p[i:i+60]),p[i+59],60)
                for i in range(0,n,60))
        def replay():
            return AdaptiveReplay(fixture(d),native_quotes(ms,p,[v+.1 for v in p]),b)
        a,b=replay(),replay()
        one=tuple(a.run(t+180000,batch_ms=60000))
        split=tuple(b.run(t+90123,batch_ms=17321))+tuple(b.run(t+180000,batch_ms=23456))
        self.assertEqual(one,split)
        self.assertEqual(a.engine.events.watermark,b.engine.events.watermark)

    def test_complete_session_drains_registries(self):
        d=date(2025,7,9); c=SessionClock(d); t=c.context_ms
        n=23400; p=[100.+sin(i/10) for i in range(n)]
        ms=[t+i*1000 for i in range(n)]
        bars=tuple(BidBar(t+i*1000,p[i],max(p[i:i+60]),min(p[i:i+60]),p[i+59],60)
                   for i in range(0,n,60))
        replay=AdaptiveReplay(fixture(d),native_quotes(ms,p,[v+.1 for v in p]),bars)
        nreach=sum(r.key[0]=="reach" for v in replay.run() for r in v.resolved)
        self.assertGreater(nreach,0)
        self.assertEqual(replay.engine.events.watermark,c.at(14,0))
        self.assertFalse(replay.engine.outcomes.pending)
        self.assertFalse(replay.engine.held.cases)

if __name__=="__main__": unittest.main()