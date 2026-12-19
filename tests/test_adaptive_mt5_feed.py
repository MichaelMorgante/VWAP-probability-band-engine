import unittest
from datetime import date
from types import SimpleNamespace
from src.adaptive_clock import SessionClock
from src.adaptive_mt5_feed import MT5HistoryReader

class FakeMT5:
    COPY_TICKS_ALL=0
    TIMEFRAME_M1=1
    def __init__(self,t,offset):
        self.t=t+offset*60000
        self.rows=[dict(time_msc=self.t+i,bid=b,ask=b+1)
                   for i,b in [(0,100),(123,101),(123,102),(60000,103)]]
        self.bars=[dict(time=self.t//1000,open=100,high=102,low=100,close=102,tick_volume=3)]
        self.calls=0
        self.change=False
    def copy_ticks_range(self,s,lo,hi,flags):
        self.calls+=1
        rows=[r.copy() for r in self.rows if lo*1000<=r["time_msc"]<=hi*1000]
        if self.change and self.calls%2==0 and rows:
            rows[0]["ask"]+=.5
        return rows
    def copy_rates_range(self,s,tf,lo,hi):
        return [b for b in self.bars if lo<=b["time"]<=hi]

class FeedTests(unittest.TestCase):
    def setUp(self):
        self.d=date(2025,7,9)
        self.t=SessionClock(self.d).context_ms
        self.c=SimpleNamespace(session=self.d,status="profile_available",profile=object())
        self.mt=FakeMT5(self.t,120)
        self.r=MT5HistoryReader(self.mt,self.c,"US100.cash",offset_minutes=120)
    def test_exact_ties_bars_and_overlap(self):
        t=self.t
        a=self.r.candidate(t-1,t+123,0)
        self.assertEqual([(q.timestamp_ms,q.sequence,q.bid) for q in a.quotes],
                         [(t,0,100),(t+123,1,101),(t+123,2,102)])
        self.assertFalse(a.bars)
        b=self.r.candidate(t+123,t+60000,3)
        self.assertEqual(len(b.quotes),1)
        self.assertEqual(b.bars[0].completion_ms,t+60000)
        self.r.reconcile((a,b))
        self.mt.rows[1]["ask"]+=.25
        with self.assertRaises(RuntimeError): self.r.reconcile((a,b))
    def test_fail_closed(self):
        t=self.t
        self.mt.change=True
        with self.assertRaises(RuntimeError): self.r.candidate(t-1,t+123,0)
        self.mt.change=False
        self.mt.bars=[]
        with self.assertRaises(ValueError): self.r.candidate(t-1,t+60000,0)
        with self.assertRaises(ValueError):
            MT5HistoryReader(self.mt,SimpleNamespace(session=date(2026,1,1),
                status="profile_available",profile=object()),"US100.cash",offset_minutes=120)

if __name__=="__main__": unittest.main()