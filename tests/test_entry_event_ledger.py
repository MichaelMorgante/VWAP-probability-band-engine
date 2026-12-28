import unittest
from src.adaptive_clock import Quote
from scripts.entry_pairs import ledger
from scripts.entry_event_ledger import labels


class EventLedger(unittest.TestCase):
    def test_ties(self):
        q=[Quote(t,i,100.,101.) for i,t in enumerate(range(0,65001,1000))]
        q.insert(2,Quote(1000,2,99.,102.))
        q=[Quote(a.timestamp_ms,i,a.bid,a.ask) for i,a in enumerate(q)]
        for r in labels(q,[0],60000):
            self.assertEqual((r["entry"],r["exit"]),(1000,61000))
            self.assertAlmostEqual(r["long_net"],-2 if r["scenario"]=="quote" else -3.5)
            self.assertEqual(r["short_net"],r["long_net"])

    def test_missing(self):
        q=[Quote(0,0,100.,101.),Quote(1000,1,100.,101.)]
        for n,status in [(1,"no_fill"),(2,"unresolved")]:
            for r in labels(q[:n],[0],60000):
                self.assertEqual(r["status"],status)

    def test_minute_adapter(self):
        q=[Quote(t,i,100.+i,101.+i) for i,t in enumerate(range(0,311000,1000))]
        old=[r for r in ledger(q,[0,5000]) if r["age"]==5]
        for a,b in zip(labels(q,[0,5000],300000),old,strict=True):
            self.assertEqual(a,{k:b[k] for k in a})