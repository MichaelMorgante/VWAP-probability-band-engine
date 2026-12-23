import unittest
from scripts.entry_pairs import ledger
from src.adaptive_clock import Quote
from src.adaptive_executable_risk import QUOTE, STRESS
from src.strategy_execution import Action, Book, Rules
from test_strategy_replay import fixture


class Pairs(unittest.TestCase):
    def test_common_deadline(self):
        from scripts.entry_pairs import paired
        for c in (QUOTE, STRESS):
            for j in range(5):
                with self.subTest(cost=c.name, minute=j):
                    t = 60000*j
                    q = Quote(t,0,100.,101.)
                    stamps = list(range(t+1000,300001,1000))+[300001,300250]
                    groups = [(u,(Quote(u,i+1,105. if u>300000 else 100.,
                                              106. if u>300000 else 101.),))
                              for i,u in enumerate(stamps)]
                    x = paired(t,(q,),groups,5000,c,deadline=300000)
                    self.assertEqual(x["exit"],300000+c.first_delay_ms)
                    self.assertEqual(x["entry"],t+1000)
                    self.assertAlmostEqual(x["long_net"],4-2*c.slippage_per_leg-c.fee)
                    if j==0:
                        self.assertEqual(x,paired(t,(q,),groups,5000,c))
                    self.assertEqual(paired(t,(q,),groups[:1],5000,c,
                                           deadline=300000)["status"],"unresolved")
                    self.assertEqual(paired(t,(q,),[],5000,c,
                                           deadline=300000)["status"],"no_fill")
        for bad in (0,5000,300001):
            with self.assertRaises(ValueError):
                paired(0,(),[],5000,QUOTE,deadline=bad)

    def test_extrema(self):
        ticks = [(0,100),(1,100),(1,102)]+[(i,100) for i in range(1000,300001,1000)]
        ticks += [(300001,104),(300001,105),(300250,106)]
        q = [Quote(t,i,p,p+1) for i,(t,p) in enumerate(ticks)]
        rows = list(ledger(q,[0]))
        x = next(r for r in rows if r["scenario"]=="quote")
        self.assertEqual((x["long_net"],x["short_net"]),(1,-6))
        self.assertEqual((x["direction"],x["drag"]),(3.5,2.5))
        self.assertEqual({r["status"] for r in ledger(q[:1],[0])},{"no_fill"})
        self.assertEqual({r["status"] for r in ledger(q[:3],[0]) if
                          r["scenario"]=="quote"},{"unresolved"})
        self.assertEqual({r["status"] for r in ledger(q[:1],[6000])},{"stale"})

    def test_independent_stream(self):
        _,q,_,r = fixture()
        t = r.start
        for row in ledger(q,[t]):
            c = QUOTE if row["scenario"]=="quote" else STRESS
            for side,key in ((Action.LONG,"long_net"),(Action.SHORT,"short_net")):
                b = Book(Rules(t,t+300000,cap=row["age"]*1000,cost=c))
                for tick in q:
                    if tick.timestamp_ms>t and not b.rows:
                        b.advance(t)
                        b.decide(side)
                    b.advance(tick.timestamp_ms,(tick,))
                    if b.rows and not b.active:
                        break
                self.assertEqual(row[key],b.rows[0]["net"])