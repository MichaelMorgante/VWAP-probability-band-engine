from copy import deepcopy
import unittest

from src.adaptive_clock import Quote
from src.adaptive_executable_risk import STRESS
from src.strategy_execution import Action, Book, Rules


def tick(b, t, *bids):
    b.advance(t, tuple(Quote(t, i, p, p+1) for i, p in enumerate(bids)))


def start(side=1, **kw):
    b = Book(Rules(0, 20000, hold=6000, **kw))
    tick(b, 0, 100)
    b.decide(Action(side))
    return b


class Execution(unittest.TestCase):
    def test_sides_and_clock(self):
        for d in (1, -1):
            b = start(d)
            tick(b, 1, 101, 100)
            tick(b, 4000, 100)
            tick(b, 6000, 120)
            tick(b, 6001, 103, 104)
            x, = b.rows
            self.assertEqual((x["entry"], x["exit"], x["net"]),
                             (1, 6001, 1 if d == 1 else -5))
            self.assertEqual(b.cash, d*(x["liquidation"]-x["price"]))

    def test_stress(self):
        b = start(cost=STRESS)
        for t in (249, 250, 5000, 6249, 6250):
            tick(b, t, 100)
        x, = b.rows
        self.assertEqual((x["entry"], x["exit"], x["net"]), (250, 6250, -2.5))

    def test_barriers(self):
        for p, why in [(99, "stop"), (103, "target")]:
            b = start(stop=2, target=2)
            tick(b, 1, 100)
            tick(b, 2, p)
            self.assertEqual(b.state(), "liquidating")
            tick(b, 3, 97)
            self.assertEqual((b.cash, b.rows[0]["reason"]), (-4, why))
        b = start(stop=2, target=2)
        tick(b, 1, 100)
        tick(b, 2, 103, 99)
        b.decide(Action.LONG)
        self.assertEqual(b.rows[0]["reason"], "dual_touch")
        self.assertIsNone(b.rows[0]["net"])
        self.assertEqual(b.rows[1]["status"], "blocked_unknown")

    def test_missing(self):
        b = start()
        b.advance(5000)
        self.assertEqual(b.rows[0]["status"], "no_fill")
        b = start()
        tick(b, 1, 100)
        b.decide(Action.SHORT)
        tick(b, 5002, 110)
        self.assertEqual([x["status"] for x in b.rows], ["unresolved", "overlap"])
        self.assertIsNone(b.equity[-1][1])

    def test_resume_and_management(self):
        for kw, floor in [(dict(breakeven=3), 0), (dict(trail=2), 1)]:
            b = start(**kw)
            tick(b, 1, 100)
            tick(b, 2, 100, 104)
            self.assertEqual(b.active["floor"], floor)
            saved = deepcopy(b)
            for book in (saved, b):
                tick(book, 3, 101)
                tick(book, 4, 101)
            self.assertEqual(saved.rows, b.rows)
            self.assertEqual(saved.equity, b.equity)
            self.assertEqual(b.rows[0]["trigger"], 3)

    def test_cutoff(self):
        b = Book(Rules(0, 7000))
        tick(b, 1000, 100)
        b.decide(Action.FLAT)
        tick(b, 1001, 100)
        b.decide(Action.LONG)
        tick(b, 1002, 100)
        tick(b, 4000, 100)
        tick(b, 7001, 101)
        self.assertEqual(b.rows[-1]["trigger"], 7000)
        self.assertEqual(b.cash, 0)
        with self.assertRaises(ValueError):
            tick(b, 7001, 120)