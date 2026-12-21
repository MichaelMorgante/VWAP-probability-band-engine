from types import SimpleNamespace
import unittest
from src.adaptive_clock import Quote
from src.adaptive_executable_risk import QUOTE, STRESS, RiskIssue
from src.strategy_execution import Action, Rules
from scripts.strategy_reference import compare


class Reference(unittest.TestCase):
    def test_oracle(self):
        for cost in (QUOTE, STRESS):
            for age in (2, 5):
                ctx = SimpleNamespace(origin_ms=1000, age_limit_s=age,
                    session="fixture", quote=Quote(999, 0, 100, 101))
                a = RiskIssue(None, ctx, cost, "ready", ())
                r = Rules(1000, 301000, cap=age*1000, cost=cost)
                def group(t):
                    return t, (Quote(t,t*2,100,101), Quote(t,t*2+1,101,102))
                good = [group(t) for t in range(1250,301251,1000)]
                for side in (Action.LONG, Action.SHORT):
                    x = compare(a, good, r, side)
                    self.assertEqual(x["net"], -2 if cost==QUOTE else -3.5)
                    self.assertEqual(compare(a, [], r, side)["status"], "no_fill")
                    self.assertEqual(compare(a, good[:2], r, side)["status"], "unresolved")
                    self.assertEqual(compare(a, good[:1]+good[-2:], r, side)["status"],
                                     "unresolved")