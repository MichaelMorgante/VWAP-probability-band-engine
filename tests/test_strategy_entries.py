import unittest
from types import SimpleNamespace

from src.strategy_entries import pilot
from src.strategy_execution import Action


class Entries(unittest.TestCase):
    def test_frozen_level(self):
        def pub(t, price):
            return SimpleNamespace(publication_ms=t, close=price, session=1,
                model="RMS15", levels=(97, 98, 99, 101, 102, 103),
                post_anchor=True, anchor_reset=False)
        v = SimpleNamespace(t=60000, prior_solid=pub(0, 101), solid=pub(60000, 102))
        f = pilot(60000)
        cross = f["CROSS"]
        v.solid.levels = (110, 111, 112, 114, 115, 116)
        self.assertEqual(cross(v, "flat"), Action.LONG)
        self.assertEqual(cross(v, "open"), Action.LONG)
        self.assertEqual(pilot(59999)["CROSS"](v, "flat"), Action.FLAT)
        for p, q, expected in [(100, 101, 0), (102, 103, 0), (99, 98, -1),
                               (100, 100, 0), (100, 99, 0), (100, 102, 1)]:
            v.prior_solid.close, v.solid.close = p, q
            self.assertEqual(cross(v, "flat"), Action(expected))
            self.assertEqual(f["MOVE"](v, "flat"), Action((q > p)-(q < p)))
        v.prior_solid.publication_ms = -60000
        self.assertEqual(cross(v, "flat"), Action.FLAT)
        v.prior_solid.publication_ms = 0
        v.solid.anchor_reset = True
        self.assertEqual(cross(v, "flat"), Action.FLAT)