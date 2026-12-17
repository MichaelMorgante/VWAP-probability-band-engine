import unittest
from datetime import date
from math import sqrt

from src.adaptive_clock import BidBar, GridSample, Quote, SessionClock
from src.adaptive_geometry import LocalState, StructuralState


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.clock = SessionClock(date(2025, 7, 9))

    def test_structural_anchor_carries_warmed_scale(self):
        s = StructuralState(self.clock)
        start = self.clock.context_ms
        bar = BidBar(start, 100, 100, 100, 100, 0)
        with self.assertRaises(ValueError):
            s.update(bar, as_of_ms=start)
        first = s.update(bar, as_of_ms=start+60_000)
        self.assertEqual(first.width, 1e-10)
        for j in range(1, 90):
            t = start+j*60_000
            p = 100+j
            before = s.update(BidBar(t, p, p+1, p-1, p, 2),
                              as_of_ms=t+60_000)
        q = s.q
        t = self.clock.anchor_ms
        a = s.update(BidBar(t, 190, 193, 189, 192, 3), as_of_ms=t+60_000)
        self.assertTrue(a.anchor_reset and a.post_anchor)
        self.assertAlmostEqual(a.reference, 574/3)
        self.assertAlmostEqual(a.width, sqrt(s.rho*q+(1-s.rho)*(192-574/3)**2))
        self.assertAlmostEqual(a.delta_reference, a.reference-before.reference)
        self.assertAlmostEqual(a.delta_width, a.width-before.width)
        self.assertNotEqual(before.reference, a.reference)
        with self.assertRaises(ValueError):
            s.update(BidBar(t+120_000, 190, 190, 190, 190, 1),
                     as_of_ms=t+180_000)

    def test_local_readiness_gap_and_immutable_prefix(self):
        start = self.clock.context_ms
        def replay(n):
            s = LocalState(self.clock)
            rows = []
            for j in range(n):
                t = start+5000*j
                p = 100+j/10
                rows.append(s.update(GridSample(self.clock.session, t, 1,
                                                Quote(t,j,p,p), True)))
            return s, rows
        state, prefix = replay(121)
        _, extended = replay(200)
        self.assertEqual(prefix, extended[:121])
        self.assertIsNone(prefix[59].centre)
        self.assertIsNotNone(prefix[60].centre)
        self.assertIsNone(prefix[119].width)
        self.assertTrue(prefix[120].ready)
        t = start+121*5000
        gap = state.update(GridSample(self.clock.session, t, 1, None, False))
        self.assertFalse(gap.ready)
        next_t = t+5000
        fresh = state.update(GridSample(self.clock.session, next_t, 2,
                                        Quote(next_t, 122, 200, 200), True))
        self.assertIsNone(fresh.centre)
        # Independent structural update is unaffected by the local reset.
        solid = StructuralState(self.clock)
        self.assertEqual(solid.update(BidBar(start,100,100,100,100,1),
                                      as_of_ms=start+60_000).reference, 100)

    def test_flat_residual_is_not_a_ready_band(self):
        start = self.clock.context_ms
        s = LocalState(self.clock)
        for j in range(130):
            t = start+j*5000
            result = s.update(GridSample(self.clock.session,t,1,Quote(t,j,100,100),True))
        self.assertEqual(result.centre, 100)
        self.assertIsNone(result.width)
        self.assertFalse(result.ready)


if __name__ == "__main__":
    unittest.main()