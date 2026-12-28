import unittest
import numpy as np

from scripts.adaptive_demo import demo_view
from src.adaptive_m15_view import absolute_edges, project_m15, select_m15


class DemoTests(unittest.TestCase):
    def test_prefix_routes_and_expiry(self):
        day, t, rows, releases = demo_view(14)
        self.assertEqual(len(rows), 30)
        self.assertEqual(len(select_m15(rows, t)), 15)
        self.assertEqual(rows[0].route, "Fine direct")
        self.assertEqual(rows[6].route, "Empirical fallback")
        self.assertNotEqual(rows[14].status, "ready")
        _, later, more, _ = demo_view(15)
        self.assertEqual(more[:30], rows)
        self.assertEqual(select_m15(more, later)[0], rows[2])
        self.assertEqual(demo_view(0)[2], rows[:2])
        for bad in (-1, 17, True):
            with self.assertRaises(ValueError):
                demo_view(bad)

    def test_rebin_and_both_tails(self):
        day, t, rows, releases = demo_view(16)
        for channel in ("standalone", "common_path"):
            active = select_m15(rows, t, channel=channel)
            def masses(step):
                edges = absolute_edges(active, step, lower=990, upper=1030)
                return project_m15(active, edges, releases, day)
            a, b = masses(5), masses(2.5)
            np.testing.assert_allclose(a[:, 1:-1], b[:, 1:-1:2]+b[:, 2:-1:2], atol=1e-12)
            np.testing.assert_allclose(a[:, [0, -1]], b[:, [0, -1]])
            for row, values in zip(active, a):
                if row.status == "ready":
                    self.assertAlmostEqual(values.sum(), 1.)
                else:
                    self.assertTrue(np.isnan(values).all())