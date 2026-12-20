import unittest
import numpy as np

from test_adaptive_path_release import fixture
from src.adaptive_path_query import PathQueries


class QueryTests(unittest.TestCase):
    def test_strict_cuts_and_projection(self):
        q=PathQueries(fixture())
        np.testing.assert_allclose(q.first_event(1,15),[.8,0,.2,0])
        np.testing.assert_allclose(q.first_event(1,60),[.6,.2,.2,0])
        np.testing.assert_allclose(q.first_event(1,300),[.4,.2,.2,.2])
        np.testing.assert_allclose(q.first_event(1,900),[.2,.4,.2,.2])
        np.testing.assert_allclose(q.reach(1,900),[.6,.6,.4])
        t=q.joint_tensor(1)
        self.assertAlmostEqual(t.sum(),1)
        np.testing.assert_allclose(q.terminal_event(1,900),t.sum(axis=0))
        p=q.terminal_event(1,60)
        np.testing.assert_allclose(p.sum(axis=1),t.sum(axis=(1,2)))
        self.assertAlmostEqual(p[:,0].sum(),.6)
        with self.assertRaises(ValueError):
            q.reach(1,300)
        with self.assertRaises(ValueError):
            q.first_event(1,120)