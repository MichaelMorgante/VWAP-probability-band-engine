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


class IntegratedPlayback(unittest.TestCase):
    def test_shared_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.adaptive_demo import synthetic_session

        def get(stream):
            return next(p for p in stream if not isinstance(p, int))

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            stream = synthetic_session(root/"first")
            self.addCleanup(stream.close)
            first = get(stream)
            second = get(stream)
            stream.close()
            from src.adaptive_m15_view import read_short, select_terminal
            v, _, m15, releases, _ = first
            short = read_short(v, m15)
            self.assertEqual(short, read_short(second[0], second[2]))
            for h, n in ((60, 1), (300, 5)):
                rows = select_terminal(v, m15, h, channel="common_path")
                self.assertEqual(len(rows), n)
                self.assertEqual(rows[0].expiry_ms, v["watermark_ms"]+60000)
            with self.assertRaises(ValueError):
                read_short(dict(v, short_bid_issuances=v["short_bid_issuances"][::-1]), m15)
            with self.assertRaises(ValueError):
                select_terminal(v, m15, 600, channel="common_path")
            from scripts.adaptive_demo import PreviewLink, synthetic_packet
            import time
            self.assertEqual(first[1][0], "P7OV3")
            self.assertEqual(len(first[1]), 46+30*8)
            self.assertEqual(int(first[1][45]), int(first[1][14])-30*60000)
            self.assertEqual(first[1][45:], second[1][45:])
            folder = root/"MQL5"/"Files"
            folder.mkdir(parents=True)
            link = PreviewLink(folder)
            try:
                with self.assertRaises(FileExistsError):
                    PreviewLink(folder)
                with self.assertRaises(ValueError):
                    synthetic_packet((first[0], *second[1:]))
                link.publish(first)
                self.assertEqual(link.frame.read_text(), synthetic_packet(first)[1])
                link.ack.write_text(link.key+"#"+str(int(time.time())))
                self.assertEqual(link.status(), "chart batch acknowledged")
                link.publish(second)
                self.assertNotEqual(link.status(), "chart batch acknowledged")
                link.ack.write_text(link.key+"#"+str(int(time.time())-10))
                self.assertNotEqual(link.status(), "chart batch acknowledged")
            finally:
                link.close()
            self.assertFalse(list(folder.iterdir()))
            self.assertEqual(first[2], second[2])
            self.assertEqual(len(first[4]), 150)
            self.assertEqual(first[1][12:14], ["1", "1"])
            self.assertNotEqual(first[1][15], second[1][15])
            resumed = synthetic_session(root/"first", reopen=True)
            fresh = synthetic_session(root/"second")
            try:
                third = get(resumed)
                get(fresh)
                get(fresh)
                expected = get(fresh)
                self.assertEqual(third[0]["journal_digest"], expected[0]["journal_digest"])
                self.assertEqual(third[1][45:], expected[1][45:])
                self.assertEqual(len(third[1]), 46+31*8)
                self.assertEqual(third[1][45:-9], first[1][45:-1])
                self.assertEqual(third[1][-9:-1], [first[1][14], *first[1][16:23]])
                self.assertEqual(third[2], expected[2])
                restored = read_short(third[0], third[2])
                self.assertEqual(restored, read_short(expected[0], expected[2]))
                self.assertEqual(restored[:len(short)], short)
                self.assertEqual(third[2][:len(first[2])], first[2])
                self.assertEqual(len(third[2]), len(first[2])+2)
            finally:
                resumed.close()
                fresh.close()

    def test_native_short_endpoint_masses(self):
        from scripts.adaptive_demo import _fixtures
        from src.adaptive_clock import SessionClock
        from src.adaptive_terminal_state import BidOriginFeatures
        from src.adaptive_terminal import issue_terminal
        from src.adaptive_m15_view import record_short, project_terminal, release_key
        day, path, fine = _fixtures()
        edges = np.array([999.6, 999.9, 1000., 1000.1, 1000.4])
        for ready in (True, False):
            origin = BidOriginFeatures(day, SessionClock(day).at(10, 0), 5,
                                       1000., 6., 13., 14., 196., 15., ready, ready, None)
            issue = issue_terminal(origin, (path,), (fine,))
            short = record_short(issue)
            masses = project_terminal(short, edges, {release_key(path): path}, day)
            for i, law in enumerate((issue.m1, issue.m5)):
                self.assertEqual(law.ready, ready)
                self.assertEqual(short[i].expiry_ms, law.expiry_ms)
                if ready:
                    np.testing.assert_array_equal(masses[i], law.law.partition_masses(edges))
                    self.assertAlmostEqual(masses[i].sum(), 1.)
                else:
                    self.assertTrue(np.isnan(masses[i]).all())
