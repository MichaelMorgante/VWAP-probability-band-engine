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
            from src.adaptive_snapshot import activity_fields
            self.assertEqual(first[0]["activity"], second[0]["activity"])
            parts = synthetic_packet(first)[1].split("#")
            self.assertEqual((parts[0], len(parts)), ("SYN2", 8))
            self.assertEqual(parts[-1].split(","), list(activity_fields(v)))
            self.assertEqual(v["activity"]["m5"]["status"], "release_unavailable")
            self.assertEqual(activity_fields(v)[1], "NA")
            self.assertEqual(activity_fields(v)[3], "10:00")
            self.assertGreater(v["activity"]["m1"]["points"], 0)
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
                with self.assertRaises(ValueError):
                    synthetic_packet((*first[:4], (first[4][1], *first[4][1:])))
                altered = first[1].copy()
                altered[45] = str(int(altered[45])+60000)
                with self.assertRaises(ValueError):
                    synthetic_packet((first[0], altered, *first[2:]))
                link.publish(first)
                self.assertEqual(link.frame.read_text(), synthetic_packet(first)[1])
                link.ack.write_text(link.key+"#"+str(int(time.time())))
                self.assertEqual(link.status(), "chart batch acknowledged")
                from unittest.mock import patch
                raw = link.frame.read_bytes()
                link.frame.write_bytes(raw[:-1]+b"!")
                self.assertNotEqual(link.status(), "chart batch acknowledged")
                link.frame.unlink()
                self.assertNotEqual(link.status(), "chart batch acknowledged")
                link.frame.write_bytes(raw)
                future = first[0]["generated_utc_ms"]//1000 + 17
                link.ack.write_text(link.key+"#"+str(future))
                with patch("time.time", return_value=future):
                    self.assertNotEqual(link.status(), "chart batch acknowledged")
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
                get(fresh)
                get(fresh)
                for offset in range(10000, 60000, 5000):
                    intra = get(resumed)
                    reference = get(fresh)
                    self.assertEqual(intra[0]["watermark_ms"], v["watermark_ms"]+offset)
                    self.assertEqual(intra[1][15], str(v["watermark_ms"]+offset))
                    self.assertEqual(intra[1][14], first[1][14])
                    self.assertEqual(intra[1][45:], first[1][45:])
                    self.assertEqual(intra[2], first[2])
                    self.assertEqual(intra[4], first[4])
                    self.assertEqual(intra[0]["journal_digest"], reference[0]["journal_digest"])
                    synthetic_packet(intra)
                third = get(resumed)
                expected = get(fresh)
                self.assertEqual(third[0]["journal_digest"], expected[0]["journal_digest"])
                self.assertEqual(third[1][45:], expected[1][45:])
                self.assertEqual(len(third[1]), 46+31*8)
                self.assertEqual(third[1][45:-9], first[1][45:-1])
                self.assertEqual(third[1][-9:-1], [first[1][14], *first[1][16:23]])
                self.assertEqual(third[0]["activity"], expected[0]["activity"])
                self.assertEqual(third[0]["activity"]["m15"], v["activity"]["m15"])
                self.assertEqual(third[2], expected[2])
                restored = read_short(third[0], third[2])
                self.assertEqual(restored, read_short(expected[0], expected[2]))
                self.assertEqual(restored[:len(short)], short)
                self.assertEqual(third[2][:len(first[2])], first[2])
                self.assertEqual(len(third[2]), len(first[2])+2)
            finally:
                resumed.close()
                fresh.close()

    def test_ny_start_recovery_and_rebuild(self):
        from contextlib import closing
        from datetime import date
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.adaptive_demo import desk_session
        from src.adaptive_clock import SessionClock
        from src.adaptive_m15_view import select_terminal, project_terminal

        c = SessionClock(date(2025, 7, 9))
        def get(stream, stop):
            return next(q for q in stream if isinstance(q, tuple)
                        and q[0]["watermark_ms"] == stop)

        def compare(left, right):
            ignored = {"sequence", "generated_utc_ms", "journal_digest", "synthetic_origins"}
            def state(p):
                v, f, rows, _, bars = p
                return ({k:x for k,x in v.items() if k not in ignored},
                        f[:4]+f[5:6]+f[7:], rows, bars)
            self.assertEqual(state(left), state(right))
            for h, channel in ((60,"common_path"), (300,"common_path"),
                               (900,"common_path"), (900,"standalone")):
                def grid(p):
                    v, _, records, releases, _ = p
                    rows = select_terminal(v, records, h, channel=channel)
                    origins = 1+(v["watermark_ms"]-c.at(9,30))//60000
                    self.assertEqual(len(rows), min(h//60, origins))
                    return project_terminal(rows, absolute_edges(rows), releases, c.session)
                np.testing.assert_array_equal(grid(left), grid(right))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with closing(desk_session(root/"early", "09:25")) as run:
                self.assertEqual(next(run), "PREPARING")
                self.assertEqual(next(x for x in run if x == 115), 115)
                opening = next(x for x in run if isinstance(x, tuple))
                self.assertEqual(opening[0]["watermark_ms"], c.at(9,30))
                from scripts.adaptive_demo import synthetic_packet
                self.assertEqual(len(synthetic_packet(opening)[1].split("#")[6].split(";")), 120)
                early8 = get(run, c.at(9,38))
                quarter = get(run, c.at(9,45))
                self.assertEqual(synthetic_packet(quarter)[1].split("#")[7].split(",")[3], "09:45")
                early42 = get(run, c.at(10,12))
                after = get(run, c.at(10,12)+5000)
            with closing(desk_session(root, "09:38")) as run:
                eight = get(run, c.at(9,38))
                self.assertEqual(eight[1][45:], early8[1][45:])
                self.assertEqual(eight[2], early8[2])
                with closing(desk_session(root)) as duplicate:
                    with self.assertRaisesRegex(RuntimeError, "lock"):
                        next(duplicate)
                plus5 = get(run, c.at(9,38)+5000)
                plus10 = get(run, c.at(9,38)+10000)
            with closing(desk_session(root)) as run:
                saved = next(p for p in run if isinstance(p, tuple))
                self.assertEqual(saved[0]["watermark_ms"], c.at(9,38)+10000)
                self.assertEqual(saved[0]["journal_digest"], plus10[0]["journal_digest"])
                self.assertEqual(saved[0]["synthetic_origins"], plus10[0]["synthetic_origins"])
                compare(saved, plus10)
                resumed15 = get(run, c.at(9,38)+15000)
                self.assertEqual(resumed15[2], plus5[2])
            with closing(desk_session(root, "10:12")) as run:
                self.assertEqual(next(run), "RECOVERING")
                resumed = get(run, c.at(10,12))
                compare(early42, resumed)
                tags = resumed[0]["synthetic_origins"]
                self.assertEqual(tags[str(c.at(9,38))], "During replay")
                self.assertEqual(tags[str(c.at(9,39))], "Reconstructed")
                self.assertEqual(tags[str(c.at(10,12))], "During replay")
                compare(after, get(run, c.at(10,12)+5000))
            home = root/"synthetic-ny-v2"
            marker = home/"current.txt"
            saved = marker.read_text()
            with closing(desk_session(root, "09:30", rebuild=True)) as attempt:
                self.assertEqual(next(attempt), "REBUILDING")
                self.assertEqual(next(attempt), 5)
            self.assertEqual(marker.read_text(), saved)
            with closing(desk_session(root, "09:30")) as run:
                restored = next(q for q in run if isinstance(q, tuple))
                compare(after, restored)
                self.assertEqual(tags, restored[0]["synthetic_origins"])
            from unittest.mock import patch
            with patch("scripts.adaptive_demo.sin", return_value=0.):
                with closing(desk_session(root, "10:12")) as conflict:
                    with self.assertRaisesRegex(ValueError, "Committed observations differ"):
                        next(q for q in conflict if isinstance(q, tuple))
            self.assertEqual(marker.read_text(), saved)
            with closing(desk_session(root, "10:12", rebuild=True)) as run:
                late = next(q for q in run if isinstance(q, tuple))
                compare(early42, late)
                a, b = (synthetic_packet(x)[1].split("#") for x in (early42, late))
                self.assertEqual(a[3], b[3])
                self.assertNotEqual(a[2], b[2])
                self.assertEqual(a[6:], b[6:])
                self.assertEqual(len(b[6].split(";")), 162)
                self.assertEqual(len(late[1]), 46+42*8)
                self.assertEqual(list(late[0]["synthetic_origins"].values()).count("Reconstructed"), 42)
            self.assertNotEqual(marker.read_text(), saved)
            self.assertTrue((home/saved/"synthetic.sqlite").is_file())
            (home/marker.read_text()/"synthetic.sqlite").rename(home/"moved.sqlite")
            with closing(desk_session(root)) as run:
                with self.assertRaisesRegex(ValueError, "missing"):
                    next(run)

    def test_activity_scales_and_cutoffs(self):
        from dataclasses import replace
        from datetime import date
        from src.adaptive_clock import SessionClock
        from src.adaptive_variation import VariationForecast
        from src.adaptive_terminal_state import MinuteVariationForecast
        from src.adaptive_snapshot import _activity_view, _activity_change
        d = date(2025, 7, 9)
        t = SessionClock(d).at(10, 0)
        har = VariationForecast(d, t, 300, 5, "HAR-RV 5s", "ready", 144., None)
        base = replace(har, model="Seasonal", expected_rv=225.)
        h15 = MinuteVariationForecast(d, t, "Local H15", 400., None)
        records = {"m5": (har, 100.), "seasonal": (base, None), "m15": (h15, 100.)}
        def view(age, fresh=True):
            return _activity_view(records, d, t+age, fresh)
        row = view(5000)["m5"]
        self.assertEqual(row["points"], 12.)
        self.assertAlmostEqual(row["vs_recent"], 20.)
        self.assertAlmostEqual(row["vs_seasonal"], -20.)
        self.assertAlmostEqual(view(899999)["m15"]["vs_recent"], 100.)
        self.assertIsNone(view(900000)["m15"]["points"])
        self.assertIsNone(view(15000)["m5"]["points"])
        self.assertIsNone(view(0, False)["m15"]["points"])
        self.assertIsNone(view(-1)["m5"]["points"])
        records["seasonal"] = (replace(base, origin_ms=t-15000), None)
        self.assertIsNone(view(0)["m5"]["vs_seasonal"])
        for invalid in (0., -1., None, float("nan"), float("inf")):
            self.assertIsNone(_activity_change(144., invalid))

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
