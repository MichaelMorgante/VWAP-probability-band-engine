"""Paired M15 archive display tests with synthetic issue records."""
from dataclasses import asdict, replace
from datetime import date
import unittest

from scripts.adaptive_display import archive_m15_rows
from src.adaptive_clock import SessionClock
from src.adaptive_m15_view import M15Record


class ArchiveRoutes(unittest.TestCase):
    def setUp(self):
        self.day = date(2025, 7, 9)
        self.t = SessionClock(self.day).at(10, 0)
        self.path = M15Record(self.t, self.t+900000, "common_path",
                              "Common-path empirical", "ready", 100., 100., 2.,
                              "path:fixture", "2025-07-01", "2025-06-30")
        self.fallback = replace(self.path, channel="standalone", route="Empirical fallback")
        self.fine = replace(self.fallback, route="Fine direct", scale=3.,
                            release_id="fine:fixture")

    def test_pair_validation(self):
        def check(*rows):
            v = dict(watermark_ms=self.t, m15_issuances=[asdict(r) for r in rows])
            return archive_m15_rows(v, self.day)

        p, f = self.path, self.fallback
        self.assertEqual(check(f, p), (f, p))
        self.assertEqual(check(self.fine, p), (self.fine, p))
        for bad in ((p,), (p, p), (replace(f, scale=3.), p),
                    (replace(f, release_id="path:other"), p),
                    (replace(self.fine, location=101., origin_bid=101.), p),
                    (replace(self.fine, effective="2025-07-10"), p)):
            with self.assertRaises(ValueError):
                check(*bad)





    def test_independent_expiry_and_availability(self):
        from scripts.adaptive_display import m15_summary

        t = self.t
        missing = replace(self.path, status="state_unavailable", location=None, scale=None)
        later = tuple(replace(r, origin_ms=t+60000, expiry_ms=t+960000)
                      for r in (self.fallback, self.path))
        rows = (self.fine, missing, *later)
        before = m15_summary(rows, t+59999)
        self.assertIn("Standalone 1/1 ready, first expiry 10:15 NY", before)
        self.assertIn("Common path 0/1 ready", before)
        both = m15_summary(rows, t+899999)
        self.assertIn("Standalone 2/2 ready, first expiry 10:15 NY", both)
        self.assertIn("Common path 1/2 ready, first expiry 10:16 NY", both)
        self.assertEqual(m15_summary(rows, t+900000).count("1/1 ready, first expiry 10:16 NY"), 2)
        self.assertEqual(m15_summary(rows, t+960000).count("no active issues"), 2)