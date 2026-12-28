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