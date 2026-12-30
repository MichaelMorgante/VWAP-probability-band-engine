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

    def packet(self, seq, elapsed, rows):
        t = self.t+elapsed
        return dict(mode="archive_replay", candidate_id=None, session=str(self.day),
                    feed_status="admitted_archive_prefix", symbol="US100.cash",
                    watermark_ms=t, generated_utc_ms=t, session_complete=False,
                    quote_timestamp_ms=None, age_limit_s=5, quote_ready=False,
                    structural_ready=False, structural=None, ghost_ready=False, ghost=None,
                    journal_model_id="fixture", sequence=seq, journal_digest=f"{seq:064x}",
                    m15_issuances=[asdict(r) for r in rows])

    def test_refresh_keeps_expired_history(self):
        from scripts.adaptive_display import ArchiveRefresh

        guard = ArchiveRefresh()
        first = (self.fallback, self.path)
        a = self.packet(1, 0, first)
        guard.read(a)
        guard.read(a | dict(generated_utc_ms=self.t+99))
        more = tuple(replace(r, origin_ms=self.t+60000, expiry_ms=self.t+960000)
                     for r in first)
        b = self.packet(3, 900000, first+more)
        guard.read(b)
        for bad in (a, b | dict(journal_digest="a"*64), b | dict(journal_model_id="other"),
                    self.packet(4, 960000, more),
                    self.packet(4, 960000, (self.fine, self.path)+more),
                    self.packet(4, 960000, first+more+tuple(
                        replace(r, origin_ms=self.t+120000, expiry_ms=self.t+1020000)
                        for r in first))):
            with self.assertRaises(ValueError):
                guard.read(bad)
        guard.read(b)
        guard.read(self.packet(4, 960000, first+more))
        ArchiveRefresh().read(a)

    def test_refresh_does_not_alias_input(self):
        from scripts.adaptive_display import ArchiveRefresh

        guard = ArchiveRefresh()
        a = self.packet(1, 0, (self.fallback, self.path))
        guard.read(a)
        for r in a["m15_issuances"]:
            r["scale"] = 4.
        with self.assertRaises(ValueError):
            guard.read(a | dict(sequence=2, journal_digest="b"*64))