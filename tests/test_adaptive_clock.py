import unittest
from datetime import date, datetime, timezone

from src.adaptive_clock import BidBar, PreviousQuoteGrid, Quote, SessionClock, utc_ms


class ClockTests(unittest.TestCase):
    def test_dst_and_completion(self):
        for d, hour in ((date(2025, 3, 7), 14), (date(2025, 3, 10), 13),
                        (date(2025, 10, 31), 13), (date(2025, 11, 3), 14)):
            clock = SessionClock(d)
            self.assertEqual(clock.anchor_ms, utc_ms(datetime(
                d.year, d.month, d.day, hour, tzinfo=timezone.utc)))
            self.assertEqual(clock.anchor_ms-clock.context_ms, 90*60_000)
            bar = BidBar(clock.anchor_ms, 100, 101, 99, 100, 0)
            self.assertEqual(bar.completion_ms, clock.anchor_ms+60_000)
        with self.assertRaises(ValueError):
            utc_ms(datetime(2025, 1, 1))

    def test_quote_ties_cutoff_stale_gap_and_late_data(self):
        clock = SessionClock(date(2025, 7, 9))
        start = clock.context_ms
        grid = PreviousQuoteGrid(clock)
        grid.observe(Quote(start, 0, 100, 102))
        grid.observe(Quote(start, 1, 102, 104))
        s = grid.publish(start)
        self.assertEqual(s.midpoint, 103)
        self.assertTrue(grid.publish(start+5000).valid)  # inclusive age
        self.assertFalse(grid.publish(start+10000).valid)
        grid.observe(Quote(start+15000, 2, 104, 106))
        self.assertEqual(grid.publish(start+15000).segment, 2)
        with self.assertRaises(ValueError):
            grid.observe(Quote(start+15000, 3, 100, 101))
        with self.assertRaises(ValueError):
            grid.publish(start+25000)
        with self.assertRaises(ValueError):
            Quote(start, 0, 100, 99)

    def test_gap_detected_even_when_both_grid_endpoints_fresh(self):
        clock = SessionClock(date(2025, 7, 9))
        start = clock.context_ms
        grid = PreviousQuoteGrid(clock, age_limit_s=2)
        grid.observe(Quote(start, 0, 100, 101))
        a = grid.publish(start)
        grid.observe(Quote(start+5000, 1, 100, 101))
        b = grid.publish(start+5000)
        self.assertTrue(a.valid and b.valid)
        self.assertNotEqual(a.segment, b.segment)


if __name__ == "__main__":
    unittest.main()