from datetime import date
import unittest
from src.adaptive_clock import BidBar, SessionClock
from scripts.adaptive_playback import check_native_prefix


class PrefixTests(unittest.TestCase):
    def test_ties_and_distinct_weights(self):
        c = SessionClock(date(2025, 7, 9))
        t = c.context_ms
        x = (BidBar(t, 10, 11, 10, 11, 90), BidBar(t+60000, 9, 9, 8, 8, 17))
        result = check_native_prefix(c, [t, t+59999, t+60000, t+60000],
                                     [10, 11, 9, 8], [11, 12, 10, 9], x, t+120000)
        self.assertEqual(result["repeated_ms"], 1)
        self.assertEqual(result["count_differences"], 2)
        self.assertEqual([v.tick_volume for v in x], [90, 17])

    def test_invalid_prefix(self):
        c = SessionClock(date(2025, 7, 9))
        t = c.context_ms
        x = BidBar(t, 10, 10, 10, 10, 3)
        y = BidBar(t+60000, 10, 10, 10, 10, 4)
        for stamps, bars in (([t, t+120000], [x,y]), ([t+60000, t], [x,y]),
                             ([t, t+1], [x,y]), ([t, t+60000], [x,x])):
            with self.assertRaises(ValueError):
                check_native_prefix(c, stamps, [10,10], [11,11], bars, t+120000)
        with self.assertRaisesRegex(ValueError, "OHLC"):
            check_native_prefix(c, [t], [11], [12], [x], t+60000)