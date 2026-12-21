"""Opt-in causal prefix checks on the admitted opening window."""
from datetime import date
import os
import unittest

from scripts.run_adaptive_archive import archive_inputs
from src.adaptive_clock import SessionClock
from src.adaptive_executable_risk import SCENARIOS
from src.adaptive_replay import native_quotes
from src.strategy_execution import Rules
from src.strategy_replay import controls, simulate


@unittest.skipUnless(os.getenv("VWAP_PREFIX_2025") == "1", "local archive opt-in")
class Prefix(unittest.TestCase):
    def test_native_prefix(self):
        day = date(2025, 6, 3)
        cal, ms, bid, ask, bars, _ = archive_inputs(day)
        quotes = tuple(native_quotes(ms, bid, ask))
        clock = SessionClock(day)
        start = clock.at(9, 30)
        for age in (5, 2):
            with self.subTest(age=age):
                short = Rules(start, clock.at(9, 36), cap=age*1000)
                long = Rules(start, clock.at(9, 42), cap=age*1000)
                end = short.close + short.cap
                q = tuple(x for x in quotes if x.timestamp_ms <= end)
                b = tuple(x for x in bars if x.completion_ms <= end)
                self.assertTrue(0 < len(q) < len(quotes))
                self.assertTrue(0 < len(b) < len(bars))

                def replay(r, ticks, candles, batch):
                    books, geo, laws, counts = simulate(
                        cal, ticks, candles, r, controls(),
                        batch=batch, costs=SCENARIOS)
                    self.assertEqual(len(geo), 13*((r.close-start)//60000))
                    self.assertEqual(len(laws), 4*((r.close-start)//60000))
                    return ({k: (v.rows, v.equity) for k, v in books.items()},
                            geo, laws, counts)

                a = replay(short, q, b, 17123)
                self.assertEqual(a, replay(short, quotes, bars, 60000))
                z = replay(long, quotes, bars, 60000)
                for cut in (clock.at(9, 32)+17000, short.close-1):
                    for i in (1, 2):
                        self.assertEqual([x for x in a[i] if x["t"] <= cut],
                                         [x for x in z[i] if x["t"] <= cut])
                    for k in a[0]:
                        def seen(run):
                            rows, marks = run[0][k]
                            return ([(x["origin"], x["side"]) for x in rows
                                     if x["origin"] <= cut],
                                    [x for x in marks if x[0] <= cut])
                        self.assertEqual(seen(a), seen(z))
                print("Prefix verified", day, age, len(a[1]), len(a[2]))