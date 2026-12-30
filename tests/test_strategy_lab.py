import json
import unittest
from types import SimpleNamespace
from scripts.strategy_lab import Plan
from src.strategy_execution import Action


class Lab(unittest.TestCase):
    def test_plan(self):
        p = Plan(strategy="LONG")
        self.assertEqual(Plan(**json.loads(p.configuration())), p)
        for kwargs in [dict(session="2026-01-01"), dict(hold=13), dict(age=3),
                       dict(strategy="MOVE"), dict(stop=-1), dict(start=815)]:
            with self.assertRaises(ValueError):
                Plan(**kwargs)
        fn = p.bind(100)["LONG"]
        self.assertEqual(fn(SimpleNamespace(t=100), "flat"), Action.LONG)
        self.assertEqual(fn(SimpleNamespace(t=101), "flat"), Action.FLAT)

    def test_shared_replay(self):
        from unittest.mock import patch
        from test_strategy_replay import fixture
        from scripts import strategy_probe as sp
        c, q, b, _ = fixture()
        data = (c,[x.timestamp_ms for x in q],[x.bid for x in q],
                [x.ask for x in q],b,"fixture")
        with patch.object(sp,"archive_inputs",return_value=data), \
                patch.object(sp,"model_id",return_value="fixture"), \
                patch.object(sp,"save",return_value=None):
            _, tables, _ = Plan().run()
            _, base = sp.probe(c.session,names=("FLAT","MOVE","CROSS"))
            for key in base:
                self.assertTrue(tables[key].equals(base[key]), key)
            self.assertEqual(len(tables["candles"]),12)

class Simulation(unittest.TestCase):
    def test_calendar(self):
        from scripts.strategy_simulation import DAYS, interval, clock_for, load_day
        self.assertEqual([sum(d.startswith(str(y)) for d in DAYS)
                          for y in (2022, 2023, 2024)], [246, 245, 249])
        for bad in ("2022-03-18", "2023-05-25", "2025-06-03", "2026-01-02"):
            with self.assertRaises(ValueError):
                load_day(None, bad)
        with self.assertRaises(ValueError):
            interval([DAYS[0], DAYS[2]], DAYS[0], DAYS[2])
        self.assertEqual(clock_for("2022-01-03").context_ms % 86400000, 45000000)
        self.assertEqual(clock_for("2022-07-05").context_ms % 86400000, 41400000)
