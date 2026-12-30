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

    @staticmethod
    def observations():
        # Deterministic unit fixture only. Never offered as a historical dataset.
        import numpy as np
        import pandas as pd
        from scripts import strategy_simulation as sim
        d = sim.DAYS[0]
        start = sim.clock_for(d).context_ms
        i = np.arange(449)
        ms = start+np.arange(449*15)*4000
        bid = np.repeat(10000+12*np.sin(i/6)+i*.04, 15)
        bid[5::15] += 4
        bid[7::15] -= 4
        p = bid.reshape(-1,15)
        bars = pd.DataFrame(dict(open_ms=start+i*60000, open=p[:,0], high=p.max(1),
                                 low=p.min(1), close=p[:,-1], tick_volume=30))
        ticks = pd.DataFrame(dict(time_msc=ms, bid=bid, ask=bid+.5))
        return d, bars, ticks

    def test_replay(self):
        from scripts import strategy_simulation as sim
        from dataclasses import replace
        import numpy as np
        import pandas as pd
        d, bars, ticks = self.observations()
        data = sim.validate(d,bars,ticks)
        for invalid in (ticks.iloc[:-100],ticks.iloc[::-1].reset_index(drop=True),
                        ticks.assign(ask=ticks.bid-1),ticks.drop(range(15)).reset_index(drop=True)):
            with self.assertRaises(ValueError):
                sim.validate(d,bars,invalid)
        full = sim.simulate_day(data, "S", ["B29","B36"])
        x, f = sim.account(full,[d],"S","B29")
        self.assertGreater(len(x), 2)
        self.assertGreater(f.busy.sum(), 0)
        k = int(x.slot.iloc[1])
        late = sim.simulate_day(data,"S",["B29"],int(x.side.iloc[1]),(k,k))
        self.assertEqual(len(late),1)
        pd.testing.assert_frame_equal(late.reset_index(drop=True),
            x[late.columns].iloc[1:2].reset_index(drop=True),check_dtype=False,check_exact=True)
        empty, flat = sim.account(full.iloc[:0],[d],"S","B29")
        self.assertTrue(empty.empty)
        self.assertEqual(flat.points.iloc[0],0)
        cut = min(264, k+61)
        t = sim.clock_for(d).at(9,30)+cut*60000
        n = np.searchsorted(data.ms,t,side="right")
        short = replace(data,bars=data.bars.iloc[:120+cut],ms=data.ms[:n],
                        bid=data.bid[:n],ask=data.ask[:n])
        want = [r for r in sim.discover(data,"S") if r[4]<=t]
        self.assertTrue(want)
        self.assertEqual(want,sim.discover(short,"S",cut))
        # Replay an execution up to its known event, with no subsequent ticks.
        r = x.loc[x.status.eq("resolved")].iloc[0]
        from src.strategy_execution import Book, Rules, Action
        from bisect import bisect_right
        times, groups = sim.execution.tape(data.ms[:np.searchsorted(data.ms,r.known,"right")],
                                          data.bid[:np.searchsorted(data.ms,r.known,"right")],
                                          data.ask[:np.searchsorted(data.ms,r.known,"right")])
        origin = int(r.origin)
        b = Book(Rules(origin,origin+3600000,3600000,cost=sim.execution.PRIMARY,stop=29,target=58))
        j = bisect_right(times,origin)
        b.advance(*groups[j-1])
        if b.now < origin:
            b.advance(origin)
        b.decide(Action(int(r.side)))
        for group in groups[j:]:
            b.advance(*group)
        for key in ("entry","price","trigger","exit","liquidation","status","net"):
            self.assertEqual(b.rows[0][key],r[key])
