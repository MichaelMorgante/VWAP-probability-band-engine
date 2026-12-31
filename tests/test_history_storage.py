"""Generated inputs only. Never initialise MT5 or read an operator's archive."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scripts import history_store as h, history_fetcher as ui
from scripts import strategy_simulation as sim


def fixture(day):
    edges = h.grid(day)
    offset = (2 if day[5:7] == "01" else 3)*3600000
    ms = (edges[:, None] + np.arange(15)*4000).ravel()
    ms[1] = ms[0]
    ms[1] += 123
    ms[0] = ms[1]
    ms[2] = ms[1]
    ms[3] = ms[2]+4000
    # Later minutes have 4-second gaps and native ties near the start.
    bid = 15000 + np.random.default_rng(12).integers(-60,61,len(ms)).cumsum()/10
    ticks = pd.DataFrame(dict(time_msc=ms,bid=bid,ask=bid+1))
    b = bid.reshape(-1,15)
    bars = pd.DataFrame(dict(open_ms=edges,open=b[:,0],high=b.max(1),low=b.min(1),
                             close=b[:,-1],tick_volume=15))
    x = np.zeros(len(ms),dtype=[(k,"i8" if k in ("time","time_msc") else "f8")
                                for k in h.ny.ny.FIELDS])
    x["time_msc"] = ms+offset
    x["time"] = x["time_msc"]//1000
    x["bid"], x["ask"] = bid, bid+1
    return bars, ticks, x


class History(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base/"My external quotes 9"
        self.root.mkdir()
        self.day = "2022-01-03"
        self.b, self.t, self.x = fixture(self.day)
        for patch in (mock.patch.object(h,"M1",self.base/"local candles"),
                      mock.patch.object(h,"settings",return_value=self.base/"prefs.json"),
                      mock.patch.object(sim,"LOCAL",self.base/"paired")):
            patch.start()
            self.addCleanup(patch.stop)

    def annual(self):
        p = self.base/"us100_cash_m1_utc_2022.csv"
        self.b.assign(datetime=pd.to_datetime(self.b.open_ms,unit="ms",utc=True)).to_csv(p,index=False)
        return h.sha256(p.read_bytes()).hexdigest()

    def test_clocks_and_eligibility(self):
        for day in (self.day,"2023-07-05"):
            b,t,x = fixture(day)
            pd.testing.assert_frame_equal(h.native_ticks(day,x), t)
            with self.assertRaises(ValueError):
                h.native_ticks(day,x[::-1])
        for d in ("2022-03-18","2023-05-25","2025-01-02","2026-01-02"):
            with self.assertRaises(ValueError):
                h.grid(d)

    def test_archive_and_shared_preferences(self):
        d = self.day
        source = self.annual()
        body = json.dumps(dict(symbol="US100.cash",dates={d:dict(offset=2,validated_m1=source)})).encode()
        (self.root/"plan.json").write_bytes(body)
        key = h.sha256(body).hexdigest()
        folder = self.root/d
        folder.mkdir()
        f = folder/"ticks.npy"
        np.save(f,self.x)
        meta = dict(session=d,plan=key,result=dict(passed=True),sha256=h.sha256(f.read_bytes()).hexdigest())
        (folder/"manifest.json").write_text(json.dumps(meta))
        h.save(self.root)
        with mock.patch.object(h.ny_admission,"KEY",key):
            arch = h.Archive(h.saved())
            self.assertEqual(h.import_m1(self.base,[d],archive=arch),{})
            self.assertEqual(h.import_m1(self.base,[d],archive=arch),{})
            self.assertEqual(arch.days(),[d])
            np.testing.assert_array_equal(arch.load(d).ms,self.t.time_msc)
            with mock.patch("IPython.display.display"):
                scope = {}
                for file in ("data_fetcher", "strategy_lab"):
                    nb = json.loads((h.PROJECT/"notebooks"/(file+".ipynb")).read_text("utf8"))
                    for cell in nb["cells"]:
                        if cell["cell_type"]=="code":
                            exec("".join(cell["source"]), scope)
                self.assertEqual(scope["history_controls"].children[2].children[0].value,str(self.root))
                self.assertEqual(scope["simulation_controls"][2].value,d)
                controls = scope["history_controls"].children
                controls[1].children[2].value = d
                controls[4].children[1].click()
                self.assertIn("1 / 1 validated pairs", controls[7].value)
                self.assertTrue(controls[4].children[2].disabled)
                scope["simulation_controls"][8].click()
                self.assertIn("Complete.", scope["simulation_controls"][9].value)
            f.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError,"manifest"):
                arch.load(d)
        self.root.rename(self.base/"moved folder")
        with self.assertRaisesRegex(ValueError,"moved"):
            h.Archive(h.saved())
        h.save(self.base/"moved folder")
        self.assertEqual(Path(h.saved()),self.base/"moved folder")

    def test_independent_simulation(self):
        d = self.day
        folder = self.root/d
        folder.mkdir()
        desc = dict(h.INFO,clock="UTC_ms")
        (self.root/"dataset.json").write_text(json.dumps(desc))
        self.t.to_csv(folder/"ticks.csv",index=False)
        self.annual()
        arch = h.Archive(self.root)
        self.assertEqual(h.import_m1(self.base,[d],archive=arch),{})
        self.assertFalse((folder/"m1.csv").exists())
        old = self.base/"CSV copy"
        (old/d).mkdir(parents=True)
        (old/"dataset.json").write_text(json.dumps(desc))
        self.t.to_csv(old/d/"ticks.csv",index=False)
        self.b.to_csv(old/d/"m1.csv",index=False)
        np.save(folder/"ticks.npy",self.x)
        for clock in ("UTC_ms",h.RAW):
            (self.root/"dataset.json").write_text(json.dumps(dict(h.INFO,clock=clock)))
            for rule in ("B29","B36"):
                ref = sim.run(old,d,d,"S",rule)
                self.assertFalse(ref[0].empty)
                got = sim.run(h.Archive(self.root),d,d,"S",rule)
                for a,b in zip(got,ref,strict=True):
                    pd.testing.assert_frame_equal(a,b,check_exact=True)
        with self.assertRaises(ValueError):
            h.publish(h.mfile(d),b"bad")
        arch.load(d)
        with self.assertRaisesRegex(ValueError,"Missing admitted"):
            sim.interval([d,sim.DAYS[2]],d,sim.DAYS[2])

    def test_locked_and_resume(self):
        def progress(*_):
            pass
        d = self.day
        with self.assertRaises(PermissionError):
            ui.download(self.root,[d],progress)
        self.assertFalse(list(self.root.iterdir()))
        api = mock.Mock()
        api.account_info.return_value=SimpleNamespace(server="FTMO-Server",company="fixture")
        raw = self.b.assign(time=self.b.open_ms//1000+7200,spread=1,real_volume=0)
        api.copy_rates_range.return_value=raw.to_records(index=False)
        api.copy_ticks_range.return_value=self.x
        source=dict(broker_server="FTMO-Server",broker_company="fixture",
                    symbol="US100.cash",symbol_digits=2,symbol_point=.01)
        with mock.patch.object(ui,"approved_source",side_effect=lambda _:nullcontext((api,source))):
            ui.download(self.root,[d],progress)
            ui.download(self.root,[d],progress)
            api.copy_ticks_range.assert_called_once()
            api.copy_rates_range.assert_called_once()
            np.testing.assert_array_equal(h.Archive(self.root).load(d).ms,self.t.time_msc)
