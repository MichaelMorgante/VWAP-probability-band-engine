"""Generated inputs only. Never initialise MT5 or read an operator's archive."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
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
                for file in ("data/data_fetcher", "backtesting/strategy_lab"):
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
                self.assertFalse(controls[4].children[2].disabled)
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
        # Previously opened descriptor used UTC CSV. Refresh after fixture format changes.
        h.Archive(self.root).load(d)
        with self.assertRaisesRegex(ValueError,"Missing admitted"):
            sim.interval([d,sim.DAYS[2]],d,sim.DAYS[2])

    def fake_terminal(self, *, multiple=False):
        import sys
        from pathlib import PureWindowsPath
        from scripts import run_adaptive_shadow as identity
        path = PureWindowsPath("C:/Example MT5/terminal64.exe")
        running = {path: mock.Mock(pid=8)}
        if multiple:
            running[PureWindowsPath("D:/Other/terminal64.exe")] = mock.Mock(pid=9)
        self.enterContext(mock.patch.object(identity, "_running_terminals", return_value=running))
        api = mock.Mock(spec=["initialize","shutdown","terminal_info","account_info","symbol_info",
                              "copy_rates_range","copy_ticks_range","ACCOUNT_TRADE_MODE_DEMO",
                              "TIMEFRAME_M1","COPY_TICKS_ALL","last_error"])
        api.initialize.return_value = True
        api.ACCOUNT_TRADE_MODE_DEMO = 0
        api.terminal_info.return_value = SimpleNamespace(
            connected=True,path=str(path.parent),data_path="C:/Data",maxbars=500000,build=1)
        api.account_info.return_value = SimpleNamespace(
            server="FTMO-Server",company="FTMO Global Markets Ltd",login=7,trade_mode=2)
        api.symbol_info.return_value = SimpleNamespace(
            name="US100.cash",digits=2,point=.01,custom=False,chart_mode=0,currency_profit="USD")
        def rates(symbol, frame, lo, stop):
            day = lo.date().isoformat()
            self.assertEqual(symbol, "US100.cash")
            self.assertEqual((stop-lo).total_seconds(),449*60-1)
            self.assertEqual(lo.strftime("%H:%M"),"14:30")
            b = fixture(day)[0]
            shift = (2 if day[5:7] == "01" else 3)*3600
            return b.assign(time=b.open_ms//1000+shift, spread=1,real_volume=0).to_records(index=False)
        def ticks(symbol, lo, stop, flags):
            self.assertEqual(symbol, "US100.cash")
            self.assertEqual((stop-lo).total_seconds(),450*60-1)
            self.assertEqual(lo.strftime("%H:%M"),"14:30")
            return fixture(lo.date().isoformat())[2]
        api.copy_rates_range.side_effect = rates
        api.copy_ticks_range.side_effect = ticks
        self.enterContext(mock.patch.dict(sys.modules, {"MetaTrader5":api}))
        return api, running, path

    def test_no_implicit_acquisition(self):
        from scripts import run_adaptive_shadow as identity
        api, _, _ = self.fake_terminal()
        panel = ui.panel().children
        self.assertEqual(len(sim.DAYS),740)
        self.assertFalse(panel[4].children[2].disabled)
        panel[0].children[0].value = "US100.cash"
        panel[1].children[0].value = "All"
        self.assertEqual(tuple(panel[1].children[1].options),sim.DAYS)
        panel[2].children[0].value = str(self.root)
        for d in ("2022-03-18","2023-05-25","2025-01-02","2026-01-02"):
            with self.assertRaises(ValueError):
                ui.download(self.root,[self.day,d],lambda *_:None)
        identity._running_terminals.assert_not_called()
        api.initialize.assert_not_called()
        self.assertFalse(list(self.root.iterdir()))

    def test_download_click_saves_and_reuses(self):
        from scripts import run_adaptive_shadow as identity
        api, _, _ = self.fake_terminal()
        panel = ui.panel().children
        d = "2024-01-16"
        panel[1].children[0].value = "2024"
        for date in panel[1].children[1:]:
            date.value = d
        panel[2].children[0].value = str(self.root)
        identity._running_terminals.assert_not_called()
        panel[4].children[2].click()
        self.assertIn("1 validated pairs",panel[7].value)
        self.assertEqual(h.Archive(h.saved()).days(),[d])
        identity._running_terminals.reset_mock()
        panel[4].children[2].click()
        identity._running_terminals.assert_not_called()
        api.initialize.assert_called_once()
        api.copy_ticks_range.assert_called_once()
        api.copy_rates_range.assert_called_once()

    def test_distinct_feeds_and_missing_only(self):
        api, _, _ = self.fake_terminal()
        account = api.account_info.return_value
        d = self.day
        ui.download(self.root,[d],lambda *_:None)
        first = h.Archive(self.root)
        original = first.candle(d).read_bytes()
        account.server = "FTMO-Server2"
        with self.assertRaisesRegex(ValueError,"another source"):
            ui.download(self.root,["2023-07-05"],lambda *_:None)
        api.copy_rates_range.assert_called_once()
        api.copy_ticks_range.assert_called_once()
        second = self.base/"other feed"
        second.mkdir()
        account.company = "FTMO Global Markets Limited"
        def shifted(fn, fields):
            def get(*args):
                rows = fn(*args)
                for col in fields:
                    rows[col] += 10.
                return rows
            return get
        for fn, cols in ((api.copy_rates_range,sim.BARS[:4]),(api.copy_ticks_range,["bid","ask"])):
            fn.side_effect = shifted(fn.side_effect,cols)
        ui.download(second,[d],lambda *_:None)
        other = h.Archive(second)
        self.assertEqual(other.feed,(account.company,account.server))
        self.assertNotEqual(first.candle(d),other.candle(d))
        self.assertEqual(first.candle(d).read_bytes(),original)
        np.testing.assert_allclose(first.load(d).bid+10,other.load(d).bid)
        self.assertFalse(sim.run(other,d,d,"S","B29")[0].empty)
        ui.download(second,[d],lambda *_:None)
        self.assertEqual(api.copy_ticks_range.call_count,2)
        with self.assertRaisesRegex(ValueError,"legacy provenance"):
            h.import_m1(self.base,[d],archive=other)
        meta = h.read_json(second/"dataset.json")
        self.assertEqual(meta["server"],account.server)
        meta["server"] = "FTMO-Server3"
        (second/"dataset.json").write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            h.Archive(second)
        with self.assertRaisesRegex(ValueError,"source changed"):
            other.load(d)

    def test_changed_server_stops_before_persistence(self):
        api, _, _ = self.fake_terminal()
        before = api.copy_ticks_range.side_effect
        def switch(*args):
            api.account_info.return_value.server = "FTMO-Server2"
            return before(*args)
        api.copy_ticks_range.side_effect = switch
        with self.assertRaisesRegex(RuntimeError,"source"):
            ui.download(self.root,[self.day],lambda *_:None)
        self.assertFalse(h.mfile(self.day).exists())
        self.assertFalse(h.Archive(self.root).tick(self.day).exists())
        api.shutdown.assert_called_once()

    def test_adapter_and_resume(self):
        api, _, path = self.fake_terminal()
        days = [self.day, "2023-07-05"]
        log = []
        def progress(*args):
            log.append(args)
        ui.download(self.root,days,progress)
        api.initialize.assert_called_once_with(str(path),timeout=15000)
        api.shutdown.assert_called_once()
        arch = h.Archive(self.root)
        self.assertEqual(arch.days(),days)
        np.testing.assert_array_equal(arch.load(days[1]).ms,fixture(days[1])[1].time_msc)
        ref = sim.simulate_day(sim.validate(self.day,self.b,self.t),"S",["B29"])
        for got, expected in zip(sim.run(arch,self.day,self.day,"S","B29"),
                                 sim.account(ref,[self.day],"S","B29"),strict=True):
            pd.testing.assert_frame_equal(got,expected,check_exact=True)
        ui.download(self.root,days,progress)
        self.assertEqual(api.initialize.call_count,1)
        self.assertEqual(api.copy_rates_range.call_count,2)
        self.assertEqual(api.copy_ticks_range.call_count,2)
        self.assertTrue(any("Validated" in row[2] for row in log))

    def test_manual_and_existing_m1(self):
        api, _, path = self.fake_terminal(multiple=True)
        self.annual()
        h.import_m1(self.base,[self.day])
        before = h.mfile(self.day).read_bytes()
        h.save(self.root)
        panel = ui.panel().children
        panel[1].children[2].value = self.day
        button = panel[4].children[2]
        button.click()
        api.initialize.assert_not_called()
        self.assertEqual(panel[-2].value,"Manual")
        self.assertIn(str(path),panel[-1].options)
        self.assertEqual(panel[-1].value,"")
        panel[-1].value = str(path)
        button.click()
        self.assertIn("1 validated pairs",panel[7].value)
        api.copy_rates_range.assert_not_called()
        api.copy_ticks_range.assert_called_once()
        self.assertEqual(before,h.mfile(self.day).read_bytes())

    def test_history_without_trade_mode(self):
        api, _, _ = self.fake_terminal()
        del api.account_info.return_value.trade_mode
        del api.ACCOUNT_TRADE_MODE_DEMO
        ui.download(self.root,[self.day],lambda *_:None)
        api.copy_ticks_range.assert_called_once()
        api.shutdown.assert_called_once()

    def test_history_lost_account(self):
        api, _, _ = self.fake_terminal()
        api.account_info.return_value = None
        with self.assertRaisesRegex(RuntimeError, "No connected"):
            ui.download(self.root,[self.day],lambda *_:None)
        api.copy_ticks_range.assert_not_called()
        api.copy_rates_range.assert_not_called()
        api.shutdown.assert_called_once()

    def test_utc_pairs_do_not_require_the_broker_clock(self):
        d = self.day
        (self.root/d).mkdir()
        self.b.to_csv(self.root/d/"m1.csv",index=False)
        self.t.to_csv(self.root/d/"ticks.csv",index=False)
        source = dict(broker_company="Example Markets",broker_server="Example-01",
                      symbol="US100.cash",symbol_digits=2,symbol_point=.01)
        meta = dict(h.INFO,server=source["broker_server"],source=source,clock="UTC_ms")
        meta_file = self.root/"dataset.json"
        meta_file.write_text(json.dumps(meta))
        with mock.patch.object(h.ny,"clock",side_effect=AssertionError("No broker conversion")):
            self.assertFalse(sim.run(self.root,d,d,"S","B29")[0].empty)
        meta_file.write_text(json.dumps(dict(meta,clock=h.RAW)))
        with self.assertRaisesRegex(ValueError,"Historical clock"):
            h.Archive(self.root)
        api, _, _ = self.fake_terminal()
        api.account_info.return_value.company = "Example Markets"
        api.account_info.return_value.server = "Example-01"
        dest = self.base/"fresh"
        dest.mkdir()
        with self.assertRaisesRegex(RuntimeError,"Historical clock"):
            ui.download(dest,[d],lambda *_:None)
        api.copy_rates_range.assert_not_called()
        api.copy_ticks_range.assert_not_called()
        api.shutdown.assert_called_once()
        self.assertFalse(list(dest.iterdir()))

    def test_identity_and_source_fail_closed(self):
        api, _, _ = self.fake_terminal()
        for obj,attr,bad in [(api.account_info.return_value,"company","other"),
                             (api.account_info.return_value,"login",0),
                             (api.terminal_info.return_value,"connected",False),
                             (api.account_info.return_value,"server","other"),
                             (api.terminal_info.return_value,"path","C:/wrong"),
                             (api.symbol_info.return_value,"name","other"),
                             (api.symbol_info.return_value,"point",1)]:
            with mock.patch.object(obj,attr,bad), self.assertRaises(RuntimeError):
                ui.download(self.root,[self.day],lambda *_:None)
        api.copy_rates_range.assert_not_called()
        api.copy_ticks_range.assert_not_called()
        self.assertEqual(api.shutdown.call_count,7)
        self.assertFalse(list(self.root.iterdir()))

    def test_change_mid_request(self):
        api, _, _ = self.fake_terminal()
        def switched(*_):
            api.account_info.return_value.login = 9
            return self.x
        api.copy_ticks_range.side_effect = switched
        with self.assertRaisesRegex(RuntimeError,"MT5 account"):
            ui.download(self.root,[self.day],lambda *_:None)
        api.shutdown.assert_called_once()
        self.assertFalse(h.mfile(self.day).exists())
        self.assertFalse(h.Archive(self.root).tick(self.day).exists())

    def test_interruption_and_retry(self):
        api, _, _ = self.fake_terminal()
        days = list(sim.DAYS[:2])
        original = api.copy_ticks_range.side_effect
        api.copy_ticks_range.side_effect = [self.x,KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            ui.download(self.root,days,lambda *_:None)
        api.shutdown.assert_called_once()
        arch = h.Archive(self.root)
        self.assertEqual(arch.days(),days[:1])
        api.copy_ticks_range.side_effect = original
        ui.download(self.root,days,lambda *_:None)
        self.assertEqual(api.copy_ticks_range.call_count,3)
        self.assertEqual(arch.days(),days)
        with self.assertRaisesRegex(RuntimeError,"No native tick"):
            api.copy_ticks_range.side_effect = [None]
            ui.download(self.root,[sim.DAYS[2]],lambda *_:None)
        self.assertEqual(arch.days(),days)

    def test_only_m1_missing_and_conflict(self):
        api, _, _ = self.fake_terminal()
        day = self.day
        ui.download(self.root,[day],lambda *_:None)
        arch = h.Archive(self.root)
        original = arch.tick(day).read_bytes()
        # Second empty project cache, same external folder.
        with mock.patch.object(h,"M1",self.base/"other project"):
            ui.download(self.root,[day],lambda *_:None)
            self.assertEqual(api.copy_rates_range.call_count,2)
            api.copy_ticks_range.assert_called_once()
            self.assertEqual(arch.tick(day).read_bytes(),original)
            self.assertEqual(arch.days(),[day])
            bad = self.x.copy()
            bad["bid"][0] -= 1
            np.save(arch.tick(day),bad)
            stored = arch.tick(day).read_bytes()
            with self.assertRaisesRegex(ValueError,"OHLC"):
                ui.download(self.root,[day],lambda *_:None)
            self.assertEqual(arch.tick(day).read_bytes(),stored)
            self.assertEqual(api.initialize.call_count,2)

    def test_process_loss(self):
        api, running, path = self.fake_terminal()
        def replaced(*args,**kwargs):
            running[path] = mock.Mock(pid=99)
            return True
        api.initialize.side_effect = replaced
        with self.assertRaisesRegex(RuntimeError,"terminal changed"):
            ui.download(self.root,[self.day],lambda *_:None)
        api.shutdown.assert_called_once()
        api.copy_rates_range.assert_not_called()
        api.copy_ticks_range.assert_not_called()
