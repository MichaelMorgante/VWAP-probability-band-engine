from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch

from scripts import adaptive_runtime as runtime


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project = self.root / "Extracted ZIP"
        self.project.mkdir()
        self.enterContext(patch.object(runtime, "ROOT", self.project))
        self.enterContext(patch.dict(os.environ, {}, clear=False))
        os.environ.pop("VWAP_INPUT_DIR", None)
        os.environ["VWAP_RUNTIME_DIR"] = "../output folder"

    def test_runtime_only(self):
        out = self.root / "output folder"
        self.assertEqual(runtime.runtime_paths(), (out, None))
        self.assertTrue(out.is_dir())
        source = self.root / "inputs"
        os.environ["VWAP_INPUT_DIR"] = str(source)
        with self.assertRaisesRegex(ValueError, "VWAP_INPUT_DIR"):
            runtime.runtime_paths()
        self.assertEqual(runtime.runtime_paths(require_inputs=False), (out, None))
        self.assertIsNone(runtime.desk_preferences())
        self.assertFalse(source.exists())
        source.mkdir()
        self.assertEqual(runtime.runtime_paths(), (out, source))
        self.assertEqual(list(source.iterdir()), [])

    def test_separate_paths(self):
        os.environ["VWAP_RUNTIME_DIR"] = "within-project"
        with self.assertRaises(ValueError):
            runtime.runtime_paths()
        os.environ["VWAP_RUNTIME_DIR"] = "../inputs/out"
        os.environ["VWAP_INPUT_DIR"] = "../inputs"
        with self.assertRaises(ValueError):
            runtime.runtime_paths()
        with self.assertRaisesRegex(ValueError, "separate"):
            runtime.runtime_paths(require_inputs=False)
        self.assertFalse((self.root / "inputs").exists())

    def test_local_preferences_are_data_only(self):
        self.assertIsNone(runtime.desk_preferences())
        good = dict(mode="live",symbol=runtime.SYMBOL,server=runtime.SERVER,
                    terminal="C:/Example/terminal64.exe",zone="Europe/London",horizon=15,bin_points=5.)
        saved = runtime.desk_preferences(save=good)
        self.assertEqual(saved,runtime.desk_preferences())
        for change in (dict(mode="auto"),dict(login=123),dict(approval=True),
                       dict(preview=True),dict(zone="xx/unknown"),dict(horizon=True),
                       dict(symbol="OTHER"),dict(terminal="bad"),dict(bin_points=float("nan"))):
            with self.assertRaises(ValueError):
                runtime.desk_preferences(save=good | change)
            self.assertEqual(saved,runtime.desk_preferences())
        self.assertFalse(list(self.project.iterdir()))

    def test_connection_defaults(self):
        import json
        old = dict(mode="live",symbol=runtime.SYMBOL,server=runtime.SERVER,
                   terminal="C:/Desk/terminal64.exe",zone="UTC",horizon=5,bin_points=5.,offset=120)
        file = runtime.runtime_paths()[0]/"desk-settings.json"
        file.write_text(json.dumps(dict(old,server="FTMO-Server")),encoding="utf-8")
        self.assertEqual(runtime.desk_preferences()["server"],runtime.SERVER)
        self.assertEqual(runtime.desk_preferences()["connection"],"manual")
        for method in ("automatic","manual"):
            new = runtime.desk_preferences(save=dict(old,connection=method,offset=None))
            self.assertEqual(new,runtime.desk_preferences())
            self.assertEqual(new["connection"],method)
        with self.assertRaises(ValueError):
            runtime.desk_preferences(save=dict(old,connection="any"))

    def test_setup_only_in_a_fresh_copy(self):
        with patch("subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Extract"):
                runtime.setup_notebook()
            self.assertFalse((self.project/".venv").exists())
            for name in ("requirements-inspection.txt", "requirements-offline.txt",
                         "src/adaptive_clock.py", "notebooks/live/live_trading.ipynb"):
                p = self.project/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            run.return_value.returncode = 1
            with self.assertRaisesRegex(ValueError, "environment failed"):
                runtime.setup_notebook()
            self.assertEqual(run.call_count, 1)
            keep = self.project/".venv"/"keep"
            keep.write_text("original")
            with self.assertRaisesRegex(ValueError, "already exists"):
                runtime.setup_notebook()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(keep.read_text(), "original")

    def test_install_without_git_research_or_broker(self):
        import subprocess
        import sys
        from zipfile import ZipFile
        package = self.root / "portable.zip"
        source = Path(__file__).resolve().parents[1]
        with ZipFile(package, "w") as archive:
            for f in (source/"src").glob("*.py"):
                if ((f.name.startswith("adaptive_") and "mt5" not in f.name)
                        or f.stem in {"__init__", "boundary_probability", "dynamic_distribution",
                                      "market_state_response", "price_probability"}):
                    archive.write(f, "src/"+f.name)
            for name in ("adaptive_display.py", "adaptive_runtime.py", "adaptive_publication.py"):
                archive.write(source/"scripts"/name, "scripts/"+name)
        with ZipFile(package) as archive:
            archive.extractall(self.project)
        env = dict(os.environ, PATH="", PYTHONPATH="", VWAP_RESEARCH_DATA_DIR="unused")
        result = subprocess.run([sys.executable, "-B", "-m", "scripts.adaptive_runtime"],
                                cwd=self.project, env=env, capture_output=True,
                                text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS | SYNTHETIC", result.stdout)
        self.assertEqual(list((self.root/"output folder").iterdir()), [])

        preview = subprocess.run([sys.executable, "-B", "-m", "scripts.adaptive_runtime", "--preview"],
                                 cwd=self.project, env=env, capture_output=True,
                                 text=True, timeout=120)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("PASS | synthetic stepped display", preview.stdout)
        self.assertEqual(list((self.root/"output folder").iterdir()), [])


class WorkerIsolationTests(unittest.TestCase):
    def test_monitor_settings_and_identity(self):
        from types import SimpleNamespace
        from scripts import run_adaptive_shadow as worker
        from pathlib import PureWindowsPath
        def validate(s, symbol="US100.cash", server="FTMO-Server"):
            return runtime.demo_terminal(s, symbol, server)
        path = "C:/Example/terminal64.exe"
        terminal = validate('"'+path+'"')
        self.assertEqual(terminal, PureWindowsPath(path))
        for bad in ("", "terminal64.exe", "C:/Example", "//host/share/terminal64.exe",
                    "C:/../terminal64.exe", "C:/folder/other.exe", "C:/bad?/terminal64.exe"):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(path, symbol="OTHER")
        with self.assertRaises(ValueError):
            validate(path, server="Other")
        info = SimpleNamespace(connected=True, path="C:/Example", data_path="C:/Isolated")
        account = SimpleNamespace(server="FTMO-Server", company="FTMO Global Markets Ltd", login=7)
        instrument = SimpleNamespace(name="US100.cash", digits=2, point=.01, custom=False, chart_mode=0, currency_profit="USD")
        fake = SimpleNamespace(terminal_info=lambda:info, account_info=lambda:account,
                               symbol_info=lambda _:instrument)
        overlay = PureWindowsPath("C:/Isolated/MQL5/Files/adaptive_overlay.frame")
        session = worker.require_connection(fake, terminal, overlay=overlay)
        self.assertEqual(session, (7,PureWindowsPath(info.data_path),runtime.LEGACY_FEED))
        with patch.object(account,"server","FTMO-Server2"):
            other = worker.require_connection(fake,terminal,overlay=overlay)
            self.assertNotEqual(runtime.feed_key(session[2]),runtime.feed_key(other[2]))
            with self.assertRaises(RuntimeError):
                worker.require_connection(fake, terminal, session, overlay=overlay)
        with patch.object(account,"company","Example Markets"), patch.object(account,"server","Desk:7"):
            other = worker.require_connection(fake,terminal,overlay=overlay)
            self.assertEqual(other[2], ("Example Markets","Desk:7"))
            self.assertIs(worker.native_instrument(fake),instrument)
        for obj, attr, value in ((account,"company",""), (account,"login",-1),
                                 (account,"server"," "), (account,"server","Desk\n7")):
            with patch.object(obj,attr,value), self.assertRaises(RuntimeError):
                worker.require_connection(fake,terminal,overlay=overlay)
        for mode in (0,1,2):
            account.trade_mode = mode
            self.assertEqual(worker.require_connection(fake, terminal, session, overlay=overlay), session)
        for obj, attr, value in ((info,"connected",False),(info,"path","C:/Other"),
                                 (info,"data_path","C:/Other"),(account,"login",8),
                                 (account,"server","Other"),(account,"company","Other")):
            with patch.object(obj,attr,value), self.assertRaises(RuntimeError):
                worker.require_connection(fake, terminal, session, overlay=overlay)
        with self.assertRaises(RuntimeError):
            worker.require_connection(fake, terminal, overlay=PureWindowsPath("C:/Wrong/f"))
        for attr,value in (("name","OTHER"),("digits",3),("point",1),("custom",True),("chart_mode",1),("currency_profit","GBP")):
            with patch.object(instrument,attr,value), self.assertRaises(RuntimeError):
                worker.native_instrument(fake)

    def test_desk_gate_and_paths(self):
        from datetime import date
        from queue import SimpleQueue
        from threading import Event
        from scripts import run_adaptive_shadow as worker
        from src.adaptive_clock import SessionClock
        from pathlib import PureWindowsPath
        stop, events = Event(), SimpleQueue()
        selected = PureWindowsPath("C:/Example/terminal64.exe")
        day = date(2027,1,4)
        with TemporaryDirectory() as tmp, patch.object(worker, "datetime") as clock, patch.object(
                worker, "now_ms", return_value=SessionClock(day).at(10,12)), patch.object(
                worker,"load_approved",side_effect=PermissionError) as approval, patch.object(
                worker,"demo_terminal",side_effect=AssertionError), patch.dict(os.environ, {}):
            clock.now.return_value.date.return_value = day
            root = Path(tmp).resolve()
            os.environ["VWAP_RUNTIME_DIR"] = str(root/"user home")
            os.environ.pop("VWAP_INPUT_DIR",None)
            with patch.object(runtime,"desk_activation",return_value=None):
                with self.assertRaises(PermissionError):
                    worker.desk_worker(selected,120,events,stop_event=stop)
            approval.assert_not_called()
            ref = root/"invalid"
            import json
            ref.write_text(json.dumps(dict(candidate_id=worker.CANDIDATE,
                approved_from=day.isoformat(), approved_until=day.isoformat())),encoding="utf-8")
            with patch.object(runtime,"desk_activation",return_value=ref):
                with self.assertRaises(PermissionError):
                    worker.desk_worker(selected,120,events,stop_event=stop)
                approval.assert_called_once_with(worker.ROOT,ref)
                with patch.object(worker,"run") as runner:
                    worker.desk_worker(selected,120,events,stop_event=stop)
                    args = runner.call_args.args[0]
                    self.assertEqual(args.journal.parent,root/"user home"/"provisional"/day.isoformat())
                    self.assertIsNone(args.overlay)
                    self.assertIs(runner.call_args.kwargs["stop_event"],stop)
                    self.assertFalse(args.journal.exists() or args.state.exists())

    def test_connection_selection(self):
        from scripts import run_adaptive_shadow as w
        from pathlib import PureWindowsPath
        from types import SimpleNamespace
        from unittest.mock import Mock
        import sys
        a,b = (PureWindowsPath("C:/"+p+"/terminal64.exe") for p in ("One","Two"))
        def process(pid,path):
            proc=Mock(pid=pid)
            proc.name.return_value="terminal64.exe"
            proc.exe.return_value=str(path)
            proc.is_running.return_value=True
            proc.create_time.return_value=123
            return proc
        procs={1:process(1,a),2:process(2,b)}
        fake=SimpleNamespace(pids=lambda:list(procs),Process=procs.get,
                             Error=RuntimeError,NoSuchProcess=LookupError)
        with patch.object(w,"_session_id",return_value=9), patch.dict(sys.modules,
                {"os":SimpleNamespace(name="nt",getpid=lambda:10),"psutil":fake}):
            both=w._running_terminals()
            self.assertEqual(set(both),{a,b})
            procs[2]=process(2,a)
            with self.assertRaises(RuntimeError):
                w._running_terminals()
        one={a:both[a]}
        self.assertEqual(w._choose_terminal(a,True,one),(a,both[a]))
        self.assertEqual(w._choose_terminal(b,False,both),(b,both[b]))
        self.assertEqual(w._choose_terminal(None,True,one),(a,both[a]))
        for path,available in ((a,both),(None,both)):
            with self.assertRaises(w.TerminalChoice):
                w._choose_terminal(path,True,available)
        for auto in (False,True):
            for available in ({},one):
                with self.assertRaises(RuntimeError):
                    w._choose_terminal(b,auto,available)
        replacement=process(1,a)
        replacement.create_time.return_value=124
        with patch.object(w,"_running_terminals",return_value={a:replacement}):
            with self.assertRaises(RuntimeError):
                w._same_terminal(a,both[a],True)

    def test_connection_before_history(self):
        import json, sys
        from datetime import date
        from types import SimpleNamespace
        from queue import SimpleQueue
        from unittest.mock import Mock
        from scripts import run_adaptive_shadow as w
        from src import mt5_clock
        day=date(2027,1,4)
        root=Path(self.enterContext(TemporaryDirectory())).resolve()
        exe=root/"terminal64.exe"
        exe.touch()
        (root/"MQL5"/"Files").mkdir(parents=True)
        ref=root/"test-only"
        ref.write_text(json.dumps(dict(candidate_id=w.CANDIDATE,
            approved_from=str(day),approved_until=str(day))),encoding="utf-8")
        args=SimpleNamespace(activation=ref,terminal=exe,automatic=True,offset_minutes=None,
            journal=root/str(day)/"test.sqlite",state=root/"test.json",
            delay_ms=3000,overlap_ms=120000,freshness_ms=5000)
        api=Mock()
        api.terminal_info.return_value=SimpleNamespace(data_path=str(root))
        proc=Mock(pid=7)
        proc.create_time.return_value=100
        proc.is_running.return_value=True
        self.enterContext(patch.dict(sys.modules,{"MetaTrader5":api}))
        self.enterContext(patch.object(w,"datetime")).now.return_value.date.return_value=day
        self.enterContext(patch.object(w,"now_ms",return_value=w.SessionClock(day).at(10,0)))
        self.enterContext(patch.object(w,"load_approved",return_value=Mock(candidate_id=w.CANDIDATE)))
        self.enterContext(patch.object(w,"demo_terminal",return_value=exe))
        self.enterContext(patch.object(w,"require_connection",return_value=(7,root,("FTMO Global Markets Ltd","FTMO-Server2"))))
        api.symbol_info.return_value=SimpleNamespace(name="US100.cash",digits=2,point=.01,custom=False,chart_mode=0,currency_profit="USD")
        self.enterContext(patch.object(w,"_running_terminals",return_value={exe:proc}))
        detect=self.enterContext(patch.object(mt5_clock,"detect_mt5_timestamp_offset_minutes"))
        detect.side_effect=[RuntimeError("No clock"),120,180]
        with self.assertRaisesRegex(RuntimeError,"No clock"):
            w.run(args,events=SimpleQueue())
        api.copy_rates_range.assert_not_called()
        api.copy_ticks_range.assert_not_called()
        api.initialize.assert_called_once_with(str(exe))
        api.copy_rates_range.side_effect=RuntimeError("End of mock")
        for minutes in (120,180):
            with self.assertRaisesRegex(RuntimeError,"End of mock"):
                w.run(args,events=SimpleQueue())
            opening=w.london_open_ms(w.SessionClock(day))//1000+minutes*60
            self.assertEqual(api.copy_rates_range.call_args.args[-2:],(opening,opening))
        self.assertEqual(detect.call_count,3)
        self.assertEqual(api.shutdown.call_count,3)
        self.assertFalse(args.journal.exists())
        # Identity must reach the real recovery boundary before any forecasts.
        detect.side_effect = None
        detect.return_value = 120
        api.copy_rates_range.side_effect = None
        api.copy_rates_range.return_value = None
        self.enterContext(patch.object(w,"MT5HistoryReader"))
        self.enterContext(patch.object(w,"model_id",return_value="test"))
        journals = self.enterContext(patch.object(w,"JournalSession",side_effect=RuntimeError("Journal boundary")))
        paths = []
        for feed in (("Example Markets","A:1"),runtime.LEGACY_FEED,("Example Markets","A:1")):
            w.require_connection.return_value = (7,root,feed)
            with self.assertRaisesRegex(RuntimeError,"Journal boundary"):
                w.run(args,events=SimpleQueue())
            paths.append(journals.call_args.args[0])
            self.assertEqual(json.loads(journals.call_args.kwargs["source_id"])[1:5],[*feed,"US100.cash",120])
        self.assertEqual(paths[0],paths[2])
        self.assertNotEqual(paths[0],paths[1])

    def test_connection_clock_and_restart(self):
        from scripts import run_adaptive_shadow as w
        from src import mt5_clock
        from types import SimpleNamespace
        from unittest.mock import Mock
        import sys
        check = Mock()
        mt5=Mock()
        def ticks(minutes):
            return [SimpleNamespace(time=10000,time_msc=10000000+minutes*60000+i)
                    for i in (0,100,200)]
        mt5.symbol_info_tick.side_effect=ticks(120)+ticks(180)+ticks(180)
        with patch.dict(sys.modules,{"MetaTrader5":mt5}), patch.object(mt5_clock,"time") as clock:
            clock.monotonic.return_value=0
            clock.time.return_value=10000
            self.assertEqual(w._verified_offset(None,check),120)
            self.assertEqual(w._verified_offset(None,check),180)
            with self.assertRaisesRegex(RuntimeError,"differs"):
                w._verified_offset(120,check)
            self.assertEqual(mt5.symbol_info_tick.call_count,9)
            clock.monotonic.side_effect=[0,11]
            with self.assertRaisesRegex(RuntimeError,"Could not verify"):
                w._verified_offset(180,check)
        with patch.object(mt5_clock,"detect_mt5_timestamp_offset_minutes",return_value=120):
            with self.assertRaisesRegex(RuntimeError,"Disconnected"):
                w._verified_offset(None,Mock(side_effect=[None,RuntimeError("Disconnected")]))

    def test_display_write_contention(self):
        from unittest.mock import Mock
        from scripts import run_adaptive_shadow as worker
        busy = PermissionError("file in use")
        busy.winerror = 32
        with patch.object(worker.time,"sleep") as pause:
            write = Mock(side_effect=[busy,None])
            before = Mock()
            worker._write_display(write,"display.frame","same batch",before=before)
            self.assertEqual(before.call_count,2)
            self.assertEqual(write.call_count,2)
            self.assertEqual(write.call_args_list[0],write.call_args_list[1])
            pause.assert_called_once()
            write = Mock(side_effect=busy)
            with self.assertRaises(worker._Stopped):
                worker._write_display(write,"display.frame",before=Mock(
                    side_effect=[None,worker._Stopped()]))
            self.assertEqual(write.call_count,1)
            write.reset_mock()
            with self.assertRaisesRegex(RuntimeError,"display.frame"):
                worker._write_display(write,"display.frame")
            self.assertEqual(write.call_count,4)
            write = Mock(side_effect=OSError("disk full"))
            with self.assertRaisesRegex(OSError,"disk full"):
                worker._write_display(write,"display.frame")
            self.assertEqual(write.call_count,1)

    def test_native_activity_required(self):
        from unittest.mock import Mock
        from scripts.run_adaptive_shadow import _SessionReads
        api = Mock()
        reads = _SessionReads(api,Mock())
        for volume in (0,-1,1.5,float("nan")):
            api.copy_rates_range.return_value = [{"tick_volume":volume}]
            with self.assertRaisesRegex(ValueError,"tick volume"):
                reads.copy_rates_range()
        api.copy_rates_range.return_value = [{"tick_volume":23}]
        self.assertEqual(reads.copy_rates_range()[0]["tick_volume"],23)

    def test_history_read_boundaries(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from scripts.run_adaptive_shadow import _SessionReads, _Stopped
        api = SimpleNamespace(COPY_TICKS_ALL=1, TIMEFRAME_M1=2,
                              copy_ticks_range=Mock(return_value=(1,)),
                              copy_rates_range=Mock(return_value=(2,)))
        check = Mock(side_effect=[None,None,None,_Stopped(),_Stopped()])
        reads = _SessionReads(api,check)
        self.assertEqual(reads.copy_ticks_range("sample",10,20,1),(1,))
        with self.assertRaises(_Stopped):
            reads.copy_rates_range("sample",2,10,20)
        with self.assertRaises(_Stopped):
            reads.copy_ticks_range("sample",20,30,1)
        api.copy_ticks_range.assert_called_once_with("sample",10,20,1)
        api.copy_rates_range.assert_called_once_with("sample",2,10,20)
        check.side_effect = RuntimeError("Session changed")
        with self.assertRaisesRegex(RuntimeError,"Session changed"):
            reads.copy_rates_range("sample",2,30,40)
        self.assertEqual(api.copy_rates_range.call_count,1)

    def test_worker_permissions_precede_terminal_checks(self):
        from datetime import date
        from types import SimpleNamespace
        from scripts import run_adaptive_shadow as worker
        scan = self.enterContext(patch.object(worker,"_running_terminals",side_effect=AssertionError))
        with patch.object(worker, "datetime") as clock, patch.object(
                worker, "load_approved", side_effect=PermissionError) as approval, patch.object(
                worker, "demo_terminal", side_effect=AssertionError) as terminal:
            clock.now.return_value.date.return_value = date(2026, 12, 31)
            with self.assertRaises(PermissionError):
                worker.run(None)
            approval.assert_not_called()
            clock.now.return_value.date.return_value = date(2027, 1, 4)
            with self.assertRaises(PermissionError):
                worker.run(SimpleNamespace(activation=None))
            approval.assert_called_once_with(worker.ROOT, None)
            terminal.assert_not_called()
            scan.assert_not_called()

    def test_import_and_cancel_without_research_or_terminal(self):
        import subprocess
        import sys

        code = """
import sys
from threading import Event
from unittest.mock import patch
sys.modules["scripts.run_adaptive_archive"] = None
sys.modules["scripts.build_adaptive_seasonality"] = None
sys.modules["MetaTrader5"] = None
from scripts import run_adaptive_shadow as worker
from scripts.adaptive_runtime import ROOT
assert worker.ROOT == ROOT
stop = Event()
stop.set()
with patch.object(worker, "load_approved", side_effect=AssertionError) as load:
    worker.run(None, stop_event=stop)
    load.assert_not_called()
"""
        result = subprocess.run([sys.executable, "-B", "-c", code],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
