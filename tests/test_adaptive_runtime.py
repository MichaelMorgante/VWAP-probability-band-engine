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

    def test_setup_only_in_a_fresh_copy(self):
        with patch("subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Extract"):
                runtime.setup_notebook()
            self.assertFalse((self.project/".venv").exists())
            for name in ("requirements-inspection.txt", "requirements-offline.txt",
                         "src/adaptive_clock.py", "notebooks/live_trading.ipynb"):
                p = self.project/name
                p.parent.mkdir(exist_ok=True)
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
    def test_demo_settings_and_identity(self):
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
        account = SimpleNamespace(server="FTMO-Server", trade_mode=0, login=7)
        fake = SimpleNamespace(ACCOUNT_TRADE_MODE_DEMO=0, terminal_info=lambda:info,
                               account_info=lambda:account)
        overlay = PureWindowsPath("C:/Isolated/MQL5/Files/adaptive_overlay.frame")
        self.assertEqual(worker.require_demo(fake, terminal, overlay), 7)
        for obj, attr, value in ((info, "connected", False), (info, "path", "C:/Other"),
                                 (info, "data_path", "C:/Other"), (account, "login", 8),
                                 (account, "server", "Other"), (account, "trade_mode", 2),
                                 (fake, "ACCOUNT_TRADE_MODE_DEMO", None)):
            with patch.object(obj, attr, value), self.assertRaises(RuntimeError):
                worker.require_demo(fake, terminal, overlay, 7)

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
