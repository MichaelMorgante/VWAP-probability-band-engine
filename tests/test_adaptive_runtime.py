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
        self.assertFalse((self.root / "inputs").exists())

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