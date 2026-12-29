"""Exercise the M15 notebook from a code-only copy using the inspection profile."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CHECK = r'''
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import sys

root = Path.cwd()
sys.path.insert(0, str(root))
os.environ["PATH"] = ""
for key in list(os.environ):
    if key.startswith("VWAP_"):
        del os.environ[key]
import matplotlib
matplotlib.use("Agg")
doc = json.loads(Path("notebooks/live_trading.ipynb").read_text(encoding="utf-8"))
def run_cell(index):
    exec(compile("".join(doc["cells"][index]["source"]), "cell", "exec"), globals())

with redirect_stdout(io.StringIO()) as messages:
    run_cell(1)
    with patch("scripts.adaptive_assets.inspection_assets", side_effect=AssertionError) as assets:
        run_cell(2)
        assert m15_current is not None, messages.getvalue()[-500:]
        assert m15_file.layout.display == "none"
        assert m15_source.value == "demo" and m15_file.disabled and m15_auto.disabled
        m15_refresh.click()
        assert m15_current is not None, messages.getvalue()[-500:]
        rows, edges, masses = m15_current
        assert len(rows) == 15 and np.isnan(masses[7]).all()
        assert np.all(np.diff(edges) == 5)
        assert "SYNTHETIC DEMO" in messages.getvalue()
        m15_pick.value = 7
        assert "Distribution unavailable" in messages.getvalue()
        m15_latest.click()
        assert m15_pick.value == 14
        m15_clock.value = 15
        assert m15_current is None and m15_latest.disabled
        m15_refresh.click()
        assert m15_current[0][0] == rows[1]
        m15_mode.value = False
        m15_route.value = "common_path"
        m15_step.value = 2.5
        m15_refresh.click()
        assert len(m15_current[0]) == 16 and np.all(np.diff(m15_current[1]) == 2.5)
        assert m15_current[0][0].channel == "common_path"
        m15_source.value = "file"
        assert m15_current is None and not m15_file.disabled and m15_clock.disabled
        m15_source.value = "demo"
        assert m15_file.disabled and m15_verified is None
        assets.assert_not_called()
print("PASS | code-only M15 notebook")
'''


class PortableDemo(unittest.TestCase):
    def test_code_only_notebook(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"VWAP extracted copy"
            for name in ("src", "scripts", "notebooks"):
                (folder/name).mkdir(parents=True)
            for path in (root/"src").glob("*.py"):
                shutil.copyfile(path, folder/"src"/path.name)
            for name in ("adaptive_assets", "adaptive_demo", "adaptive_display", "adaptive_runtime"):
                shutil.copyfile(root/"scripts"/(name+".py"), folder/"scripts"/(name+".py"))
            nb = "live_trading.ipynb"
            shutil.copyfile(root/"notebooks"/nb, folder/"notebooks"/nb)
            result = subprocess.run([sys.executable, "-I", "-c", CHECK], cwd=folder,
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertIn("PASS | code-only M15 notebook", result.stdout)