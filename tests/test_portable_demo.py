"""Exercise the M15 notebook from a code-only copy using the inspection profile."""
import json
from pathlib import Path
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
os.environ["VWAP_RUNTIME_DIR"] = str(root.parent/"synthetic runtime")
import matplotlib
matplotlib.use("Agg")
doc = json.loads(Path("notebooks/live/live_trading.ipynb").read_text(encoding="utf-8"))
def run_cell(index):
    exec(compile("".join(doc["cells"][index]["source"]), "cell", "exec"), globals())

with redirect_stdout(io.StringIO()) as messages:
    import asyncio
    async def exercise():
        for i, cell in enumerate(doc["cells"]):
            if cell["cell_type"] == "code":
                run_cell(i)
        assert "INSTALLATION" in setup_status.value and "Runtime writable" in setup_status.value
        assert "Calibration: incomplete" in setup_status.value
        assert "parquet missing" in setup_status.value and "npz missing" in setup_status.value
        assert not (root/".git").exists() and not (root/"artifacts").exists()
        assert desk_task is None and "LOCKED" in desk_status.value
        assert desk_stop.disabled and desk_start.disabled and m15_current is None
        assert desk_mode.value == "live" and demo_launch.value == "auto"
        assert all(k!="historical" for _,k in desk_mode.options)
        assert desk_mode.label == "Live" and desk_start.description == "Start model"
        assert options.selected_index is None and setup_details.selected_index is None
        assert "Automatic" in options.get_title(0) and "09:38" not in options.get_title(0)
        assert demo_launch in demo_settings.children and desk_rebuild in demo_settings.children
        desk_mode.value = "live"
        assert desk_start.disabled and desk_rebuild.disabled and desk_stop.disabled
        assert "LOCKED" in desk_status.value and "2027-01-01" in desk_status.value
        assert options.layout.display == "none"
        assert connection_mode.value=="automatic" and advanced_settings.selected_index is None
        connection_mode.value="manual"
        terminal_input.value = "C:/Example/terminal64.exe"
        format_button.click()
        assert "Format accepted" in format_result.value
        symbol_input.value = "OTHER"
        assert not format_result.value
        format_button.click()
        assert "Only US100.cash" in format_result.value
        start(desk_start)
        assert desk_task is None and packet is None
        desk_mode.value = "synthetic"
        desk_start.click()
        first = desk_task
        desk_start.click()
        assert desk_task is first
        desk_stop.click()
        await first
        assert "STOPPED" in desk_status.value and not desk_start.disabled
        desk_start.click()
        while m15_current is None and not desk_task.done():
            await asyncio.sleep(.05)
        assert m15_current is not None, (desk_status.value, caption.value)
        assert "RUNNING" in desk_status.value and len(chart.value) > 500
        assert desk_mode.disabled and "Last quote" in desk_status.value
        assert save_defaults.disabled and clock_input.disabled
        desk_mode.value = "live"
        assert desk_mode.value == "synthetic" and "SYNTHETIC" in desk_status.value
        assert "Active terminal forecasts ready" in desk_status.value
        assert "M5 " in desk_status.value and "M15 terminal" in desk_status.value
        rows, edges, masses = m15_current
        assert len(rows) and np.all(np.diff(edges) == 5)
        assert np.isfinite(masses).any()
        assert np.allclose(masses[np.isfinite(masses).all(axis=1)].sum(axis=1), 1.)
        assert desk_rebuild.disabled
        assert packet[0]["synthetic_origins"]
        assert "Session origins 31" in display_clock.value
        assert "Reconstructed 30" in display_clock.value and "During replay 1" in display_clock.value
        original = packet
        for h, count in ((60, 1), (300, 5), (900, 15)):
            horizon.value = h
            assert packet is original
            assert len(m15_current[0]) == count
            assert all(r.horizon_s == h for r in m15_current[0])
            latest = m15_current[0][-1]
            assert ny(latest.expiry_ms)[:8] in issue_card.value
            assert f"{latest.origin_bid:.2f}" in issue_card.value
            assert f"{h//60:02d}:00 left" in issue_card.value
        m15_mode.value = False
        m15_route.value = "common_path"
        m15_step.value = 2.5
        assert m15_current[0][0].channel == "common_path"
        assert np.all(np.diff(m15_current[1]) == 2.5)
        m15_pick.value = 0
        assert "Expired" in issue_card.value and "Reconstructed" in issue_card.value
        assert ny(m15_current[0][0].origin_ms)[:8] in issue_card.value
        m15_latest.click()
        assert "15:00 left" in issue_card.value and packet is original
        m15_step.value = 0
        assert not issue_card.value and not chart.value and activity_detail.value
        m15_step.value = 2.5
        assert issue_card.value and chart.value and packet is original
        desk_stop.click()
        await desk_task
        assert desk_stop.disabled and "STOPPED" in desk_status.value
        assert m15_current is not None
        assert not desk_rebuild.disabled
        assert desk_start.description == "Start model"
        demo_launch.value = "10:12"
        assert "10:12 NY" in options.get_title(0)
        slot = root.parent/"disconnected fixture"/"MQL5"/"Files"
        slot.mkdir(parents=True)
        marker = Path(os.environ["VWAP_RUNTIME_DIR"])/"synthetic-ny-v2"/"current.txt"
        previous_run = marker.read_text()
        preview_box.value = True
        assert "Isolated preview selected" in options.get_title(0)
        preview_folder.value = str(slot.resolve())
        assert desk_start.disabled and desk_rebuild.disabled and not demo_launch.disabled
        preview_confirm.value = True
        assert not desk_start.disabled and desk_rebuild.disabled
        desk_start.click()
        while m15_current is None and not desk_task.done():
            await asyncio.sleep(.05)
        assert m15_current is not None, desk_status.value
        assert ny(packet[0]["watermark_ms"]).startswith("10:12")
        assert "RECOVERING" in activity.value
        assert "Session origins 43" in display_clock.value
        assert "Reconstructed 41" in display_clock.value and "During replay 2" in display_clock.value
        from scripts.adaptive_demo import synthetic_packet
        first = packet
        key, text = synthetic_packet(first)
        frame = slot/"VWAP_SYN2.frame"
        ack = slot/"VWAP_SYN2.ack"
        assert frame.read_text(encoding="ascii") == text
        assert first[0]["journal_digest"][:10] in display_clock.value
        assert "chart batch acknowledged" not in display_clock.value
        assert "WAITING FOR CHART" in desk_status.value
        assert len(first[4]) == 162 and len(first[1]) == 46+42*8
        assert marker.read_text() == previous_run
        ack.write_text(key+"#"+str(int(time.time())), encoding="ascii")
        await asyncio.sleep(.7)
        assert "chart batch acknowledged" in display_clock.value and "RUNNING" in desk_status.value
        horizon.value = 60
        assert packet is first and frame.read_text(encoding="ascii") == text
        deadline = time.monotonic()+9
        while packet is first and not desk_task.done() and time.monotonic()<deadline:
            ack.write_text(key+"#"+str(int(time.time())), encoding="ascii")
            await asyncio.sleep(.2)
        assert packet[0]["watermark_ms"] == first[0]["watermark_ms"]+5000
        assert packet[2] == first[2] and packet[4] == first[4]
        assert "00:55 left" in issue_card.value
        assert frame.read_text(encoding="ascii") == synthetic_packet(packet)[1]
        assert "chart batch acknowledged" not in display_clock.value
        desk_stop.click()
        await desk_task
        assert not list(slot.iterdir()) and "Frozen" in display_clock.value
        assert "Final notebook batch unconfirmed" in display_clock.value
        assert "Session origins 43" in display_clock.value
        assert "10:12:00 NY" in display_clock.value and "10:12:05 NY" in display_clock.value
        assert demo_launch.value == "auto"
        assert not preview_confirm.value and desk_start.disabled
        preview_box.value = False
        assert not desk_start.disabled and not desk_rebuild.disabled
        assert not desk_mode.disabled and len(chart.value) > 500
        desk_mode.value = "live"
        assert not display_clock.value and not issue_card.value
        assert packet is None and m15_current is None and not len(chart.value)
        assert "FORECASTS UNAVAILABLE" in caption.value and desk_start.disabled
        desk_mode.value = "synthetic"
        assert options.selected_index is None and not preview_box.value
        from unittest.mock import Mock
        def finished(root, launch, *, rebuild):
            yield "REBUILDING" if rebuild else "RECOVERING"
            yield first
        from threading import Event, get_ident
        entered, release = Event(), Event()
        owners = []
        def busy(root, launch, *, rebuild):
            owners.append(get_ident())
            try:
                entered.set()
                release.wait(6)
                yield first
            finally:
                owners.append(get_ident())
        with patch.dict(globals(), {"desk_session":busy}):
            desk_start.click()
            try:
                for _ in range(100):
                    if entered.is_set():
                        break
                    await asyncio.sleep(.02)
                assert entered.is_set() and owners[0] != get_ident()
                desk_stop.click()
                await asyncio.sleep(.05)
                assert "STOPPING" in desk_status.value and desk_start.disabled and desk_stop.disabled
                assert not desk_task.done() and packet is None
            finally:
                release.set()
            await asyncio.wait_for(desk_task,4)
            assert owners == [owners[0]]*2 and not desk_start.disabled
            assert "STOPPED" in desk_status.value and packet is None
        factory = Mock(side_effect=finished)
        global pause
        pause = .01
        with patch.dict(globals(), {"desk_session":factory}):
            desk_start.click()
            await desk_task
            assert "STOPPED" in desk_status.value and desk_start.description == "Repeat demo"
            assert not factory.call_args.kwargs["rebuild"]
            desk_start.click()
            await desk_task
            assert factory.call_args.kwargs["rebuild"] and factory.call_count == 2
            assert "ERROR" not in desk_status.value
        horizon.value = 300
        m15_step.value = 2.5
        desk_mode.value = "live"
        terminal_input.value = "C:/Example/terminal64.exe"
        symbol_input.value = "US100.cash"
        broker_offset.value = 180
        clock_input.value = "UTC"
        save_defaults.click()
        assert "Saved on this PC" in settings_note.value and not terminal_input.value
        for i in (3,5,7):
            run_cell(i)
        assert desk_mode.value=="live" and desk_task is None and desk_start.disabled
        assert connection_mode.value=="manual"
        assert broker_offset.value==180 and zone.key=="UTC" and horizon.value==300 and m15_step.value==2.5
        assert not terminal_input.value and saved_terminal.endswith("terminal64.exe")
        format_button.click()
        assert "Format accepted" in format_result.value
        forget_terminal.value = True
        save_defaults.click()
        assert not desk_preferences()["terminal"]
        pref = Path(os.environ["VWAP_RUNTIME_DIR"])/"desk-settings.json"
        pref.write_text("{}", encoding="ascii")
        for i in (3,5):
            run_cell(i)
        assert "unreadable" in settings_note.value and desk_start.disabled and packet is None
        assert "scripts.run_adaptive_shadow" not in sys.modules and "MetaTrader5" not in sys.modules
    with patch("scripts.adaptive_assets.inspection_assets", side_effect=AssertionError) as assets:
        asyncio.run(exercise())
        assets.assert_not_called()
print("PASS | code-only M15 notebook")
'''


class PortableDemo(unittest.TestCase):
    def test_code_only_notebook(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            from scripts.adaptive_assets import DESK_FILES
            from zipfile import ZipFile
            folder = Path(tmp)/"VWAP extracted copy"
            package = Path(tmp)/"offline.zip"
            names = set(DESK_FILES)
            for path in (root/"src").glob("*.py"):
                if ((path.name.startswith("adaptive_") and "mt5" not in path.name)
                        or path.stem in {"__init__", "boundary_probability", "dynamic_distribution",
                                         "market_state_response", "price_probability"}):
                    names.add("src/"+path.name)
            with ZipFile(package, "w") as z:
                for name in sorted(names):
                    z.write(root/name, folder.name+"/"+name)
            with ZipFile(package) as z:
                z.extractall(tmp)
            result = subprocess.run([sys.executable, "-I", "-c", CHECK], cwd=folder,
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertIn("PASS | code-only M15 notebook", result.stdout)
