"""Offline paths. No research configuration, terminal or data access."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


SYMBOL = "US100.cash"
SERVER = "Automatic (MT5)"  # UI preference only, never an observation source.
LEGACY_FEED = ("FTMO Global Markets Ltd", "FTMO-Server")


def source_identity(company, server):
    """Identify a feed without inferring market conventions from display names."""
    for label in (company, server):
        if not isinstance(label, str) or not label.strip() or not label.isprintable():
            raise ValueError("Missing or invalid MT5 company or server identity.")
    return company, server


def dataset_feed(meta):
    """Old files without source metadata have one defined legacy origin."""
    source = meta.get("source")
    if "source" not in meta and meta.get("server") == LEGACY_FEED[1] and "writer" not in meta:
        return LEGACY_FEED
    if (not isinstance(source, dict) or source.get("broker_server") != meta.get("server")
            or source.get("symbol") != SYMBOL or source.get("symbol_digits") != 2
            or source.get("symbol_point") != .01):
        raise ValueError("Expected consistent source metadata for native US100.cash.")
    return source_identity(source.get("broker_company"), source.get("broker_server"))


def feed_key(feed):
    """Short filesystem component only. Full identifiers are checked separately."""
    from hashlib import sha256
    return sha256("\0".join(source_identity(*feed)).encode()).hexdigest()[:24]


def demo_terminal(value, symbol, server):
    """Validate the proposed Windows settings without probing a terminal."""
    from pathlib import PureWindowsPath
    if symbol != SYMBOL or server not in (SERVER, LEGACY_FEED[1]):
        raise ValueError("Only US100.cash with automatic MT5 identity is supported.")
    raw = str(value or "").strip()
    if raw.startswith('"') and raw.endswith('"'):
        raw = raw[1:-1]
    p = PureWindowsPath(raw)
    if (not p.is_absolute() or len(p.drive) != 2 or not p.drive[0].isalpha()
            or p.name.lower() != "terminal64.exe" or ".." in p.parts
            or any(c in '<>:"|?*' or ord(c)<32 for c in raw[2:])
            or any(x.endswith((" ", ".")) for x in p.parts[1:])):
        raise ValueError("Expected a local Windows path ending in terminal64.exe.")
    return p


def _folder(key, default):
    raw = os.environ.get(key)
    if raw is None:
        return default
    if not raw.strip():
        raise ValueError(f"{key} is empty. Set a folder or remove the variable.")
    path = Path(raw).expanduser()
    if path.anchor and not path.is_absolute():
        raise ValueError(f"{key} requires an absolute or project-relative path")
    return (ROOT / path).resolve()


def runtime_paths(*, require_inputs=True):
    """Create writable output storage only. Never manufacture missing inputs."""
    output = _folder("VWAP_RUNTIME_DIR", Path.home() / ".vwap-adaptive").resolve()
    inputs = _folder("VWAP_INPUT_DIR", None)
    if inputs is not None:
        if output.is_relative_to(inputs) or inputs.is_relative_to(output):
            raise ValueError("Keep VWAP_RUNTIME_DIR and VWAP_INPUT_DIR separate")
        if require_inputs and not inputs.is_dir():
            raise ValueError("VWAP_INPUT_DIR is missing or is not a directory")
    if output == ROOT or output.is_relative_to(ROOT):
        raise ValueError("Choose VWAP_RUNTIME_DIR outside the extracted project")
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError("Choose a writable VWAP_RUNTIME_DIR") from exc
    return output, inputs if require_inputs else None


def desk_activation():
    """An operator-provided reference only. The worker verifies the approval."""
    from datetime import datetime
    from src.adaptive_clock import NY
    from src.adaptive_release_policy import FIRST_SHADOW
    if datetime.now(NY).date() < FIRST_SHADOW:
        return None
    raw = os.environ.get("VWAP_SHADOW_ACTIVATION", "").strip()
    if not raw:
        return None
    path = Path(raw)
    if (not path.is_absolute() or raw.startswith(("//", chr(92)*2))
            or path.is_relative_to(ROOT) or ".." in path.parts):
        return None
    return path


def desk_preferences(*, save=None):
    """Only user-selected defaults. No account, session, preview or activation state."""
    import json
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    path = runtime_paths(require_inputs=False)[0]/"desk-settings.json"
    if path.is_symlink():
        raise ValueError("Settings must be a regular local file")
    if save is None:
        if not path.exists():
            return None
        if not path.is_file() or path.stat().st_size > 8192:
            raise ValueError("Unexpected settings file")
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = save
    if type(data) is dict and data.get("server") == LEGACY_FEED[1]:
        # This field was disabled and fixed in older notebooks.
        data = dict(data, server=SERVER)
    if type(data) is dict and "connection" not in data:
        # Preserve the meaning of existing explicit selections.
        manual = bool(data.get("terminal")) or data.get("offset") is not None
        data = dict(data, connection="manual" if manual else "automatic")
    if type(data) is dict and "offset" not in data:
        data = dict(data, offset=None)
    if (type(data) is not dict or set(data) != {
            "mode","symbol","server","terminal","zone","horizon","bin_points","offset","connection"}
            or data["connection"] not in ("automatic","manual")
            or (data["offset"] is not None and (type(data["offset"]) is not int
                or abs(data["offset"]) > 840 or data["offset"] % 15))
            or data["mode"] not in ("synthetic","historical","live")
            or data["symbol"] != SYMBOL or data["server"] != SERVER
            or type(data["terminal"]) is not str or type(data["zone"]) is not str
            or type(data["horizon"]) is not int or data["horizon"] not in (1,5,15)
            or type(data["bin_points"]) not in (int,float)
            or not 0 < data["bin_points"] < float("inf")):
        raise ValueError("Check mode, instrument, terminal and heatmap defaults")
    try:
        ZoneInfo(data["zone"])
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError("Choose a valid display time zone") from exc
    clean = data.copy()
    if data["terminal"]:
        clean["terminal"] = str(demo_terminal(data["terminal"], SYMBOL, SERVER))
    if save is not None:
        from src.adaptive_snapshot import write_snapshot
        if len(json.dumps(clean).encode("utf-8")) > 8192:
            raise ValueError("Settings too long")
        write_snapshot(path,clean)
    return clean


def preview_steps(j, folder):
    """Run only on the temporary synthetic installation session."""
    from scripts.adaptive_publication import ArchiveDisplay
    from src.adaptive_journal import FeedBatch

    display = ArchiveDisplay(j, folder)
    t = j.watermark
    print("SYNTHETIC | offline display test | no forecast assets")
    print("Age ms   M1   Ghost   Completed slots")
    original = None
    for age in (0, 5000, 5001):
        if age:
            j.append(FeedBatch(t+age, (), ()))
        if not display.publish():
            raise RuntimeError("Missing new publication")
        v, f = display.read_pair()
        count = (len(f)-46)//8
        if (f[0] != "P7OV2" or count != 6 or int(f[5]) != t+age
                or int(f[14]) != t or v["quote_timestamp_ms"] != t
                or f[12] != "1" or f[13] != ("1" if age <= 5000 else "0")
                or (age <= 5000 and int(f[15]) != t+age)
                or (age > 5000 and f[23:29] != ["NA"]*6)):
            raise RuntimeError("Unexpected layer status")
        geometry = f[16:23]+f[29:37]+f[45:]
        if original is None:
            original = geometry
            print(f"{age:6}   yes  yes     {count}")
            rows = f[29:37]
        else:
            if geometry != original:
                raise RuntimeError("Structural values changed between minutes")
            print(f"{age:6}   yes  {'yes' if f[13]=='1' else 'no ':3}     {count}")
    print("Structural rows from the frame, in points")
    print(*rows, sep="\n")
    print("PASS | synthetic stepped display")


def check_install(*, preview=False):
    """One isolated installation check. No persisted or published market state."""
    from datetime import date
    from math import sin
    import json
    from scripts.adaptive_display import replay_header
    from src.adaptive_calibration import SessionCalibration
    from src.adaptive_clock import BidBar, Quote, SessionClock
    from src.adaptive_journal import FeedBatch, JournalSession
    from src.adaptive_overlay import write_overlay
    from src.adaptive_snapshot import snapshot, write_snapshot

    output, inputs = runtime_paths()
    day = date(2025, 7, 9)
    clock = SessionClock(day)
    calibration = SessionCalibration(
        session=day, profile=None, status="calibration_unavailable",
        contact_scale=None, occupancy=(), economic_shapes=(), held_shapes=(),
        har=(), fine=(), common_path=(), reach=(), reach_marginals=(),
        midpoint=(), midpoint_atoms=(), completed_laws=(), raw_competing=(),
        scheduled_midpoint=(), scheduled_bid=(), held_ghost=(),
        held_structural=(), empirical_archive_sha256="synthetic")
    with TemporaryDirectory(prefix="install-", dir=output) as tmp:
        folder = Path(tmp)
        t = clock.context_ms
        prices = [100 + sin(i/7) for i in range(5821)]
        with JournalSession(folder/"check.sqlite", calibration,
                            symbol="US100.cash", source_id="synthetic",
                            model_id="synthetic") as j:
            for i in range(0, 5820, 60):
                q = tuple(Quote(t+k*1000, k, prices[k], prices[k]+.1)
                          for k in range(i+1 if i else 0, i+61))
                x = prices[i:i+60]
                bar = BidBar(t+i*1000, x[0], max(x), min(x), x[-1], 60)
                j.append(FeedBatch(t+(i+60)*1000, q, (bar,)))
            if preview:
                preview_steps(j, folder)
                return
            v = snapshot(j)
            write_snapshot(folder/"check.json", v)
            write_overlay(folder/"check.frame", j, v, offset_minutes=0)
            saved = json.loads((folder/"check.json").read_text(encoding="utf-8"))
            fields = (folder/"check.frame").read_text(encoding="ascii").split("|")
            if (len(fields) != 46 or fields[:3] != ["P7OV1", "A", "US100.cash"]
                    or fields[-1] != "END" or fields[12:14] != ["1", "1"]
                    or int(fields[5]) != saved["watermark_ms"]
                    or saved["watermark_ms"] != clock.at(9, 7)
                    or fields[44] != "GAUSS" or saved["m15_issuances"]
                    or saved["journal_digest"] != j.last_digest):
                raise RuntimeError("Synthetic display check failed")
            header = replay_header(saved)
    print("PASS | SYNTHETIC INSTALLATION CHECK | no market data")
    print(header[1])
    print(header[4])
    print("Ghost uses Gaussian fallback | no forecast assets loaded")
    print("External input folder:", "configured, unused" if inputs else "unset, optional")


def check_notebook():
    """Check the extracted desk and its Python imports without starting a kernel."""
    import sys
    if sys.maxsize <= 2**32:
        raise ValueError("Select 64-bit Python for the notebook")
    from scripts.adaptive_assets import DESK_FILES, folder_inventory, inventory_summary
    report = folder_inventory(ROOT)
    missing = [name for name in DESK_FILES
               if name.endswith((".py", ".ipynb")) and report[name] != "listed"]
    if missing:
        raise ValueError("Extract the full project. Check " + ", ".join(missing))
    from zoneinfo import ZoneInfo
    from scripts.adaptive_demo import PreviewLink, desk_session
    from scripts.adaptive_playback import advance_archive
    from scripts.adaptive_publication import ArchiveDisplay
    import ipykernel, ipywidgets, jinja2, matplotlib.pyplot, pyarrow
    ZoneInfo("America/New_York")
    ZoneInfo("Europe/London")
    output, _ = runtime_paths(require_inputs=False)
    with TemporaryDirectory(dir=output, prefix="setup-"):
        pass
    print(*inventory_summary(report), sep="\n")
    if report["mql5/VWAP_Adaptive.mq5"] != "listed":
        print("Indicator source unavailable | notebook only")


def setup_notebook():
    """Explicit first install only. Never run from the notebook or at import."""
    import subprocess
    import sys
    if sys.maxsize <= 2**32 or sys.version_info[:2] not in ((3,11),(3,12)):
        raise ValueError("Use 64-bit Python 3.11 or 3.12")
    for name in ("requirements-inspection.txt", "requirements-offline.txt",
                 "notebooks/live/live_trading.ipynb", "src/adaptive_clock.py"):
        if not (ROOT/name).is_file():
            raise ValueError("Extract the whole repository first. Missing "+name)
    env = ROOT/".venv"
    try:
        env.mkdir()
    except FileExistsError as exc:
        raise ValueError(".venv already exists. Nothing changed. See Existing installation in docs/offline_setup.md") from exc
    python = str(env/("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    for step, command in (
        ("Creating the project environment", [sys.executable, "-I", "-m", "venv", str(env)]),
        ("Installing notebook packages", [python, "-I", "-m", "pip", "--require-virtualenv",
                                           "install", "-r", "requirements-inspection.txt"]),
        ("Checking package compatibility", [python, "-I", "-m", "pip", "check"]),
        ("Checking the offline notebook", [python, "-m", "scripts.adaptive_runtime", "--notebook"]),
    ):
        print(step, flush=True)
        if subprocess.run(command, cwd=ROOT).returncode:
            raise ValueError(step+" failed. See Existing installation in docs/offline_setup.md")
    print("Setup complete | Select the .venv kernel in notebooks/live/live_trading.ipynb and Run All")


if __name__ == "__main__":
    import sys
    from zoneinfo import ZoneInfoNotFoundError
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        raise SystemExit("Use Python 3.11 or 3.12 for this offline setup.")
    try:
        import argparse
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--preview", action="store_true",
                            help="Check stepped frames using generated inputs only")
        parser.add_argument("--notebook", action="store_true",
                            help="Check notebook imports, writable storage and project file listings")
        parser.add_argument("--setup-notebook", action="store_true",
                            help="Create a fresh .venv, install packages and check the notebook")
        args = parser.parse_args()
        profile = "requirements-inspection.txt" if args.notebook or args.setup_notebook else "requirements-offline.txt"
        if args.setup_notebook:
            if args.preview or args.notebook:
                parser.error("Run --setup-notebook by itself")
            setup_notebook()
            raise SystemExit(0)
        if args.notebook:
            check_notebook()
        if args.preview or not args.notebook:
            check_install(preview=args.preview)
        if args.notebook:
            print("Notebook imports ready | open notebooks/live/live_trading.ipynb in this environment")
    except (ImportError, ZoneInfoNotFoundError) as exc:
        raise SystemExit(f"{exc} | Install {profile} in this interpreter.") from exc
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Offline check failed: {exc}") from exc
