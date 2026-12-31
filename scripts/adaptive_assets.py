"""Portable identity and diagnostics for an already authorised installation."""
from hashlib import sha256
import json
from pathlib import Path

from src.adaptive_calibration import load_calibrations
from src.adaptive_prospective import (
    MANIFEST, POLICY, canonical, file_sha, manifest_for, release_paths,
)


def model_id(root):
    """Preserve the existing journal identity, including original source bytes."""
    root = Path(root)
    paths = set(release_paths()) | {
        p.relative_to(root).as_posix() for p in (root/"src").glob("*.py")}
    lines = (f"{p}:{file_sha(root/p)}" for p in sorted(paths))
    return sha256("\n".join(lines).encode()).hexdigest()


def _file(root, name):
    p = root/name
    if not p.is_file() or p.resolve() != p:
        raise ValueError(f"Missing or redirected package file: {name}")
    with p.open("rb") as stream:
        prefix = stream.read(128)
    if prefix.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError(f"Git LFS pointer instead of data: {name}. "
                         "Use a complete approved package for this version.")
    if not prefix:
        raise ValueError(f"Empty package file: {name}")
    return p


def inspection_assets(root):
    """Precheck bytes before decoding, then retain full native validation."""
    root = Path(root).resolve()
    manifest = _file(root, MANIFEST)
    try:
        frozen = json.loads(manifest.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Unreadable calibration manifest") from exc
    names = release_paths()
    if (not isinstance(frozen, dict) or type(frozen.get("schema")) is not int
            or frozen["schema"] != 1 or frozen.get("policy") != POLICY
            or not isinstance(frozen.get("assets"), dict)
            or set(frozen["assets"]) != set(names)):
        raise ValueError("Incompatible calibration manifest or file list")
    body = {k: v for k, v in frozen.items() if k != "candidate_id"}
    if sha256(canonical(body).encode()).hexdigest() != frozen.get("candidate_id"):
        raise ValueError("Calibration manifest identity differs")
    files = {name: _file(root, name) for name in names}
    for name, path in files.items():
        if file_sha(path) != frozen["assets"][name]:
            raise ValueError(f"Calibration file differs: {name}")
    catalogue = load_calibrations(root)
    if manifest_for(root, catalogue) != frozen:
        raise ValueError("Frozen release manifest differs")
    return model_id(root), frozen["candidate_id"], catalogue


DESK_FILES = (
    "notebooks/live/live_trading.ipynb", "mql5/VWAP_Adaptive.mq5",
    "requirements-inspection.txt", "requirements-offline.txt",
    "scripts/adaptive_assets.py", "scripts/adaptive_demo.py", "scripts/adaptive_display.py",
    "scripts/adaptive_playback.py", "scripts/adaptive_publication.py", "scripts/adaptive_runtime.py",
    "src/adaptive_coordinator.py", "src/adaptive_journal.py", "src/adaptive_m15_view.py",
    "src/adaptive_release_policy.py", "src/adaptive_snapshot.py",
)
LFS_FILES = ("artifacts/model_releases/common_path_atoms_2025.parquet",
             "artifacts/model_releases/native_empirical_atoms_2025.npz")


LIVE_FILES = ("scripts/run_adaptive_shadow.py", "src/adaptive_mt5_feed.py",
              "src/adaptive_shadow.py", "src/mt5_clock.py", "src/adaptive_overlay.py")


def inventory_names():
    return tuple(dict.fromkeys((*DESK_FILES, *LIVE_FILES, MANIFEST, *release_paths(), *LFS_FILES)))


def size_status(name, size):
    if not size:
        return "unusable"
    return "pointer-sized" if name in LFS_FILES and size <= 1024 else "listed"


def folder_inventory(root):
    """Stat expected paths only. Skip links, Windows reparse points and special files."""
    import stat
    root = Path(root).resolve()
    def check(name):
        path = root
        try:
            for part in Path(name).parts:
                path = path/part
                entry = path.lstat()
                if (stat.S_ISLNK(entry.st_mode)
                        or getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    return "unusable"
            if not stat.S_ISREG(entry.st_mode):
                return "unusable"
            return size_status(name, entry.st_size)
        except FileNotFoundError:
            return "missing"
        except OSError:
            return "unusable"
    return {name: check(name) for name in inventory_names()}


def inventory_summary(report):
    problems = [name for name in inventory_names() if report.get(name) != "listed"]
    desk = sum(name in DESK_FILES + LIVE_FILES for name in problems)
    blocked = len(problems)-desk
    files = f"{desk} missing or unusable" if desk else "listed"
    assets = f"incomplete ({blocked} flagged)" if blocked else "listed, integrity unverified"
    lfs = " | ".join(Path(n).suffix[1:]+" "+report.get(n, "missing") for n in LFS_FILES)
    return (f"Key project files: {files}",
            f"Calibration: {assets} | not loaded", "LFS size check: "+lfs,
            *(f"{report.get(name, 'missing')} | {name}" for name in problems))


def zip_inventory(path):
    """Inspect member metadata only. Never extract or decode calibration data."""
    from zipfile import ZipFile
    from collections import Counter

    with ZipFile(path) as package:
        entries = package.infolist()
    anchor = DESK_FILES[0]
    roots = [e.filename[:-len(anchor)] for e in entries
             if e.filename == anchor or e.filename.endswith("/"+anchor)]
    if len(roots) != 1:
        raise ValueError("Expected one project containing the operational notebook")
    prefix = roots[0]
    names = Counter(e.filename.casefold() for e in entries)
    members = {e.filename: e for e in entries}
    result = {}
    for name in inventory_names():
        key = prefix+name
        entry = members.get(key)
        if names[key.casefold()] > 1:
            status = "ambiguous"
        elif entry is None:
            status = "missing"
        elif (entry.flag_bits & 1 or (entry.external_attr >> 28) not in (0, 8)
              or entry.external_attr & 0x10):
            status = "unusable"
        else:
            status = size_status(name, entry.file_size)
        result[name] = status
    return result


if __name__ == "__main__":
    import argparse
    from zipfile import BadZipFile

    parser = argparse.ArgumentParser(description="Check ZIP listings without opening data files")
    parser.add_argument("--check-zip", type=Path, required=True)
    try:
        report = zip_inventory(parser.parse_args().check_zip)
    except (BadZipFile, OSError, ValueError) as exc:
        raise SystemExit(f"Cannot inspect ZIP: {exc}")
    for name, status in report.items():
        if status != "listed" or name.endswith((".npz", ".parquet")):
            print(status, name)
    for line in inventory_summary(report):
        print(line)
    print("ZIP inventory only | no payloads verified | no activation")
    if any(status != "listed" for status in report.values()):
        raise SystemExit("Incomplete package. Do not use calibrated mode.")
