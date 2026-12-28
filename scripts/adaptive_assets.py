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