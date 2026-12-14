"""Small research-only helpers for independent, content-addressed checkpoint stages."""
import ast
import hashlib
import json
from pathlib import Path


def signature(source, before=None):
    """Fingerprint executable syntax, excluding later reporting when specified."""
    if before is not None:
        lines = source.splitlines(keepends=True)
        hits = [i for i, line in enumerate(lines) if line.startswith(before)]
        if len(hits) != 1:
            raise RuntimeError(f'Expected one stage boundary: {before}')
        source = ''.join(lines[:hits[0]])
    return hashlib.sha256(ast.dump(ast.parse(source), include_attributes=False).encode()).hexdigest()


def running_source(anchor):
    """Read the current execute request, never future cells or notebook files."""
    from IPython import get_ipython
    shell = get_ipython()
    if shell is None:
        raise RuntimeError('Execute this research stage in Jupyter.')
    candidates = []
    try:
        candidates.append(shell.get_parent().get('content', {}).get('code', ''))
    except (AttributeError, TypeError):
        pass
    try:
        candidates.append(shell.history_manager.input_hist_raw[-1])
    except (AttributeError, IndexError, TypeError):
        pass
    for source in candidates:
        if isinstance(source, str) and source.lstrip().startswith(anchor):
            return source.lstrip()
    raise RuntimeError(f'Cannot identify executing cell: {anchor}. Run that cell directly.')


def digest(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def compatible(name, value):
    # Baselines generated once from the exact approved, patched source by the installer.
    # A changed helper implementation must not silently inherit a legacy cache.
    core = Path(__file__).read_text(encoding='utf-8').split('\n# Installer-generated compatibility baselines\n', 1)[0]
    return hashlib.sha256(core.encode()).hexdigest() == CORE_SHA and BASELINE.get(name) == value


def stage(root, kind, inputs, legacy_id=None, allow_legacy=False):
    root = Path(root)
    old = root / legacy_id / kind if legacy_id else None
    if allow_legacy and old is not None and old.is_dir():
        folder, key, legacy = old, legacy_id, True
    else:
        key = digest('research-stage-v1', kind, inputs, hashlib.sha256(Path(__file__).read_bytes()).hexdigest())[:24]
        folder, legacy = root / 'stages-v1' / key / kind, False
    folder.mkdir(parents=True, exist_ok=True)
    return folder, key, legacy


def rebuilt(folder, legacy):
    """Do not reuse pre-cleanup fitted releases after rebuilding an upstream legacy session."""
    if legacy:
        (Path(folder) / '.upstream_rebuilt').touch()


def archive_digest(folder, dates):
    """Bind new releases to the actual verified upstream completion manifests."""
    return digest([(date, hashlib.sha256((Path(folder)/date/'complete.json').read_bytes()).hexdigest()) for date in dates])


def legacy_releases_ok(folder, legacy):
    return legacy and not (Path(folder) / '.upstream_rebuilt').exists()
# Installer-generated compatibility baselines
CORE_SHA='25713557dd18a23538189af5f4578fd6f2774d577be7b7705cf7dea38b0a6e07'
BASELINE={'ghost.setup': 'f9a691daf464c0611d2b78058e141b512f2d44cdd651ed247fbe33a0f71ca5ea', 'ghost.archive': '8aa8b2443163b2eba1ee323c275641efb489af98696aa21def85662fe0d8555e', 'ghost.fit': '67bec9773a3f252ac2b04de2c9c65ceba8ca106c4523eb85afbc5f3eafa8e23e', 'sequential.setup': 'cf51aa8024b2e7cf170e4ae89d50ea2f67aa4f867f541c9a1d8e548736e9fb64', 'sequential.archive': '760a75da9cb4570f22fc7cb3a222809c67b94d4ebf53e91ad28311e9da7df67f', 'sequential.fit': '08d24d5ffe5712b10dfdb7f852f5d812a4802175ae80fd3aa51b88c26790f434'}
