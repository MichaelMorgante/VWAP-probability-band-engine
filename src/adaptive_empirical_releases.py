"""Compact dated calibration atoms; verify every admitted monthly release once."""
from dataclasses import dataclass
from datetime import date
from hashlib import file_digest
from pathlib import Path
import numpy as np
from .adaptive_boundary_reach import HORIZONS, ReachMarginals
from .adaptive_midpoint_terminal import MidpointAtoms, PRIMARY

ARCHIVE="artifacts/model_releases/native_empirical_atoms_2025.npz"
SYSTEM_CODES={s:i for i,s in enumerate(HORIZONS)}


def reach_key(system,h,d):
    return f"r{SYSTEM_CODES[system]}_{h}_{d:%Y%m%d}"


def midpoint_key(h,d):
    return f"m_{h}_{d:%Y%m%d}"


@dataclass(frozen=True)
class EmpiricalCalibrations:
    reach: tuple
    midpoint: tuple
    archive_sha256: str


def load_empirical_calibrations(path,reach_releases,midpoint_releases):
    """No research or local ticks needed during operational initialisation."""
    reach_releases=tuple(reach_releases)
    midpoint_releases=tuple(r for r in midpoint_releases if r.horizon_s in (30,60))
    cohorts={("m",h) for h in (30,60)} | {
             (f"r{SYSTEM_CODES[s]}",h) for s,hs in HORIZONS.items() for h in hs}
    maxima={}
    for r in reach_releases:
        k=(f"r{SYSTEM_CODES[r.system]}",r.horizon_s)
        maxima[k]=max(maxima.get(k,date.min),r.latest_training_session)
    for r in midpoint_releases:
        k=("m",r.horizon_s)
        maxima[k]=max(maxima.get(k,date.min),r.latest_training_session)
    groups={k:{} for k in cohorts}
    path=Path(path)
    with np.load(path,allow_pickle=False) as archive:
        if len(set(archive.files))!=len(archive.files):
            raise ValueError("Duplicate atom archive member")
        for key in archive.files:
            family,h,stamp=key.split("_")
            d=date.fromisoformat(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
            k=(family,int(h))
            a=archive[key]
            if (k not in maxima or d.year!=2025 or d>maxima[k] or d in groups[k]
                    or len(stamp)!=8 or a.dtype!=np.dtype("<f8") or not np.isfinite(a).all()):
                raise ValueError("Invalid empirical calibration member")
            if family=="m":
                if a.ndim!=1:
                    raise ValueError("Midpoint atoms must be a vector")
            elif (a.ndim!=2 or a.shape[1]!=3 or (a[:,0]>0).any() or (a[:,1]<0).any()
                  or (a[:,2]<a[:,0]).any() or (a[:,2]>a[:,1]).any() or not len(a)):
                raise ValueError("Reach path extrema/terminal are inconsistent")
            groups[k][d]=a
    # Shared longest-horizon risk-set rows, not independent short-horizon support.
    for s,(h0,h1) in HORIZONS.items():
        family=f"r{SYSTEM_CODES[s]}"
        a,b=groups[(family,h0)],groups[(family,h1)]
        if a.keys()!=b.keys():
            raise ValueError("Reach horizon calendars differ")
        for d,x in a.items():
            y=b[d]
            if (x.shape!=y.shape or (y[:,0]>x[:,0]).any() or (y[:,1]<x[:,1]).any()):
                raise ValueError("Reach path extrema are not nested")
    reach=[]
    for r in reach_releases:
        g=groups[(f"r{SYSTEM_CODES[r.system]}",r.horizon_s)]
        ds=sorted(d for d in g if d<r.effective)
        if len(ds)!=r.training_sessions or ds[-1]!=r.latest_training_session:
            raise ValueError("Reach release chronology differs")
        a=np.sort(np.concatenate([g[d] for d in ds]),axis=0)
        try:
            reach.append(ReachMarginals(r,a))  # exact frozen little-endian hash
        except ValueError as exc:
            raise ValueError(f"Reach calibration mismatch: {r.system} {r.horizon_s}s {r.effective}") from exc
    mid=[]
    for r in midpoint_releases:
        g=groups[("m",r.horizon_s)]
        ds=sorted(d for d in g if d<r.effective)
        if (len(ds)!=r.training_sessions or ds[0]!=r.first_training_session
                or ds[-1]!=r.latest_training_session):
            raise ValueError("Midpoint release chronology differs")
        z=np.concatenate([g[d] for d in ds])
        c=float(np.sqrt(np.mean(z*z)))
        if len(z)!=r.training_observations or not np.isclose(
                c,r.correction(PRIMARY[r.horizon_s]),rtol=0,atol=1e-10):
            raise ValueError(f"Midpoint training population or RMS differs: {r.horizon_s}s {r.effective}")
        try:
            mid.append(MidpointAtoms(r,np.sort(z/c)))
        except ValueError as exc:
            raise ValueError(f"Midpoint atom mismatch: {r.horizon_s}s {r.effective}") from exc
    with path.open("rb") as f:
        digest=file_digest(f,"sha256").hexdigest()
    return EmpiricalCalibrations(tuple(reach),tuple(mid),digest)