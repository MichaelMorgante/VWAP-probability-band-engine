"""Immutable, earlier-effective common-path empirical atom releases."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .dynamic_distribution import Empirical

ATOM_ARCHIVE = "artifacts/model_releases/common_path_atoms_2025.parquet"
PARAMETERS = "artifacts/research_tables/prospective_probability/common_path_release_parameters.csv"
PARAM_SHA = "74bc2edf43516be6c6eef7a862130ee738695bf45a9f4aceaf1f1ee635b1aa80"
SOURCE_ARCHIVE = "75c1694cff0f0c192dfbea64e21dca535072c030d854838bf7522e8711d2fe92"
SOURCE_STAGE = "436cd9bc645f4990be0eaa95"
FIT_ID = "3742694dca3b3e3656a0d640de58c978b7713ba5c8d6252e2da5007d8efca801"
RELEASES = ("2025-04-03","2025-05-01","2025-06-02","2025-07-01","2025-08-01",
            "2025-09-02","2025-10-01","2025-11-03","2025-12-01")
HORIZONS = (60,300,900)
DISTANCES = (.5,1.,2.,3.)
PREFIXES = ("d05","d1","d2","d3")
EVENT_FIELDS = ("zone60","zone900","cause900","delay900","lower60","upper60","lower900","upper900")
XCOL = tuple(f"x{h}" for h in HORIZONS)
EVENT_COLUMNS = tuple(f"{p}_{name}" for p in PREFIXES for name in EVENT_FIELDS)
COLUMNS = ("session_date","origin_ms",*XCOL,*EVENT_COLUMNS)
METADATA = {b"schema":b"common-path-atoms-v1",b"source_archive":SOURCE_ARCHIVE.encode(),
            b"source_stage":SOURCE_STAGE.encode(),b"fit_identity":FIT_ID.encode(),
            b"parameter_sha256":PARAM_SHA.encode()}


def immutable(values):
    a=np.ascontiguousarray(values,dtype=np.float64)
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)


def check_atom_events(events):
    """Exact stored categories; no new path ordering or geometry inference."""
    if events.ndim!=3 or events.shape[1:]!=(4,8):
        raise ValueError("Unexpected common-path event schema")
    for k in range(4):
        z0,z1,cause,delay,l0,u0,l1,u1=events[:,k,:].T
        if (not np.isin(z0,[0,1,2]).all() or not np.isin(z1,[0,1,2]).all()
                or not np.isin(cause,[0,1,2,3]).all()
                or not np.isin(events[:,k,4:],[0,1]).all()
                or not np.isnan(delay[cause==0]).all()
                or not (np.isfinite(delay[cause>0])&(delay[cause>0]>0)&(delay[cause>0]<900)).all()):
            raise ValueError("Invalid path event atom")
        hit=cause>0; hit60=hit&(delay<60)
        if (not np.array_equal(hit,(l1+u1)>0)
                or not np.array_equal(hit60,(l0+u0)>0)
                or (l0>l1).any() or (u0>u1).any()
                or not ((z0!=0)|(l0==1)).all() or not ((z0!=2)|(u0==1)).all()
                or not ((z1!=0)|(l1==1)).all() or not ((z1!=2)|(u1==1)).all()
                or not ((cause!=1)|(u1==1)).all() or not ((cause!=2)|(l1==1)).all()
                or not ((cause!=3)|((l1==1)&(u1==1))).all()):
            raise ValueError("Incoherent terminal/reach/first-event atom")
    if (np.diff(events[:,:,4:],axis=1)>0).any():
        raise ValueError("Reach must be nested as distance increases")


@dataclass(frozen=True, eq=False)
class PathRelease:
    effective: date
    latest_training_session: date
    training_sessions: int
    artifact_sha256: str
    endpoints: np.ndarray = field(repr=False)
    events: np.ndarray = field(repr=False)
    source_archive: str=SOURCE_ARCHIVE
    fit_identity: str=FIT_ID

    def __post_init__(self):
        x,e=immutable(self.endpoints),immutable(self.events)
        if (self.latest_training_session>=self.effective or self.training_sessions<1
                or x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all()
                or len(e)!=len(x)):
            raise ValueError("Invalid earlier-effective path release")
        check_atom_events(e)
        object.__setattr__(self,"endpoints",x)
        object.__setattr__(self,"events",e)

    @property
    def training_paths(self):
        return len(self.endpoints)

    @property
    def identity(self):
        return f"{self.fit_identity}:{self.effective.isoformat()}:{self.artifact_sha256}"

    @cached_property
    def _marginals(self):
        # Sort once per monthly release/horizon without altering joint row order.
        return tuple(Empirical.from_atoms(self.endpoints[:,j]) for j in range(3))

    def atoms_at(self,horizon_s):
        return self.endpoints[:,HORIZONS.index(horizon_s)]

    def marginal(self,horizon_s):
        return self._marginals[HORIZONS.index(horizon_s)]

    @cached_property
    def _normal_sds(self):
        # Same zero-location second moment, once per release/horizon.
        return tuple(float(np.sqrt(np.mean(self.atoms_at(h)**2))) for h in HORIZONS)

    def normal_sd(self,horizon_s):
        return self._normal_sds[HORIZONS.index(horizon_s)]


def read_parameters(path):
    raw=Path(path).read_bytes()
    if sha256(raw.replace(b"\r\n",b"\n")).hexdigest()!=PARAM_SHA:
        raise ValueError("Frozen common-path parameter archive differs")
    f=pd.read_csv(BytesIO(raw),float_precision="round_trip",dtype={"release":str,"latest_session":str})
    if (len(f)!=27 or f.duplicated(["release","horizon_seconds"]).any()
            or set(f.release)!=set(RELEASES) or set(f.horizon_seconds)!=set(HORIZONS)
            or not f.fit_identity.eq(FIT_ID).all()):
        raise ValueError("Frozen common-path parameter schema differs")
    return f


def release_from_frame(frame, parameters, artifact_sha256):
    if tuple(frame.columns)!=COLUMNS or frame.empty:
        raise ValueError("Unexpected atom archive columns")
    f=frame.reset_index(drop=True)
    dates=f.session_date.to_numpy(str)
    offsets=f.origin_ms.to_numpy()
    if (not all(x.startswith("2025-") and date.fromisoformat(x).year==2025 for x in dates)
            or f.duplicated(["session_date","origin_ms"]).any()
            or not f[["session_date","origin_ms"]].equals(f[["session_date","origin_ms"]].sort_values(
                ["session_date","origin_ms"]).reset_index(drop=True))
            or not np.isin(offsets,np.arange(7200000,22440001,60000)).all()
            or dates[-1]>=RELEASES[-1]):
        raise ValueError("Archive must contain only ordered earlier admitted atoms")
    x=f[list(XCOL)].to_numpy(float)
    e=f[list(EVENT_COLUMNS)].to_numpy(float).reshape(-1,4,8)
    out=[]
    for r in RELEASES:
        n=int(np.searchsorted(dates,r,side="left")); sessions=len(set(dates[:n]))
        if n==0 or sessions<40:
            raise ValueError("Insufficient frozen training support")
        item=PathRelease(date.fromisoformat(r),date.fromisoformat(dates[n-1]),sessions,
                         artifact_sha256,x[:n],e[:n])
        for h in HORIZONS:
            ref=parameters.loc[parameters.release.eq(r)&parameters.horizon_seconds.eq(h)].iloc[0]
            if (item.training_paths!=ref.n or item.training_sessions!=ref.training_sessions
                    or item.latest_training_session.isoformat()!=ref.latest_session):
                raise ValueError("Original release support differs")
            a=item.atoms_at(h)
            np.testing.assert_allclose([item.normal_sd(h),a.min(),a.max()],
                [ref.normal_sd,ref.normalized_min,ref.normalized_max],atol=1e-12,rtol=0)
        out.append(item)
    if out[-1].training_paths!=len(f):
        raise ValueError("Unreleased atoms in runtime archive")
    return tuple(out)


def load_path_releases(path, parameters_path):
    import pyarrow.parquet as pq
    content=Path(path).read_bytes()
    table=pq.read_table(BytesIO(content))
    meta=table.schema.metadata or {}
    if any(meta.get(k)!=v for k,v in METADATA.items()):
        raise ValueError("Unrecognised path archive lineage")
    return release_from_frame(table.to_pandas(),read_parameters(parameters_path),sha256(content).hexdigest())


def path_at(session,releases):
    if not release_allowed(session,releases):
        return None  # later-session release policy not approved
    return max((r for r in releases if r.effective<=session),
               key=lambda r:r.effective,default=None)