"""Actual nearest-boundary reach, distinct from normalised path barriers."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import sqrt
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from .adaptive_contacts import SYSTEMS
from .adaptive_features import scheduled_origin

PARAMETERS="artifacts/research_tables/sequential_boundary/event_law_monthly_parameters.csv"
PARAM_SHA="5c60442b9fd55d6cc584a64e768b16a6892cc0a8303c9c0d0d4b6c68cb20d55b"
HORIZONS={s:(300,900) if s==SYSTEMS[0] else (60,300) for s in SYSTEMS}


@dataclass(frozen=True)
class ReachOrigin:
    session: date
    origin_ms: int
    system: str
    native_price: str
    age_limit_s: int
    geometry: object
    price: float | None
    scale: float | None
    nearest: tuple | None

    @property
    def ready(self):
        return self.nearest is not None

    @property
    def distances(self):
        if not self.ready:
            return None
        lo,hi=self.nearest
        b=self.geometry.levels
        return ((self.price-b[lo])/self.scale,(b[hi]-self.price)/self.scale)


def reach_origin(state, history, t):
    h0,hmax=HORIZONS[state.system]
    cadence=60 if state.system==SYSTEMS[0] else 15
    if (history.clock.session!=state.clock.session or history.native_price!=state.native_price
            or history.step_s!=1 or history.strict_before
            or history.age_limit_s!=state.age_limit_s
            or not scheduled_origin(state.clock,t,cadence,hmax)
            or not history.samples or history.samples[-1].cutoff_ms!=t or state.time>t):
        raise ValueError("Incompatible scheduled reach origin")
    sample=history.samples[-1]
    if sample.quote!=state.quote or sample.segment!=state.segment:
        raise ValueError("Origin clocks do not share the same completed quote group")
    g=state.geometry
    if g is not None and t-g.publication_ms >= (60000 if state.system==SYSTEMS[0] else 5000):
        raise ValueError("Missing scheduled geometry publication")
    p=history.price(sample)
    rv=history.rv(300)
    a=sqrt(rv*h0/300) if rv is not None and rv>0 else None
    nearest=None
    if state.ready_at(t) and p is not None and a is not None:
        lo=[i for i,b in enumerate(g.levels) if b<p]
        hi=[i for i,b in enumerate(g.levels) if b>p]
        if lo and hi:
            nearest=(lo[-1],hi[0])
    return ReachOrigin(state.clock.session,t,state.system,state.native_price,state.age_limit_s,g,p,a,nearest)


@dataclass(frozen=True)
class ReachRelease:
    system: str
    effective: date
    latest_training_session: date
    horizon_s: int
    training_sessions: int
    training_paths: int
    marginals_sha256: str
    archive_sha256: str
    fixed_base: tuple
    moving_base: tuple
    moving_bins: tuple
    zone_base: tuple | None = None


def load_reach_releases(path):
    raw=Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=PARAM_SHA:
        raise ValueError("Frozen reach parameter archive differs")
    rows=pd.read_csv(BytesIO(raw),float_precision="round_trip")
    result=[]
    for r in rows.itertuples(index=False):
        d,l=date.fromisoformat(r.refit_date),date.fromisoformat(r.latest_path_session)
        moving=tuple(tuple(getattr(r,f"moving_{side}_bin{i}") for i in range(5)) for side in ("lower","upper"))
        fixed=(r.fixed_lower,r.fixed_upper); base=(r.moving_lower,r.moving_upper)
        zones=tuple(float(getattr(r,f"zone{i}")) for i in range(7))
        if (l>=d or r.path_sessions<1 or r.path_n<1 or r.horizon not in HORIZONS[r.system]
                or not all(0<=p<=1 for p in (*fixed,*base,*moving[0],*moving[1],*zones))
                or abs(sum(zones)-1)>1e-12):
            raise ValueError("Invalid released reach parameters")
        result.append(ReachRelease(r.system,d,l,int(r.horizon),int(r.path_sessions),int(r.path_n),
                        r.path_marginals_sha256,PARAM_SHA,fixed,base,moving,zones))
    for r in result:
        pair=[x for x in result if x.system==r.system and x.effective==r.effective]
        if len(pair)!=2 or set(x.horizon_s for x in pair)!=set(HORIZONS[r.system]) or any(
                (x.training_paths,x.training_sessions,x.latest_training_session)!=(r.training_paths,r.training_sessions,r.latest_training_session) for x in pair):
            raise ValueError("Common longest-horizon release population differs")
    return tuple(result)


@dataclass(frozen=True,eq=False)
class ReachMarginals:
    release: ReachRelease
    values: np.ndarray

    def __post_init__(self):
        a=np.ascontiguousarray(self.values,dtype="<f8")
        if (a.shape!=(self.release.training_paths,3) or not np.isfinite(a).all()
                or (np.diff(a,axis=0)<0).any() or sha256(a.tobytes()).hexdigest()!=self.release.marginals_sha256):
            raise ValueError("Not the original sorted minimum/maximum/terminal release")
        object.__setattr__(self,"values",np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape))


@dataclass(frozen=True)
class ReachForecast:
    origin: ReachOrigin
    horizon_s: int
    release: ReachRelease | None
    status: str
    fixed_brownian: tuple | None
    fixed_base: tuple | None
    moving_base: tuple | None
    moving_empirical_bins: tuple | None
    fixed_empirical: tuple | None
    empirical_status: str
    terminal_brownian_zones: tuple | None = None
    terminal_empirical_zones: tuple | None = None
    terminal_base_zones: tuple | None = None

    @property
    def expiry_ms(self):
        return self.origin.origin_ms+1000*self.horizon_s


def issue_reach(origin,horizon_s,releases,marginals=()):
    h0,hmax=HORIZONS[origin.system]
    if horizon_s not in (h0,hmax):
        raise ValueError("Unsupported native reach horizon")
    r=max((r for r in releases if release_allowed(origin.session,releases) and r.system==origin.system
           and r.horizon_s==horizon_s and r.effective<=origin.session),
          key=lambda r:r.effective,default=None)
    if not origin.ready:
        return ReachForecast(origin,horizon_s,r,"state_unavailable",None,None,None,None,None,"state_unavailable")
    d=np.array(origin.distances)
    width=sqrt(horizon_s/h0)
    brown=tuple(2*ndtr(-d/width))
    z=(np.asarray(origin.geometry.levels)-origin.price)/origin.scale
    brown_zones=tuple(np.diff(np.r_[0.,ndtr(z/width),1.]))
    if r is None:
        return ReachForecast(origin,horizon_s,None,"control_only",brown,None,None,None,None,"release_unavailable",brown_zones)
    bins=np.searchsorted([.5,1.,2.,4.],d,side="right")
    moving=tuple(r.moving_bins[i][b] for i,b in enumerate(bins))
    atom=next((x for x in marginals if x.release==r),None)
    emp=emp_zones=None
    if atom is not None:
        a,n=atom.values,r.training_paths
        emp=(np.searchsorted(a[:,0],-d[0],side="right")/n,
             1-np.searchsorted(a[:,1],d[1],side="left")/n)
        emp_zones=tuple(np.diff(np.r_[0.,np.searchsorted(a[:,2],z,side="right")/n,1.]))
    return ReachForecast(origin,horizon_s,r,"ready",brown,r.fixed_base,r.moving_base,moving,
                         emp,"ready" if emp is not None else "marginals_unavailable",
                         brown_zones,emp_zones,r.zone_base)