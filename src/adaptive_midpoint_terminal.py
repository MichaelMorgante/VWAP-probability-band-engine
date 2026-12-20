"""Retained native midpoint terminal candidates on their original common support."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from .adaptive_geometry import LocalPublication
from .adaptive_occupancy import LEVELS, MODEL
from .adaptive_features import scheduled_origin
from .dynamic_distribution import Empirical, Gaussian, TwoPieceStudentT
from .price_probability import PriceDistribution

PARAMETERS = "artifacts/research_tables/adaptive_boundary/terminal_distribution_monthly_parameters.csv"
PARAM_SHA = "bf14573c0645e9c5613c30a22bd2e66039760346a71b4b1633d771e84422ccc5"
PRIMARY = {30:"EWMA RV",60:"EWMA RV",300:"HAR RV"}
SCALE_NAMES = {h:("Persistence","Residual RMS","EWMA RV")+(("HAR RV",) if h!=30 else ())
               for h in PRIMARY}


@dataclass(frozen=True)
class MidpointRelease:
    effective: date
    horizon_s: int
    first_training_session: date
    latest_training_session: date
    training_sessions: int
    training_observations: int
    corrections: tuple
    df: float
    empirical_mean: float
    quantiles: tuple
    archive_sha256: str = PARAM_SHA

    def correction(self, key):
        return dict(self.corrections)[key]


def load_midpoint_releases(path):
    raw=Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=PARAM_SHA:
        raise ValueError("Frozen midpoint terminal archive differs")
    f=pd.read_csv(BytesIO(raw),float_precision="round_trip")
    out=[]
    for (effective,h),g in f.groupby(["refit_date","horizon"],sort=True):
        h=int(h); d=date.fromisoformat(effective)
        if tuple(g.scale)!=SCALE_NAMES[h]:
            raise ValueError("Original scale population differs")
        a=g.loc[g.scale.eq(PRIMARY[h])].iloc[0]
        first,last=(date.fromisoformat(a[k]) for k in ("first_training_session","latest_training_session"))
        ns,n=int(a.training_sessions),int(a.training_observations)
        c=tuple(zip(g.scale,map(float,g.rms_correction)))
        q=tuple(float(a[f"empirical_q_{p:g}"]) for p in LEVELS)
        if (not first<=last<d or first.year!=2025 or d.year!=2025 or ns<15 or n<1000
                or g[["first_training_session","latest_training_session","training_sessions",
                      "training_observations"]].drop_duplicates().shape[0]!=1
                or not all(isfinite(v) and v>0 for _,v in c)
                or not bool(a.student_fit_success) or not 2<a.nu<=100
                or not all(isfinite(v) for v in (a.empirical_mean,*q))
                or tuple(sorted(q))!=q):
            raise ValueError("Malformed midpoint release")
        out.append(MidpointRelease(d,h,first,last,ns,n,c,float(a.nu),
                                    float(a.empirical_mean),q))
    if len(out)!=25 or tuple(sum(r.horizon_s==h for r in out) for h in PRIMARY)!=(9,8,8):
        raise ValueError("Original midpoint release count differs")
    return tuple(out)


@dataclass(frozen=True,eq=False)
class MidpointAtoms:
    release: MidpointRelease
    sample: np.ndarray = field(repr=False)

    def __post_init__(self):
        a=np.asarray(self.sample,dtype="<f8")
        r=self.release
        if (r.horizon_s not in (30,60) or a.shape!=(r.training_observations,)
                or not np.isfinite(a).all() or (np.diff(a)<0).any()
                or not np.isclose(np.mean(a*a),1,rtol=0,atol=1e-10)
                or not np.isclose(a.mean(),r.empirical_mean,rtol=0,atol=1e-10)
                or not np.allclose(np.quantile(a,LEVELS,method="inverted_cdf"),
                                   r.quantiles,rtol=0,atol=1e-10)):
            raise ValueError("Midpoint empirical atoms do not reproduce archived calibration")
        object.__setattr__(self,"sample",np.frombuffer(a.tobytes(),dtype="<f8"))

    @cached_property
    def sha256(self):
        return sha256(self.sample.tobytes()).hexdigest()

    @cached_property
    def distribution(self):
        return Empirical.from_atoms(self.sample)


@dataclass(frozen=True)
class MidpointTerminalForecast:
    session: date
    origin_ms: int
    horizon_s: int
    age_limit_s: int
    model: str
    status: str
    release: MidpointRelease | None
    native_midpoint: float | None
    law: PriceDistribution | None
    variation_inputs: tuple
    empirical_sha256: str | None = None

    target = "native_midpoint_terminal_price"
    native_price = "midpoint"
    point_units = "price_points"

    @property
    def expiry_ms(self):
        return self.origin_ms+1000*self.horizon_s

    @property
    def ready(self):
        return self.status=="ready"


def issue_midpoint_terminal(variation, local, origin_ms, horizon_s, releases, atoms=()):
    """Consume current canonical variation and local geometry; never fit or use labels."""
    clock=variation.clock
    if horizon_s not in PRIMARY or not scheduled_origin(clock,origin_ms,15,horizon_s):
        raise ValueError("Outside original midpoint terminal origin domain")
    inputs=variation.issue(origin_ms,horizon_s)
    s=variation.five.samples[-1]
    if (not isinstance(local,LocalPublication) or local.model!=MODEL
            or local.session!=clock.session or local.publication_ms!=origin_ms
            or local.age_limit_s!=variation.age_limit_s or local.segment!=s.segment
            or local.midpoint!=variation.five.price(s)
            or (s.quote is not None and (local.quote_timestamp_ms,local.quote_sequence)
                !=(s.quote.timestamp_ms,s.quote.sequence))):
        raise ValueError("Current shared native midpoint publication required")
    r=max((r for r in releases if release_allowed(clock.session,releases) and r.horizon_s==horizon_s
           and r.effective<=clock.session),key=lambda x:x.effective,default=None)
    rv={x.model:x.expected_rv for x in inputs if x.status=="ready"}
    scale={"Residual RMS":local.width}
    for key,model in (("Persistence","Past-level persistence"),("EWMA RV","EWMA 1s H60"),
                      ("HAR RV","HAR-RV 5s")):
        v=rv.get(model)
        scale[key]=sqrt(v) if v is not None and isfinite(v) and v>0 else None
    common=local.ready and all(scale[k] is not None and isfinite(scale[k]) and scale[k]>0
                               for k in SCALE_NAMES[horizon_s])
    primary=PRIMARY[horizon_s]
    specs=[("Persistence Gaussian","Persistence",True,"Gaussian"),
           ("Residual RMS Gaussian","Residual RMS",True,"Gaussian"),
           ("RV raw Gaussian",primary,False,"Gaussian"),
           ("RV calibrated Gaussian",primary,True,"Gaussian")]
    if horizon_s in (30,60):
        specs.extend((("RV Student-t",primary,True,"Student-t"),
                      ("RV empirical",primary,True,"Empirical")))
    if horizon_s in (60,300):
        specs.append(("Alternative RV Gaussian","HAR RV" if horizon_s==60 else "EWMA RV",True,"Gaussian"))
    result=[]
    for name,key,corrected,family in specs:
        law=None
        empirical_sha=None
        status="release_unavailable" if r is None else "state_unavailable"
        if r is not None and common:
            dist=None
            if family=="Gaussian":
                dist=Gaussian().freeze()
            elif family=="Student-t":
                dist=TwoPieceStudentT(r.df).freeze()
            else:
                a=next((a for a in atoms if a.release==r),None)
                if a is not None:
                    dist=a.distribution
                    empirical_sha=a.sha256
            status="atoms_unavailable" if dist is None else "ready"
            if dist is not None:
                width=scale[key]*(r.correction(key) if corrected else 1)
                law=PriceDistribution(local.midpoint,width,dist)
        result.append(MidpointTerminalForecast(clock.session,origin_ms,horizon_s,variation.age_limit_s,
                       name,status,r,local.midpoint,law,inputs,empirical_sha))
    return tuple(result)