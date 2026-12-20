"""Native midpoint realized-variation forecasts, not terminal variances."""
from collections import deque
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_features import NativeReturns, scheduled_origin

HAR_ARCHIVE = "artifacts/research_tables/conditional_volatility/har_monthly_parameters.csv"
HAR_SHA = "20736ed0dd5a5d6ec581cac82a1b12417620cd25667ffb9544e6608ce0151cb0"
WINDOWS = (60,300,900)


@dataclass(frozen=True)
class HARRelease:
    effective: date
    latest_training_session: date
    training_sessions: int
    training_observations: int
    horizon_s: int
    archive_sha256: str
    intercept: float
    beta: tuple
    mean: tuple
    sd: tuple


def load_har_releases(path):
    content=Path(path).read_bytes()
    if sha256(content.replace(b"\r\n",b"\n")).hexdigest()!=HAR_SHA:
        raise ValueError("HAR parameter archive differs from frozen source")
    from io import BytesIO
    f=pd.read_csv(BytesIO(content),float_precision="round_trip")
    records=[]
    for r in f.loc[f.model.eq("HAR-RV 5s")&f.horizon.isin((60,300))].itertuples(index=False):
        effective,latest=date.fromisoformat(r.refit_date),date.fromisoformat(r.latest_training_session)
        b,m,s=(tuple(float(getattr(r,f"{k}{w}")) for w in WINDOWS) for k in ("beta","mean","sd"))
        if (r.status!="fitted" or latest>=effective or r.training_sessions<40
                or r.training_observations<=0 or not all(isfinite(x) for x in (r.intercept,*b,*m,*s))
                or min(s)<=0):
            raise ValueError("Unsupported HAR release")
        records.append(HARRelease(effective,latest,int(r.training_sessions),int(r.training_observations),
                                  int(r.horizon),sha256(content).hexdigest(),float(r.intercept),b,m,s))
    if len(records)!=18 or len({(r.effective,r.horizon_s) for r in records})!=18:
        raise ValueError("Original HAR release population mismatch")
    return tuple(records)


class SeasonalEWMA:
    def __init__(self, step, half):
        self.step=step
        self.rho=2.**(-step/half)
        self.q=1.
        self.count=0

    def update(self,u2):
        if u2 is None:
            self.q,self.count=1.,0
        else:
            self.q=(1-self.rho)*u2+self.rho*self.q
            self.count+=1

    @property
    def level(self):
        return self.q if self.count*self.step>=300 else None


@dataclass(frozen=True)
class VariationForecast:
    session: date
    origin_ms: int
    horizon_s: int
    age_limit_s: int
    model: str
    status: str
    expected_rv: float | None
    profile: object
    release: HARRelease | None = None

    native_price = "midpoint"
    target = "future_1s_realized_variation"
    point_units = "price_points_squared"

    @property
    def expiry_ms(self):
        return self.origin_ms+1000*self.horizon_s


class MidpointVariation:
    def __init__(self, clock, profile, age_limit_s, releases):
        if clock.session!=profile.session:
            raise ValueError("Exact session-specific profile required")
        self.clock,self.profile,self.age_limit_s,self.releases=clock,profile,age_limit_s,tuple(releases)
        self.one=NativeReturns(clock,step_s=1,age_limit_s=age_limit_s,native_price="midpoint")
        self.five=NativeReturns(clock,step_s=5,age_limit_s=age_limit_s,native_price="midpoint")
        self.h60=SeasonalEWMA(1,60)
        self.h300=SeasonalEWMA(5,300)
        self.u5=deque(maxlen=180)

    def update(self, step_s, sample):
        if step_s not in (1,5):
            raise ValueError("Unsupported midpoint variance cadence")
        r=(self.one if step_s==1 else self.five).update(sample)
        elapsed=(sample.cutoff_ms-self.clock.context_ms)//1000
        u2=None if r is None else (r/sqrt(self.profile.midpoint_variance(elapsed,step_s)))**2
        (self.h60 if step_s==1 else self.h300).update(u2)
        if step_s==5:
            self.u5.append(u2)

    def har_features(self):
        out=[]
        for w in WINDOWS:
            n=w//5
            values=tuple(self.u5)[-n:]
            out.append(None if len(values)!=n or any(x is None for x in values)
                       else log((sum(values)+1)/(n+1)))
        return tuple(out)

    def issue(self, origin_ms, horizon_s):
        if horizon_s not in (30,60,300) or not scheduled_origin(self.clock,origin_ms,15,horizon_s):
            raise ValueError("Outside original scheduled midpoint RV target")
        if not all(x.samples and x.samples[-1].cutoff_ms==origin_ms for x in (self.one,self.five)):
            raise ValueError("All native grids must reach the scheduled cutoff")
        a=self.profile.midpoint_clock((origin_ms-self.clock.context_ms)//1000,horizon_s)
        result=[]
        def emit(model,value,release=None,status=None):
            if value is not None and (not isfinite(value) or value<0):
                raise ValueError("Invalid expected realized variation")
            result.append(VariationForecast(self.clock.session,origin_ms,horizon_s,self.age_limit_s,model,
                status or ("ready" if value is not None else "state_unavailable"),value,self.profile,release))
        emit("Seasonal",a)
        past=self.one.rv(300)
        elapsed=(origin_ms-self.clock.context_ms)//1000
        past_a=sum(self.profile.midpoint_variance(j,1) for j in range(elapsed-299,elapsed+1))
        emit("Past-level persistence",None if past is None or past<=0 else a*past/past_a)
        emit("EWMA 1s H60",None if self.h60.level is None else a*self.h60.level)
        emit("EWMA 5s H300",None if self.h300.level is None else a*self.h300.level)
        if horizon_s in (60,300):
            r=max((r for r in self.releases if r.horizon_s==horizon_s and r.effective<=self.clock.session),
                  key=lambda r:r.effective,default=None)
            x=self.har_features()
            if r is None:
                emit("HAR-RV 5s",None,status="release_unavailable")
            elif any(v is None for v in x):
                emit("HAR-RV 5s",None,r)
            else:
                eta=r.intercept+sum(b*(v-m)/s for b,v,m,s in zip(r.beta,x,r.mean,r.sd))
                emit("HAR-RV 5s",a*exp(eta),r)
        return tuple(result)