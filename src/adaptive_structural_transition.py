"""Original all-minute structural log-variance-change forecasts, not RV means."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from math import isfinite, log
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_clock import SessionClock
from .adaptive_distribution import build_session_state
from .adaptive_geometry import StructuralPublication

ARCHIVE="artifacts/model_releases/structural_transition_2025.json"
CALENDAR_SHA="b7cdb6bb459a7d384000d943eecce4d8f9ddfc1af114d082027670bb4abbe595"
M1_SHA="95618e3e598378ee47d4e214f3f5dfdab1c8e3923452757575edc9abef7b1f86"
DYNAMICS=("vol_level","log_scale","age","vol_ratio")
STRUCTURE=DYNAMICS+("expansion20","log_width_scale","log_reference_weight")
COMMON=STRUCTURE+("activity","surprise")
MODELS={"Volatility dynamics":DYNAMICS,"Volatility + structure":STRUCTURE}
HORIZONS=(15,30)
MINUTE=pd.Timedelta(minutes=1)


@dataclass(frozen=True)
class TransitionProfile:
    session: date
    latest_training_session: date
    training_sessions: int
    variance: tuple
    activity: tuple

    def __post_init__(self):
        if (not self.latest_training_session<self.session or self.training_sessions<20
                or len(self.variance)!=20 or len(self.activity)!=20
                or not all(isfinite(v) and v>0 for v in (*self.variance,*self.activity))):
            raise ValueError("Invalid structural transition profile")


@dataclass(frozen=True)
class TransitionFit:
    session: date
    latest_training_session: date
    training_sessions: int
    training_observations: int
    horizon_minutes: int
    model: str
    centre: tuple
    spread: tuple
    beta: tuple
    intercept: float

    def __post_init__(self):
        n=len(MODELS[self.model])
        if (not self.latest_training_session<self.session or self.training_sessions<40
                or self.training_observations<1 or self.horizon_minutes not in HORIZONS
                or not len(self.centre)==len(self.spread)==len(self.beta)==n
                or not all(isfinite(v) for v in (*self.centre,*self.spread,*self.beta,self.intercept))
                or min(self.spread)<=0):
            raise ValueError("Invalid structural transition fit")

    def predict(self,x):
        return self.intercept+float(np.dot((np.asarray(x)-self.centre)/self.spread,self.beta))


@dataclass(frozen=True)
class TransitionRelease:
    profile: TransitionProfile
    fits: tuple
    archive_sha256: str


def load_transition_releases(path):
    raw=Path(path).read_bytes()
    a=json.loads(raw)
    dates=a["calendar"]
    if (a["schema"]!="structural-transition-v1" or a["source_sha256"]!=M1_SHA
            or sha256("\n".join(dates).encode()).hexdigest()!=CALENDAR_SHA
            or len(dates)!=246):
        raise ValueError("Original canonical M1 calibration identity differs")
    ds=tuple(date.fromisoformat(x) for x in dates)
    rows=a["sessions"]
    if [r["session"] for r in rows]!=dates[20:]:
        raise ValueError("Original profile calendar differs")
    out={}
    digest=sha256(raw).hexdigest()
    for i,r in enumerate(rows,20):
        d=ds[i]; latest=ds[i-1]
        if r["latest_profile_session"]!=latest.isoformat() or r["profile_sessions"]!=i:
            raise ValueError("Profile chronology differs")
        p=TransitionProfile(d,latest,i,tuple(r["variance"]),tuple(r["activity"]))
        fits=[]
        for x in r["fits"]:
            f=TransitionFit(d,date.fromisoformat(x["latest_training_session"]),x["training_sessions"],
                         x["training_observations"],x["horizon_minutes"],x["model"],
                         tuple(x["centre"]),tuple(x["spread"]),tuple(x["beta"]),x["intercept"])
            if f.latest_training_session!=latest or f.training_sessions!=i-20:
                raise ValueError("Original fit chronology differs")
            fits.append(f)
        expected=set() if i<60 else {(h,m) for h in HORIZONS for m in MODELS}
        if len(fits)!=len(expected) or {(f.horizon_minutes,f.model) for f in fits}!=expected:
            raise ValueError("Incomplete transition fit calendar")
        out[d]=TransitionRelease(p,tuple(fits),digest)
    return out


def transition_panel(frame,profile):
    """Shared causal batch/prefix feature calculation on post-anchor minutes.

    The 246-session profile is not the 244-session tick-study profile.
    Required frame columns: close, width, reference_weight, tick_volume.
    """
    ix=frame.index
    clock=SessionClock(profile.session)
    expected=pd.date_range(pd.Timestamp(clock.anchor_ms+60000,unit="ms",tz="UTC"),
                           periods=len(ix),freq="min")
    if not ix.equals(expected) or not 1<=len(ix)<=300:
        raise ValueError("Complete post-anchor availability prefix required")
    var=np.repeat(profile.variance,15)
    level=float(var[1:].mean())
    seasonal=pd.Series(var/level,index=pd.date_range(ix[0]-MINUTE,periods=300,freq="min"))
    prices=frame.close.copy()
    prices.index=ix-MINUTE
    base=build_session_state(prices,seasonal,horizons=(1,),lookback=20).base_scale_1
    r=frame.close.diff()
    u2=r.pow(2)/seasonal.iloc[:len(ix)].to_numpy()
    q={h:u2.ewm(halflife=h,adjust=False,min_periods=30).mean().where(u2.notna()) for h in (5,30)}
    z=pd.DataFrame(index=ix)
    z["vol_level"]=np.log((q[30]/level).where(q[30]>0))
    z["log_scale"]=np.log(base.where(base>0))
    z["age"]=np.arange(len(ix))/60.
    z["vol_ratio"]=np.log((q[5]/q[30]).where(q[5]>0))
    z["expansion20"]=np.log(frame.width/frame.width.shift(20))
    z["log_width_scale"]=np.log(frame.width/base.where(base>0))
    z["log_reference_weight"]=np.log(frame.reference_weight.where(frame.reference_weight>0))
    z["activity"]=np.log(frame.tick_volume.where(frame.tick_volume>0)/
                         np.repeat(profile.activity,15)[:len(ix)])
    z["surprise"]=r.abs()/base.shift().where(base.shift()>0)
    z["past_variance"]=np.sqrt(r.pow(2).rolling(20).mean()).pow(2)
    return z.replace([np.inf,-np.inf],np.nan)


@dataclass(frozen=True)
class TransitionForecast:
    session: date
    origin_ms: int
    horizon_minutes: int
    model: str
    status: str
    predicted_log_change: float | None
    past_variance: float | None
    release: TransitionRelease | None

    target="log_future_mean_bid_variance_over_trailing_20m_mean_variance"
    native_price="bid"
    point_units="dimensionless"

    @property
    def expiry_ms(self):
        return self.origin_ms+60000*self.horizon_minutes

    @property
    def predicted_log_future_mean_variance(self):
        if self.predicted_log_change is None or not self.past_variance or self.past_variance<=0:
            return None
        return log(self.past_variance)+self.predicted_log_change


class StructuralTransitionState:
    """Consume shared RMS15 publications; own only distinct target-profile features."""
    def __init__(self,clock,release):
        if release is not None and release.profile.session!=clock.session:
            raise ValueError("Exact session transition release required")
        self.clock,self.release=clock,release
        self.rows=[]
        self.next_ms=clock.context_ms+60000

    def update(self,bar,publication,cumulative_weight):
        t=bar.completion_ms
        if (not isinstance(publication,StructuralPublication) or publication.model!="RMS15"
                or publication.session!=self.clock.session or publication.publication_ms!=t
                or t!=self.next_ms or publication.close!=bar.close or cumulative_weight<=0):
            raise ValueError("Current shared RMS15/bar required")
        self.next_ms+=60000
        if publication.post_anchor:
            self.rows.append((bar.close,publication.width,max(bar.tick_volume,1.)/cumulative_weight,
                              bar.tick_volume))

    def issue(self,t):
        if self.next_ms!=t+60000 or not self.rows:
            raise ValueError("Current completed minute required")
        hs=tuple(h for h in HORIZONS if self.clock.at(9,30)<=t<=self.clock.at(14,0)-h*60000)
        if not hs:
            return ()
        release=self.release
        z=None
        if release is not None and release.fits:
            ix=pd.date_range(pd.Timestamp(self.clock.anchor_ms+60000,unit="ms",tz="UTC"),
                             periods=len(self.rows),freq="min")
            frame=pd.DataFrame(self.rows,index=ix,columns=("close","width","reference_weight","tick_volume"))
            z=transition_panel(frame,release.profile).iloc[-1]
        fits={} if release is None else {(f.horizon_minutes,f.model):f for f in release.fits}
        result=[]
        for h in hs:
            for model,cols in MODELS.items():
                f=fits.get((h,model))
                status="release_unavailable" if f is None else "state_unavailable"
                pred=past=None
                if z is not None and isfinite(z.past_variance):
                    past=float(z.past_variance)
                if f is not None and np.isfinite(z[list(COMMON)]).all():
                    pred=f.predict(z[list(cols)].to_numpy(float))
                    if not isfinite(pred):
                        raise ValueError("Nonfinite released transition prediction")
                    status="ready"
                result.append(TransitionForecast(self.clock.session,t,h,model,status,pred,past,release))
        return tuple(result)