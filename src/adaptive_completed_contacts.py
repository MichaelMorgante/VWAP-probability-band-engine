"""Completed-M1 interactions on original bid geometry, not raw ghost contacts."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import isfinite,sqrt
from pathlib import Path
import numpy as np
import pandas as pd
from .adaptive_distribution import build_session_state
from .adaptive_geometry import StructuralState
from .adaptive_terminal_state import MinutePredictiveState

SYSTEMS=("Structural VWAP","Descriptive occupancy")
NAMES=("Lower red","Lower orange","Lower green","Upper green","Upper orange","Upper red")
QUANTILES=(.005,.05,.15,.85,.95,.995)
SCALE_ARCHIVE="artifacts/research_tables/stochastic_boundary/completed_contact_scale_releases.csv"
SCALE_SHA="7953605d5dbc6bd964938cc3979deece7552337b15ae42f5163c540c573b3122"


@dataclass(frozen=True)
class ContactScaleRelease:
    session: date
    latest_training_session: date
    training_sessions: int
    training_observations: int
    correction: float
    archive_sha256: str


def load_contact_scales(path):
    raw=Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=SCALE_SHA:
        raise ValueError("Frozen contact scale table differs")
    f=pd.read_csv(BytesIO(raw),float_precision="round_trip")
    result={}
    for r in f.itertuples(index=False):
        d,l=date.fromisoformat(r.session_date),date.fromisoformat(r.latest)
        if (d in result or l>=d or r.sessions<40 or r.n<=0 or r.ss<=0
                or not np.isclose(r.correction,sqrt(r.ss/r.n),rtol=0,atol=1e-12)):
            raise ValueError("Invalid earlier-only contact scale")
        result[d]=ContactScaleRelease(d,l,int(r.sessions),int(r.n),float(r.correction),SCALE_SHA)
    return result


class EpisodeArm:
    """Original directional separation rule, reset on ineligibility or touch."""
    def __init__(self):
        self.direction=0

    def update(self,direction,eligible,contact,separated):
        if not eligible:
            self.direction=0
            return False
        if self.direction!=direction:
            self.direction=0
        if contact:
            start=self.direction==direction
            self.direction=0
            return start
        if separated:
            self.direction=direction
        return False


@dataclass(frozen=True)
class CompletedContact:
    session: date
    system: str
    boundary: str
    contact_ms: int
    origin_ms: int
    direction: int
    initial: int
    price: float
    level: float
    lower: float | None
    upper: float | None
    scale: float
    pair_eligible: bool
    scale_release: ContactScaleRelease
    profile: object

    native_price="bid"
    point_units="price_points"


class CompletedContactState:
    """Own M1 episode state. Share the existing structural/minute estimators.

    Call before updating either shared estimator with the current contact bar.
    The runner then updates both at its completion, even when no contact issues.
    """
    def __init__(self,clock,structural,minute,correction):
        if (not isinstance(structural,StructuralState) or structural.model!="RMS15"
                or not isinstance(minute,MinutePredictiveState)
                or structural.clock!=clock or minute.clock!=clock
                or (correction is not None and correction.session!=clock.session)):
            raise ValueError("Incompatible prior M1 state or correction")
        self.clock,self.structural,self.minute=clock,structural,minute
        self.correction=correction
        self.next_open=clock.context_ms
        self.arms=[[EpisodeArm() for _ in NAMES] for _ in SYSTEMS]

    def observe(self,bar,*,as_of_ms):
        if (bar.open_ms!=self.next_open or self.structural.next_open_ms!=bar.open_ms
                or self.minute.next_open!=bar.open_ms or as_of_ms!=bar.completion_ms
                or as_of_ms>self.clock.at(14,0)):
            raise ValueError("Observe current completed contact bar BEFORE shared estimator updates")
        self.next_open+=60000
        if bar.open_ms<self.clock.at(9,30) or self.correction is None:
            return ()
        solid=self.structural.last
        prior=self.minute.state(bar.open_ms).iloc[-1]
        idx=self.minute.seasonal.index[:len(self.minute.post)]
        prices=pd.Series(self.minute.post,index=idx,dtype=float)
        occ=build_session_state(prices,None,horizons=(1,),lookback=20)
        residual=occ.residual.rolling(20,min_periods=20)
        ghost=tuple(float(occ.reference.iloc[-1]+residual.quantile(q,interpolation="linear").iloc[-1])
                    for q in QUANTILES)
        bands=(solid.levels,ghost)
        prev=solid.close
        scale=float(prior.base_scale_1)*self.correction.correction
        ready=(all(isfinite(v) for v in (*bands[0],*bands[1],prev,scale,prior.naive_scale_1))
               and scale>0 and prior.naive_scale_1>0)
        out=[]
        for k,(system,levels) in enumerate(zip(SYSTEMS,bands)):
            for j,(name,b) in enumerate(zip(NAMES,levels)):
                d=int(b>prev)-int(b<prev) if ready else 0
                eligible=ready and d!=0
                extreme=bar.high if d>0 else bar.low
                contact=eligible and d*(extreme-b)>=0
                separated=eligible and not contact and d*(b-extreme)>=.25*scale
                if not self.arms[k][j].update(d,eligible,contact,separated):
                    continue
                price=bar.close
                initial=int(d*(price-b)>0)-int(d*(price-b)<0)
                lo=b if price>b else max((v for v in levels if v<b),default=None)
                hi=b if price<b else min((v for v in levels if v>b),default=None)
                pair=lo is not None and hi is not None and lo<price<hi
                out.append(CompletedContact(self.clock.session,system,name,bar.open_ms,as_of_ms,
                           d,initial,price,b,lo,hi,scale,pair,self.correction,self.minute.profile))
        return tuple(out)