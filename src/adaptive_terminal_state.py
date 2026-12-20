"""Scheduled completed-M1 bid feature state and earlier-released Fine scales."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_distribution import build_session_state
from .adaptive_features import NativeReturns, scheduled_origin
from .market_state_response import local_variances

FINE_ARCHIVE = "artifacts/research_tables/dynamic_distribution/terminal_bridge_releases.csv"
FINE_SHA = "b8970ff3b7b499f2fd86fbe42195fc32efdd9388efcb7cde9ceba0a114021e63"
FIT_ID = "06f05a182f3a2238da06386b574be5b86cda98482751592cd7194587cc72a138"
MODELS = {"C-SC":1, "Minute direct":2, "Fine direct":3, "RV minute":2, "RV fine":3}


def positive(x):
    return x is not None and isfinite(x) and x>0


def finite_or_none(x):
    return float(x) if isfinite(x) else None


@dataclass(frozen=True)
class MinuteVariationForecast:
    session: date
    origin_ms: int
    model: str
    expected_rv: float | None
    profile: object
    horizon_s: int=900

    target="future_bid_close_M1_realized_variation"
    native_price="bid"
    point_units="price_points_squared"

    @property
    def status(self):
        return "ready" if self.expected_rv is not None else "state_unavailable"

    @property
    def expiry_ms(self):
        return self.origin_ms+1000*self.horizon_s


class MinutePredictiveState:
    """Reuse the exact inherited seasonal/adjusted-EWMA implementation."""
    def __init__(self, clock, profile):
        if profile.session!=clock.session:
            raise ValueError("Exact session-specific profile required")
        self.clock,self.profile=clock,profile
        self.seasonal=profile.bid_profile(clock)
        self.next_open=clock.context_ms
        self.closes={}
        self.post=[]
        self._cached_state=None

    def update(self, bar, *, as_of_ms):
        if (bar.open_ms!=self.next_open or bar.completion_ms!=as_of_ms
                or as_of_ms>self.clock.at(14,0)):
            raise ValueError("Missing/repeated minute or invalid availability clock")
        self.closes[as_of_ms]=bar.close
        if bar.open_ms>=self.clock.anchor_ms:
            self.post.append(bar.close)
        self.next_open+=60000
        self._cached_state=None

    def state(self, origin_ms):
        if self.next_open!=origin_ms or not self.post:
            raise ValueError("Only current completed minute is available")
        if self._cached_state is None:
            prices=pd.Series(self.post,index=self.seasonal.index[:len(self.post)],dtype=float)
            self._cached_state=build_session_state(prices,self.seasonal,horizons=(1,15),lookback=20)
        return self._cached_state.copy(deep=True)

    def variation(self, origin_ms):
        """Original M15 native bid-close RV candidates and persistence."""
        if not scheduled_origin(self.clock,origin_ms,900,900):
            raise ValueError("Outside original spaced minute RV domain")
        x=self.state(origin_ms)
        p=self.seasonal
        level=float(np.repeat(self.profile.bid60,15)[1:].mean())
        x["seasonal_variance"]=p.iloc[:len(x)].to_numpy()
        i=len(x)-1
        clock=float(p.iloc[i+1:i+16].sum())
        assert i+16<=len(p)
        q=local_variances(x).iloc[-1]["q_15"]
        base=x.iloc[-1]["base_scale_15"]
        past=float(x.close.diff().pow(2).iloc[-15:].sum()) if i>=15 else np.nan
        past_clock=float(p.iloc[i-14:i+1].sum()) if i>=15 else np.nan
        values=(level*clock,base**2,q*clock,past/past_clock*clock)
        return tuple(MinuteVariationForecast(self.clock.session,origin_ms,name,
            float(v) if positive(v) else None,self.profile) for name,v in zip(
            ("Seasonal historical","Inherited base scale","Local H15","Past-level persistence"),values))


@dataclass(frozen=True)
class BidOriginFeatures:
    session: date
    origin_ms: int
    age_limit_s: int
    native_bid: float
    base_m1: float | None
    base_m15: float | None
    naive_m15: float | None
    past60: float
    past5: float | None
    path_ready: bool
    fine_ready: bool
    profile: object

    native_price="bid"
    point_units="price_points"
    publication_clock="completed_M1"


def bid_origin_features(minute, strict, origin_ms, *, closed_origin_group):
    """Call only after the complete equal-timestamp origin group is known.

    Strict past bid is independent of the exact-origin group. That group
    participates only in the original path conflict check; no future label.
    """
    if (strict.clock.session!=minute.clock.session or strict.native_price!="bid"
            or not strict.strict_before or strict.step_s!=5
            or not scheduled_origin(minute.clock,origin_ms,60,900)):
        raise ValueError("Incompatible scheduled bid origin")
    if not strict.samples or strict.samples[-1].cutoff_ms!=origin_ms:
        raise ValueError("Current strict-before cutoff required")
    group=tuple(closed_origin_group)
    if any(q.timestamp_ms!=origin_ms for q in group) or any(
            b.sequence<=a.sequence for a,b in zip(group,group[1:])):
        raise ValueError("Origin group must preserve exact timestamp and source sequence")
    state=minute.state(origin_ms).iloc[-1]
    s=float(state.close)
    a,b,n=(finite_or_none(state[k]) for k in ("base_scale_1","base_scale_15","naive_scale_15"))
    last=strict.samples[-1]
    if group and last.quote is not None and group[0].sequence<=last.quote.sequence:
        raise ValueError("Origin group precedes the prior quote")
    path=bool(positive(a) and last.valid and last.quote.bid==s
              and not any(q.bid<=s-.5*a or q.bid>=s+.5*a for q in group))
    times=range(origin_ms-900000,origin_ms+1,60000)
    c=np.asarray([minute.closes[t] for t in times],float)
    past60=float(np.square(np.diff(c)).sum())
    past5=None
    samples=tuple(strict.samples)[-181:]
    if (len(samples)==181 and all(x.valid and x.segment==samples[0].segment for x in samples)):
        bp=np.asarray([x.quote.bid for x in samples])
        if np.array_equal(bp[::12],c):
            past5=float(np.square(np.diff(bp)).sum())
    fine=bool(positive(b) and positive(n) and positive(past60) and positive(past5))
    return BidOriginFeatures(minute.clock.session,origin_ms,strict.age_limit_s,s,a,b,n,
                             past60,past5,path,fine,minute.profile)


@dataclass(frozen=True)
class FineRelease:
    effective: date
    latest_training_session: date
    training_paths: int
    training_sessions: int
    fit_identity: str
    archive_sha256: str
    df: float
    model: str
    alpha: float
    beta: tuple
    centre: tuple
    lo: tuple
    hi: tuple
    rv_transfer: float


def load_fine_releases(path):
    content=Path(path).read_bytes()
    if sha256(content.replace(b"\r\n",b"\n")).hexdigest()!=FINE_SHA:
        raise ValueError("Fine release archive differs from frozen source")
    from io import BytesIO
    f=pd.read_csv(BytesIO(content),float_precision="round_trip")
    records=[]
    for r in f.itertuples(index=False):
        d,latest=date.fromisoformat(r.release),date.fromisoformat(r.latest_session)
        names=("naive","minute","fine")
        k=MODELS[r.model]
        beta=tuple(float(getattr(r,"beta_"+name)) for name in names[:k])
        center,lo,hi=(tuple(float(getattr(r,name+"_"+suffix)) for name in names)
                      for suffix in ("center","lo","hi"))
        if (latest>=d or r.training_sessions<40 or r.training_paths<5000
                or r.fit_identity!=FIT_ID or r.df<=2 or not positive(r.rv_transfer)
                or not all(isfinite(v) for v in (r.df,r.alpha,*beta,*center,*lo,*hi))
                or not all(a<b for a,b in zip(lo,hi))):
            raise ValueError("Malformed Fine release")
        records.append(FineRelease(d,latest,int(r.training_paths),int(r.training_sessions),FIT_ID,
            sha256(content).hexdigest(),float(r.df),r.model,float(r.alpha),beta,center,lo,hi,float(r.rv_transfer)))
    if len(records)!=45 or len({(r.effective,r.model) for r in records})!=45:
        raise ValueError("Original Fine release population mismatch")
    return tuple(records)


@dataclass(frozen=True)
class ReleasedVariance:
    origin: BidOriginFeatures
    model: str
    status: str
    variance: float | None
    release: FineRelease | None
    target: str
    horizon_s: int=900


def fine_variances(origin, releases):
    """No fit, no outcome argument; original common prior-grid support."""
    latest=max((r.effective for r in releases if r.effective<=origin.session),default=None)
    current={r.model:r for r in releases if r.effective==latest}
    out=[]
    for name in (*MODELS,"Fine RV transfer"):
        r=current.get("RV fine" if name=="Fine RV transfer" else name)
        v=None
        status="release_unavailable" if r is None else "state_unavailable"
        if r is not None and origin.fine_ready:
            raw=(log(origin.naive_m15),log(origin.past60/origin.base_m15**2),log(origin.past5/origin.past60))
            x=tuple(min(max(a-b,lo),hi) for a,b,lo,hi in zip(raw,r.centre,r.lo,r.hi))
            v=origin.base_m15**2*exp(r.alpha+sum(a*b for a,b in zip(r.beta,x)))
            if name=="Fine RV transfer":
                v*=r.rv_transfer
            if not positive(v):
                raise ValueError("Invalid released variance")
            status="ready"
        out.append(ReleasedVariance(origin,name,status,v,r,
            "future_bid_5s_realized_variation" if name in ("RV minute","RV fine") else "bid_terminal_second_moment"))
    return tuple(out)