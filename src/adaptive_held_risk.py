"""As-of diagnostic entry and held landmark inference; never submit orders."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from math import isfinite,log,log1p,sqrt
from bisect import bisect_right
import numpy as np
from .adaptive_clock import SessionClock
from .adaptive_contacts import BoundaryGeometry,RawBoundaryContact,END_MS
from .adaptive_execution_labels import TimestampGroup
from .adaptive_executable_risk import SCENARIOS
from .adaptive_held_release import GPRICE,SPRICE,GGEOM,SGEOM,CATEGORIES,GHOST_TIMING_SHA
from .adaptive_scheduled_release import RELEASE_DATES


@dataclass(frozen=True)
class HeldPriceContext:
    session: object
    origin_ms: int
    native_price: str
    age_limit_s: int
    quote: object
    segment: int | None
    scale: float | None
    values: tuple | None

    def __post_init__(self):
        if self.native_price not in ("bid","midpoint") or self.age_limit_s not in (2,5):
            raise ValueError("Invalid held native price convention")
        if self.values is not None:
            n=len(GPRICE if self.native_price=="midpoint" else SPRICE)-1
            if (len(self.values)!=n or not all(isfinite(x) for x in self.values)
                    or self.quote is None or self.segment is None or self.scale is None
                    or not isfinite(self.scale) or self.scale<=0
                    or not 0<=self.origin_ms-self.quote.timestamp_ms<=1000*self.age_limit_s):
                raise ValueError("Invalid held price context")

    @property
    def ready(self):
        return self.values is not None

    @property
    def distance_ready(self):
        return self.ready and self.scale>=self.quote.ask-self.quote.bid


def held_price_context(history,quotes,t):
    """Original intrasecond gprice/eprice on the shared inclusive 1s history.

    quotes must contain the bounded complete source-ordered prefix through t,
    including the previous quote at/before t-300s even if slightly older.
    Do not resample or estimate another 1s grid here.
    """
    if history.step_s!=1 or history.strict_before or not history.samples:
        raise ValueError("Inclusive native 1s history required")
    clock=history.clock
    k=clock.context_ms+((t-clock.context_ms)//1000)*1000
    sample=history.samples[-1]
    if sample.cutoff_ms!=k or t<clock.context_ms+7200000 or t>clock.context_ms+END_MS:
        raise ValueError("Wrong completed one-second cutoff or landmark clock")
    q=tuple(quotes)
    if any(b.timestamp_ms<a.timestamp_ms or b.sequence<=a.sequence for a,b in zip(q,q[1:])) or (
            q and q[-1].timestamp_ms>t):
        raise ValueError("Complete chronological quote prefix required")
    stamp=[v.timestamp_ms for v in q]
    cap=history.age_limit_s*1000
    native=history.native_price
    pval=lambda v:v.bid if native=="bid" else v.midpoint
    last=q[-1] if q else None
    empty=HeldPriceContext(clock.session,t,native,history.age_limit_s,last,None,None,None)
    if (last is None or not sample.valid or t-last.timestamp_ms>cap
            or len(history.samples)<301):
        return empty
    # Verify shared-grid last quote against this raw prefix at the floor cutoff.
    j=bisect_right(stamp,k)-1
    if j<0 or q[j]!=sample.quote:
        raise ValueError("Raw prefix and native 1s sample disagree")
    if any(b-a>cap for a,b in zip(stamp[j:],stamp[j+1:])):
        return empty
    p=pval(last)
    spread=last.ask-last.bid
    base={"log_spread":log1p(spread),"clock":(t-clock.context_ms-7200000)/(END_MS-7200000)}
    base["clock2"]=base["clock"]**2
    for sec in ((5,15,60,300) if native=="midpoint" else (5,60,300)):
        cutoff=t-sec*1000
        i=bisect_right(stamp,cutoff)-1
        if i<0 or cutoff-stamp[i]>cap or any(b-a>cap for a,b in zip(stamp[i:],stamp[i+1:])):
            return empty
        base[f"ret{sec}"]=p-pval(q[i])
    samples=tuple(history.samples)
    periods=(60,300) if native=="midpoint" else (300,)
    scale=None; energy=None
    for sec in periods:
        tail=history.tail_returns(sec)
        if tail is None:
            return empty
        rv=float(np.square(tail).sum())
        v=[history.price(s) for s in samples[-sec-1:]]
        if any(x is None for x in v):
            return empty
        path=sum(abs(x) for x in tail)+abs(p-v[-1])
        efficiency=(p-v[0])/path if path>0 else 0.
        width=log1p(max(p,max(v))-min(p,min(v)))
        activity=log1p(len(q)-bisect_right(stamp,t-sec*1000))
        if native=="midpoint":
            base.update({f"log_range{sec}":width,f"eff{sec}":efficiency,f"log_activity{sec}":activity})
            if sec==60:
                scale=sqrt(rv); energy=rv
            else:
                base["log_rv300"]=log1p(sqrt(rv))
        else:
            base.update(log_range=width,efficiency=efficiency,log_activity=activity)
            scale=sqrt(rv); energy=rv
    if scale is None or scale<=0:
        return empty
    sec=60 if native=="midpoint" else 300
    # Previous energy window independently checks its own support, not the
    # entire 2-window chain: the current period was already verified above.
    rr=tuple(history.returns)
    old=rr[-2*sec:-sec] if len(rr)>=2*sec else ()
    prior=float(np.square(old).sum()) if len(old)==sec and all(x is not None for x in old) else 0.
    ratio=energy/prior if prior>0 else None
    if ratio is not None and not isfinite(ratio):
        ratio=None
    base.update(log_scale=log(scale),log_energy_ratio=log1p(ratio) if ratio is not None else 0.,
                energy_ratio_available=float(ratio is not None))
    names=GPRICE[:-1] if native=="midpoint" else SPRICE[:-1]
    values=tuple(base[x] for x in names)
    if not all(isfinite(x) for x in values):
        return empty
    return HeldPriceContext(clock.session,t,native,history.age_limit_s,last,sample.segment,scale,values)


@dataclass(frozen=True)
class HeldOrigin:
    """Frozen original timing-study raw cohort origin.

    common_ready and prior_occupation must come from that study's full
    seven-level strict-prior history gate, not ordinary raw contact readiness.
    """
    track: str
    price: HeldPriceContext
    geometry: BoundaryGeometry
    level_index: int
    approach: int
    prior_occupation: float
    common_ready: bool
    candidate_id: str | None = None

    def __post_init__(self):
        if (self.track not in ("ghost","structural") or self.approach not in (-1,1)
                or not 0<=self.level_index<=6 or self.geometry.session!=self.price.session
                or self.geometry.publication_ms>=self.price.origin_ms
                or self.price.native_price!=("midpoint" if self.track=="ghost" else "bid")
                or self.geometry.system not in (("Local Gaussian","Local empirical") if self.track=="ghost" else ("Structural",))
                or (self.track=="ghost" and (self.geometry.segment!=self.price.segment or
                     self.geometry.age_limit_s!=self.price.age_limit_s))):
            raise ValueError("Incompatible original held contact origin")

    @property
    def session(self): return self.price.session

    @property
    def origin_ms(self): return self.price.origin_ms

    @property
    def expiry_ms(self): return self.origin_ms+(60000 if self.track=="ghost" else 300000)

    @property
    def ready(self):
        clock=SessionClock(self.session)
        shape=self.geometry.release
        effective=max((d for d in RELEASE_DATES if d<=self.session),default=None)
        shape_ready=(self.track=="structural" or
                     (shape is not None and shape.archive_sha256==GHOST_TIMING_SHA
                      and shape.effective==effective and shape.latest_training_session<shape.effective
                      and self.geometry.system=="Local empirical"))
        return ((self.session.year==2025 or (self.session.year>=2027 and self.candidate_id is not None))
                and self.common_ready and shape_ready and self.price.distance_ready and self.geometry.ready
                and isfinite(self.prior_occupation) and 0<=self.prior_occupation<=1
                and self.price.quote.timestamp_ms==self.origin_ms
                and self.expiry_ms+5000<=clock.context_ms+END_MS)

    @property
    def p0(self):
        q=self.price.quote
        return q.midpoint if self.track=="ghost" else q.bid

    @property
    def b0(self):
        return (*self.geometry.levels,self.geometry.reference)[self.level_index]


def held_origin_from_contact(contact,context,*,candidate_id=None):
    """Only a timing-history enabled raw detector can arm this cohort."""
    if not isinstance(contact,RawBoundaryContact) or (
            contact.session!=context.session or contact.origin_ms!=context.origin_ms
            or contact.native_price!=context.native_price
            or contact.age_limit_s!=context.age_limit_s or context.quote is None
            or context.quote.sequence!=contact.sequence
            or (context.quote.bid if context.native_price=="bid" else context.quote.midpoint)!=contact.price):
        raise ValueError("Contact and complete native context disagree")
    if not context.ready:
        return None
    if contact.segment!=context.segment:
        raise ValueError("Contact and native context segments disagree")
    track="ghost" if contact.native_price=="midpoint" else "structural"
    occ=contact.prior_occupation
    return HeldOrigin(track,context,contact.geometry,contact.level_index,contact.approach,
                      float("nan") if occ is None else occ,
                      bool(contact.timing_geometry_ready and occ is not None),candidate_id)


@dataclass(frozen=True)
class HeldRiskSnapshot:
    origin: HeldOrigin
    side: str
    scenario: object
    as_of_ms: int
    status: str
    entry_ms: int | None
    entry_price: float | None
    event_ms: int | None
    native_price_change: float
    path_up: float
    path_down: float
    last_quote: object
    segment: int | None


class HeldRiskState:
    """Original hypothetical immediate fill; frozen barriers from entry ± scale.

    Entry uses worst quote in first admissible complete timestamp group. The
    fill group itself cannot trigger target/stop. Trigger uses observed exit-side
    quote extrema, NOT a theoretical target payoff or delayed exit fill.
    """
    def __init__(self,origin,side,scenario):
        if not origin.ready or side not in ("long","short") or scenario not in SCENARIOS:
            raise ValueError("Only original ready raw cohort origins")
        self.origin,self.side,self.scenario=origin,side,scenario
        self.cap=1000*origin.price.age_limit_s
        self.last=origin.price.quote
        self.watermark=origin.origin_ms
        self.segment=origin.price.segment
        self.entry_ms=self.entry_price=self.event_ms=None
        self.status="PENDING"
        self.up=self.down=0.

    def observe_group(self,quotes):
        q=tuple(quotes)
        g=TimestampGroup.from_quotes(q)
        t=g.timestamp_ms
        if not self.watermark<t<=self.origin.expiry_ms or q[0].sequence<=self.last.sequence:
            raise ValueError("Late, split or outside held-event window")
        gap=t-self.last.timestamp_ms>self.cap
        if gap:
            self.segment+=1
        self.last=q[-1]; self.watermark=t
        if self.status not in ("PENDING","AT_RISK"):
            return
        if gap:
            self.status="NO_FILL" if self.entry_ms is None else "CENSORED"
            return
        ps=[x.midpoint if self.origin.track=="ghost" else x.bid for x in q]
        self.up=max(self.up,max(ps)-self.origin.p0)
        self.down=max(self.down,self.origin.p0-min(ps))
        if self.entry_ms is None:
            if t>min(self.origin.origin_ms+self.cap,self.origin.expiry_ms-1):
                self.status="NO_FILL"
            elif t>=self.origin.origin_ms+self.scenario.first_delay_ms:
                slip=self.scenario.slippage_per_leg
                self.entry_ms=t
                self.entry_price=g.ask_max+slip if self.side=="long" else g.bid_min-slip
                self.status="AT_RISK"
            return
        e=self.entry_price; d=self.origin.price.scale
        if self.side=="long":
            target,stop=g.bid_max-e>=d,g.bid_min-e<=-d
        else:
            target,stop=e-g.ask_min>=d,e-g.ask_max<=-d
        if target or stop:
            self.status="AMBIGUOUS" if target and stop else "TARGET" if target else "STOP"
            self.event_ms=t

    def advance(self,t):
        """Requires a complete feed watermark through the exact decision clock."""
        if not self.watermark<=t<=self.origin.expiry_ms:
            raise ValueError("Invalid landmark watermark")
        self.watermark=t
        if self.status=="PENDING" and t>=self.origin.origin_ms+self.cap:
            self.status="NO_FILL"
        elif self.status=="AT_RISK":
            if t-self.last.timestamp_ms>self.cap:
                self.status="CENSORED"
            elif t==self.origin.expiry_ms:
                self.status="NEITHER"
        p=self.last.midpoint if self.origin.track=="ghost" else self.last.bid
        return HeldRiskSnapshot(self.origin,self.side,self.scenario,t,self.status,
                    self.entry_ms,self.entry_price,self.event_ms,p-self.origin.p0,
                    self.up,self.down,self.last,self.segment)


@dataclass(frozen=True)
class HeldForecast:
    risk: HeldRiskSnapshot
    model: str
    release: object
    status: str
    probabilities: tuple | None

    categories=CATEGORIES
    target="remaining_original_fixed_expiry_held_event"
    risk_set="original_raw_common_ready_filled_surviving_identified_training"

    @property
    def expiry_ms(self): return self.risk.origin.expiry_ms


def issue_held(risk,current,geometry,releases):
    """Landmark forecast; current shared native price/geometry, no later labels."""
    o=risk.origin; t=risk.as_of_ms; delay=t-o.origin_ms
    clock=SessionClock(o.session)
    landmark=(delay in (5000,15000) if o.track=="ghost" else
              t==clock.context_ms+((o.origin_ms-clock.context_ms)//60000+1)*60000)
    if not landmark or t>=o.expiry_ms:
        raise ValueError("Not the original held landmark")
    if (current.session!=o.session or current.origin_ms!=t or current.native_price!=o.price.native_price
            or current.age_limit_s!=o.price.age_limit_s or current.quote!=risk.last_quote):
        raise ValueError("Mismatched held current native clock")
    ready=bool(risk.status=="AT_RISK" and o.ready and current.ready
               and current.segment==risk.segment==o.price.segment
               and geometry is not None and geometry.ready and geometry.session==o.session
               and geometry.system==o.geometry.system and geometry.release==o.geometry.release
               and (geometry.publication_ms==t if o.track=="structural" else
                    0<=t-geometry.publication_ms<5000 and geometry.segment==current.segment
                    and geometry.age_limit_s==current.age_limit_s))
    r=max((r for r in releases if r.track==o.track and r.side==risk.side
           and r.scenario==risk.scenario.name and r.delay_ms==(delay if o.track=="ghost" else None)
           and release_allowed(o.session,releases)
           and (o.session.year==2025 or getattr(releases,"candidate_id",None)==o.candidate_id)
           and r.effective<=o.session),
          key=lambda r:r.effective,default=None)
    status="not_at_risk" if risk.status!="AT_RISK" else "state_unavailable" if not ready else "release_unavailable" if r is None else "ready"
    values={}
    if ready:
        p=o.p0+risk.native_price_change
        b=(*geometry.levels,geometry.reference)[o.level_index]
        w=o.geometry.width
        origin_gap=(o.p0-o.b0)/w
        own=GPRICE if o.track=="ghost" else SPRICE
        values=dict(zip(own,(*o.price.values,o.approach)))
        c=dict(zip(own[:-1],current.values))
        values.update(elapsed_s=delay/1000,remaining_s=(o.expiry_ms-t)/1000,
            delta_p=risk.native_price_change,path_up=risk.path_up,path_down=risk.path_down,
            current_log_scale=c["log_scale"],current_log_spread=c["log_spread"],
            origin_gap=origin_gap,current_gap=(p-b)/geometry.width,
            centre_move=(geometry.reference-o.geometry.reference)/w,
            relative_progress=((p-b)-(o.p0-o.b0))/w,prior_occupation=o.prior_occupation)
        if o.track=="ghost":
            values.update(current_eff60=c["eff60"],log_D_move=log(geometry.width/w),
                          boundary_move=(b-o.b0)/w)
        else:
            values.update(current_eff300=c["efficiency"],dispersion_move=(geometry.width-w)/w)
        values.update({f"level_{i}":float(i==o.level_index) for i in range(7)})
        if not all(isfinite(values[k]) for k in (GGEOM if o.track=="ghost" else SGEOM)):
            status="state_unavailable"
    # Structural retained price context only; geometry fit stays an archived control.
    names=("Pooled","Price","Geometry") if o.track=="ghost" else ("Pooled","Price")
    out=[]
    for name in names:
        p=None
        if status=="ready":
            fit=r.model(name)
            p=fit.probabilities(tuple(values[k] for k in fit.features))
        out.append(HeldForecast(risk,name,r,status,p))
    return tuple(out)