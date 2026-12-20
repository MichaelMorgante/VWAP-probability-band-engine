"""Maturity-only label registry, separate from immutable origin forecasts."""
from dataclasses import dataclass
from heapq import heappop,heappush
from .adaptive_tape import quote_groups
from .adaptive_raw_competing import NativeFirstEvent
from .adaptive_execution_labels import ExecutionAttempt,TimestampGroup
from .adaptive_reach_observation import ReachPublications,observed_reach
from .adaptive_bid_observation import MinuteEvidence,bid_window,path_slice,contact_from_window,ContactObservation
from .adaptive_clock import SessionClock
from math import log
import numpy as np

@dataclass(frozen=True)
class FirstEventLabel:
    status: str
    event_ms: int | None
    expiry_ms: int
    complete: bool

    @property
    def identified(self):
        return self.status in ("NONE","POSITIVE","NEGATIVE")

@dataclass(frozen=True)
class OutcomeRecord:
    key: tuple
    maturity_ms: int
    forecasts: tuple
    label: object
    matched: bool

def first_event(tape,origin,last,price,approach,distance,horizon,age,native):
    """Inclusive expiry; a supported early identified hit survives later gaps."""
    expiry=origin+horizon*1000
    q=tape.window(origin,expiry,include_start=False)
    state=NativeFirstEvent(origin_ms=origin,last_quote_ms=last.timestamp_ms,
         price=price,approach=approach,distance=distance,horizon_s=horizon,
         age_limit_s=age,native_price=native)
    previous=last.timestamp_ms
    complete=True
    for g in quote_groups(q):
        stamp=g[0].timestamp_ms
        complete=complete and stamp-previous<=age*1000
        previous=stamp
        if state.result is None:
            state.observe_group(g)
    result=state.advance(expiry)
    complete=complete and expiry-previous<=age*1000
    return FirstEventLabel(result.status,result.event_ms,expiry,complete)

@dataclass(frozen=True)
class VariationObservation:
    expiry_ms: int
    status: str
    terminal_price: float | None
    realized_variation: float | None
    log_variance_change: float | None = None


class OutcomeBook:
    """One pending item per original target, not per model alternative."""
    def __init__(self,tape,mid_history=None):
        self.tape=tape
        self.pending={}
        self.deadlines=[]
        self.serial=0
        self.mid_history=mid_history
        self.minutes=MinuteEvidence(tape)
        self.publications=ReachPublications()

    def observe_native(self,bar,geometries):
        if bar is not None:
            self.minutes.observe(bar)
        for g in geometries:
            self.publications.append(g)

    @property
    def next_due(self):
        return self.deadlines[0][0] if self.deadlines else None

    def add(self,key,maturity,kind,forecasts,payload):
        if key in self.pending or maturity<=self.tape.watermark:
            raise ValueError("Duplicate or nonfuture label registration")
        self.pending[key]=(kind,tuple(forecasts),payload)
        self.serial+=1
        heappush(self.deadlines,(maturity,self.serial,key))

    def register(self,bundle):
        if bundle is None:
            return ()
        t=bundle.origin_ms
        for native in ("bid","midpoint"):
            fs=tuple(f for f in bundle.scheduled if f.status=="ready"
                     and f.origin.price_context.native_price==native)
            if fs:
                c=fs[0].origin.price_context
                key=("scheduled",bundle.session,bundle.age_limit_s,native,t)
                self.add(key,fs[0].expiry_ms,"scheduled",fs,(c,self.tape.last(t)))
        groups={}
        for f in bundle.raw_competing:
            if f.status=="ready":
                c=f.contact
                key=("raw",bundle.session,bundle.age_limit_s,c.geometry.system,c.origin_ms,c.sequence,c.level_index,c.approach)
                groups.setdefault(key,[]).append(f)
        for key,fs in groups.items():
            c=fs[0].contact
            self.add(key,max(f.expiry_ms for f in fs),"raw",fs,(c,self.tape.last(t)))
        for f in bundle.executable:
            if f.ready:
                self.add(("execution",*f.key),f.maturity_ms,"execution",(f,),f)
        self.register_reach(bundle)
        self.register_variation(bundle)
        self.register_bid(bundle)
        return self.register_contacts(bundle)

    def register_reach(self,b):
        groups={}
        for f in b.reach:
            if f.origin.ready:
                groups.setdefault(f.origin.system,[]).append(f)
        for system,fs in groups.items():
            key=("reach",b.session,b.age_limit_s,b.origin_ms,system)
            self.add(key,max(f.expiry_ms for f in fs),"reach",fs,fs[0].origin)

    def register_variation(self,b):
        for h in (30,60,300):
            fs=tuple(f for f in (*b.midpoint_terminal,*b.midpoint_variation)
                     if f.horizon_s==h and f.status=="ready")
            if fs:
                self.add(("midpoint",b.session,b.age_limit_s,b.origin_ms,h),b.origin_ms+1000*h,
                         "midpoint",fs,h)
        fs=tuple(f for f in b.minute_variation if f.status=="ready")
        if fs:
            self.add(("minute_rv",b.session,b.age_limit_s,b.origin_ms),b.origin_ms+900000,
                     "minute_rv",fs,900)
        for h in (15,30):
            fs=tuple(f for f in b.structural_transition if f.horizon_minutes==h and f.status=="ready")
            if fs:
                self.add(("transition",b.session,b.age_limit_s,b.origin_ms,h),b.origin_ms+h*60000,
                         "transition",fs,h*60)

    def register_bid(self,b):
        v=b.bid_terminal
        if v is None: return
        if v.path.ready:
            fs=(v.path,v.m1,v.m5,v.path_m15)
            if v.standalone_m15.route=="Empirical fallback":
                fs=(*fs,v.standalone_m15)
            self.add(("bid_path",b.session,b.age_limit_s,b.origin_ms),v.path.expiry_ms,
                     "bid_path",fs,v.path.origin)
        fine=tuple(f for f in v.fine_alternatives if f.ready)
        if v.standalone_m15.ready and v.standalone_m15.route=="Fine direct":
            fine=(*fine,v.standalone_m15)
        if fine:
            self.add(("bid_close",b.session,b.age_limit_s,b.origin_ms),b.origin_ms+900000,
                     "bid_close",fine,900)

    def register_contacts(self,b):
        groups={}
        for f in b.completed:
            if f.status=="ready":
                groups.setdefault((f.contact.system,f.contact.boundary),[]).append(f)
        for f in b.contact_terminal:
            if f.joint_status=="ready" or f.fine_status=="ready":
                groups.setdefault((f.contact.system,f.contact.boundary),[]).append(f)
        immediate=[]
        end=SessionClock(b.session).at(14,0)
        for (system,boundary),fs in groups.items():
            c=fs[0].contact
            k=("completed",b.session,b.age_limit_s,c.origin_ms,system,boundary)
            maturity=min(end,c.origin_ms+900000)
            if maturity==c.origin_ms:
                for h in (60,900):
                    group=tuple(f for f in fs if f.horizon_s==h)
                    if group:
                        immediate.append(OutcomeRecord((*k,h),maturity,group,
                                         ContactObservation(h,"OUT_OF_SESSION",None),False))
            else:
                self.add(k,maturity,"completed",fs,(c,b.age_limit_s))
        return tuple(immediate)

    def due(self,t):
        if self.next_due is not None and self.next_due<t:
            raise ValueError("Skipped outcome maturity")
        rows=[]
        while self.next_due==t:
            _,_,key=heappop(self.deadlines)
            kind,fs,payload=self.pending.pop(key)
            rows.extend(self.resolve(key,t,kind,fs,payload))
        return tuple(rows)

    def resolve(self,key,t,kind,fs,payload):
        if kind=="scheduled":
            c,q=payload
            y=first_event(self.tape,fs[0].origin.origin_ms,q,c.price,1,c.target_distance,
                          c.horizon_s,c.age_limit_s,c.native_price)
            return (OutcomeRecord(key,t,fs,y,y.identified),)
        if kind=="raw":
            c,q=payload
            distance=25. if c.native_price=="bid" else 10.
            rows=[(f,first_event(self.tape,c.origin_ms,q,c.price,c.approach,distance,
                    f.horizon_s,c.age_limit_s,c.native_price)) for f in fs]
            longest=max(rows,key=lambda x:x[0].horizon_s)[1]
            return tuple(OutcomeRecord((*key,f.horizon_s),t,(f,),y,longest.identified and y.identified)
                         for f,y in rows)
        if kind=="execution":
            f=payload
            state=ExecutionAttempt(f)
            for g in quote_groups(self.tape.window(f.context.origin_ms,t,include_start=False)):
                state.observe(TimestampGroup.from_quotes(g))
            y=state.advance(t)
            return (OutcomeRecord(key,t,fs,y,y.status=="RESOLVED"),)
        if kind=="reach":
            rows=[(f,observed_reach(self.tape,self.publications,payload,f.horizon_s)) for f in fs]
            matched=all(y.status=="RESOLVED" for _,y in rows)
            return tuple(OutcomeRecord((*key,f.horizon_s),t,(f,),y,matched) for f,y in rows)
        if kind=="bid_path":
            y=tuple(path_slice(self.tape,self.minutes,payload,h) for h in (60,300,900))
            return (OutcomeRecord(key,t,fs,y,all(v.status=="RESOLVED" for v in y)),)
        if kind=="completed":
            c,age=payload
            labels={}
            for h in (60,900):
                end=c.origin_ms+h*1000
                if end>t:
                    labels[h]=ContactObservation(h,"OUT_OF_SESSION",None)
                else:
                    labels[h]=contact_from_window(bid_window(self.tape,self.minutes,c.origin_ms,
                                  end,age,contact=True,price=c.price),c,h)
            return tuple(OutcomeRecord((*key,h),t,tuple(f for f in fs if f.horizon_s==h),y,
                          labels[900].status=="RESOLVED" and y.status=="RESOLVED")
                         for h,y in labels.items() if any(f.horizon_s==h for f in fs))
        if kind=="midpoint":
            h=payload
            history=self.mid_history
            if history is None or not history.samples or history.samples[-1].cutoff_ms!=t:
                raise ValueError("Maturity requires current shared 1s midpoint history")
            rr=history.tail_returns(h)
            y=VariationObservation(t,"RESOLVED" if rr is not None else "CENSORED",
                 history.price(history.samples[-1]) if rr is not None else None,
                 float(np.square(rr).sum()) if rr is not None else None)
            return (OutcomeRecord(key,t,fs,y,rr is not None),)
        if kind in ("minute_rv","transition","bid_close"):
            h=payload; o=t-1000*h
            start=self.minutes.close(o); bars=self.minutes.window(o,t)
            if start is None or not bars:
                return (OutcomeRecord(key,t,fs,VariationObservation(t,"MISSING_MINUTES",None,None),False),)
            prices=np.asarray([start,*[b.close for b,_ in bars]])
            terminal=float(prices[-1]); rv=float(np.square(np.diff(prices)).sum())
            change=None; status="RESOLVED"
            if kind=="transition":
                prior=fs[0].past_variance
                if rv<=0 or prior is None or prior<=0:
                    status="UNDEFINED_LOG_TARGET"
                else:
                    change=log((rv/(h/60))/prior)
            y=VariationObservation(t,status,terminal,rv if kind!="bid_close" else None,change)
            return (OutcomeRecord(key,t,fs,y,status=="RESOLVED"),)
        raise ValueError("Unknown outcome target")