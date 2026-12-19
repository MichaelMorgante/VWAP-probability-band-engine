"""Maturity-only label registry, separate from immutable origin forecasts."""
from dataclasses import dataclass
from heapq import heappop,heappush
from .adaptive_tape import quote_groups
from .adaptive_raw_competing import NativeFirstEvent
from .adaptive_execution_labels import ExecutionAttempt,TimestampGroup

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

class OutcomeBook:
    """One pending item per original target, not per model alternative."""
    def __init__(self,tape):
        self.tape=tape
        self.pending={}
        self.deadlines=[]
        self.serial=0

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
            return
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
        raise ValueError("Unknown outcome target")