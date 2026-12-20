"""Strict-before bid paths and completed-contact matched OHLC labels."""
from dataclasses import dataclass
from collections import deque
import numpy as np
from .boundary_probability import observed_candle_prefix,competing_boundary_events
from .adaptive_path_release import DISTANCES

class MinuteEvidence:
    """Compare each admitted native bar against its raw [open,completion) once."""
    def __init__(self,tape):
        self.tape=tape
        self.rows=deque(maxlen=32)
    def observe(self,bar):
        q=self.tape.window(bar.open_ms,bar.completion_ms,include_end=False)
        x=[v.bid for v in q]
        matched=bool(x and (x[0],max(x),min(x),x[-1])==(bar.open,bar.high,bar.low,bar.close))
        self.rows.append((bar,matched))
    def window(self,origin,end):
        rows=tuple((b,m) for b,m in self.rows if origin<=b.open_ms<end)
        if tuple(b.open_ms for b,_ in rows)!=tuple(range(origin,end,60000)):
            return ()
        return rows
    def close(self,t):
        return next((b.close for b,_ in self.rows if b.completion_ms==t),None)

@dataclass(frozen=True)
class BidWindow:
    end_ms: int
    status: str
    terminal: float | None
    bars: tuple
    raw: tuple

def bid_window(tape,minutes,origin,end,age,*,contact=False,price=None):
    rows=minutes.window(origin,end)
    if not rows:
        return BidWindow(end,"MISSING_MINUTES",None,(),())
    bars=tuple(b for b,_ in rows)
    terminal=bars[-1].close
    initial=tape.last(origin,strict=contact)
    q=tape.window(origin,end,include_start=contact,include_end=False)
    cap=age*1000
    complete=bool(initial is not None and q and origin-initial.timestamp_ms<=cap
        and end-q[-1].timestamp_ms<=cap and all(b.timestamp_ms-a.timestamp_ms<=cap
                     for a,b in zip((initial,*q),q)))
    matched=all(m for _,m in rows)
    if contact:
        earlier=minutes.window(origin-60000,origin)
        matched=matched and bool(earlier and earlier[0][1] and initial is not None and initial.bid==price)
    if not (complete and matched):
        return BidWindow(end,"GAP_AND_OHLC" if not complete and not matched else
                         "GAP_OR_NO_QUOTE" if not complete else "OHLC_MISMATCH",terminal,bars,())
    if q[-1].bid!=terminal:
        raise ValueError("Matched native bid endpoint differs from completed close")
    return BidWindow(end,"RESOLVED",terminal,bars,q)

def first_crossing(q,lo,hi):
    """Half-open event search already sliced by its caller; a tie is ambiguous."""
    for i,x in enumerate(q):
        if x.bid<=lo or x.bid>=hi:
            t=x.timestamp_ms
            # Earlier observations in this same group were inside both barriers.
            g=[]
            for v in q[i:]:
                if v.timestamp_ms!=t: break
                g.append(v.bid)
            a=any(p>=hi for p in g); b=any(p<=lo for p in g)
            return ("ambiguous" if a and b else "upper" if a else "lower"),t
    return "none",None

@dataclass(frozen=True)
class BarrierObservation:
    distance: float
    cause: str
    event_ms: int | None
    lower_reach: bool
    upper_reach: bool
    zone: int

@dataclass(frozen=True)
class PathSlice:
    horizon_s: int
    status: str
    terminal: float | None
    normalized_terminal: float | None
    barriers: tuple

def path_slice(tape,minutes,o,h):
    w=bid_window(tape,minutes,o.origin_ms,o.origin_ms+h*1000,o.age_limit_s)
    if w.status!="RESOLVED":
        return PathSlice(h,w.status,w.terminal,None,())
    s=o.native_bid; a=o.base_m1
    x=[q.bid for q in w.raw]
    minimum,maximum=min(x),max(x)
    events=[]
    for d in (DISTANCES if h in (60,900) else ()):
        lo,hi=s-d*a,s+d*a
        cause,time=first_crossing(w.raw,lo,hi)
        events.append(BarrierObservation(d,cause,time,minimum<=lo,maximum>=hi,
                          0 if w.terminal<=lo else 2 if w.terminal>=hi else 1))
    return PathSlice(h,w.status,w.terminal,(w.terminal-s)/a,tuple(events))

@dataclass(frozen=True)
class ContactObservation:
    horizon_s: int
    status: str
    terminal: float | None
    ordered_recross_ms: int | None = None
    coarse_recross_ms: int | None = None
    ordered_competition: str | None = None
    ordered_competition_ms: int | None = None
    coarse_competition: str | None = None
    coarse_competition_ms: int | None = None
    joint_category: str | None = None

def contact_from_window(w,c,h):
    if w.status!="RESOLVED":
        return ContactObservation(h,w.status,w.terminal)
    r=co=None; raw=coarse=None; rt=ct=None; joint=None
    if c.initial:
        side=c.initial*c.direction
        r=next((x.timestamp_ms for x in w.raw if side*(x.bid-c.level)<0),None)
        co=next((b.completion_ms for b in w.bars if side*(b.close-c.level)<0),None)
        penetration=side*(w.terminal-c.level)<0
        if penetration and r is None:
            raise ValueError("Terminal penetration without raw recross")
        joint="terminal_penetration" if penetration else "recross_without_terminal_penetration" if r is not None else "no_recross"
    if c.pair_eligible:
        raw,rt=first_crossing(w.raw,c.lower,c.upper)
        values=np.asarray([[b.open,b.high,b.low,b.close] for b in w.bars])[None,:,:]
        ans=competing_boundary_events(values,observed_candle_prefix(values),
                         np.array([c.price]),np.array([c.lower]),np.array([c.upper]))[0]
        names={"neither":"none","ambiguous":"ambiguous",
               "lower_first":"contacted" if c.price>c.level else "neighbour",
               "upper_first":"neighbour" if c.price>c.level else "contacted"}
        coarse=names[ans]
        raw={"none":"none","ambiguous":"ambiguous",
             "lower":"contacted" if c.price>c.level else "neighbour",
             "upper":"neighbour" if c.price>c.level else "contacted"}[raw]
        ct=next((b.completion_ms for b in w.bars if b.low<=c.lower or b.high>=c.upper),None)
    return ContactObservation(h,w.status,w.terminal,r,co,raw,rt,coarse,ct,joint)