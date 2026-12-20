"""Observed nearest-boundary labels on the original quote/publication timeline."""
from dataclasses import dataclass
from collections import deque
import numpy as np

@dataclass(frozen=True)
class ReachObservation:
    expiry_ms: int
    status: str
    normalized_extrema: tuple | None = None   # min, max, terminal
    terminal_zone: int | None = None
    fixed: tuple | None = None
    moving: tuple | None = None
    fixed_ms: tuple | None = None
    moving_ms: tuple | None = None
    attribution: tuple | None = None           # none, raw, publication, tied


class ReachPublications:
    """Only retain canonical published geometry; no estimator reconstruction."""
    def __init__(self):
        self.rows={}
    def append(self,g):
        rows=self.rows.setdefault(g.system,deque())
        if rows and g.publication_ms<=rows[-1].publication_ms:
            raise ValueError("Duplicate or late reach geometry")
        rows.append(g)
        cutoff=g.publication_ms-960000
        while len(rows)>1 and rows[1].publication_ms<cutoff:
            rows.popleft()
    def window(self,system,start,end):
        return tuple(g for g in self.rows.get(system,()) if start<g.publication_ms<=end)


def observed_reach(tape,publications,o,horizon):
    end=o.origin_ms+1000*horizon
    empty=ReachObservation(end,"CENSORED")
    q0=tape.last(o.origin_ms)
    if not o.ready or q0 is None or o.origin_ms-q0.timestamp_ms>o.age_limit_s*1000:
        return empty
    raw=tape.window(o.origin_ms,end,include_start=False)
    q=(q0,*raw)
    times=np.asarray([r.timestamp_ms for r in q],dtype=np.int64)
    if end-times[-1]>o.age_limit_s*1000 or np.any(np.diff(times)>o.age_limit_s*1000):
        return empty
    prices=np.asarray([r.bid if o.native_price=="bid" else r.midpoint for r in q])
    pub=(o.geometry,*publications.window(o.system,o.origin_ms,end))
    if any(not g.ready or (g.segment is not None and g.segment!=o.geometry.segment) for g in pub):
        return empty
    pt=np.asarray([g.publication_ms for g in pub],dtype=np.int64)
    bounds=np.asarray([g.levels for g in pub])
    # Start at the scheduled origin, AFTER all its observations. Future raw
    # rows see previously visible geometry; future publications see the last
    # inclusive raw observation, including any entire tied group.
    rt=times[1:]; gt=pt[1:]
    if len(gt):
        qi=np.searchsorted(times,gt,side="right")-1
        if np.any(gt-times[qi]>o.age_limit_s*1000):
            return empty
    else:
        qi=np.empty(0,dtype=int)
    ri=np.searchsorted(pt,rt,side="left")-1
    if np.any(ri<0):
        raise ValueError("Missing prior reach geometry")
    both_t=np.r_[rt,gt]; kind=np.r_[np.zeros(len(rt),int),np.ones(len(gt),int)]
    idx=np.lexsort((np.arange(len(both_t)),kind,both_t))
    p=np.r_[prices[1:],prices[qi]][idx]
    b=np.vstack((bounds[ri],bounds[1:]))[idx]
    tied=np.zeros(len(q),bool)
    tied[0]=len(tape.window(q0.timestamp_ms,q0.timestamp_ms))>1
    if len(q)>1:
        equal=times[1:]==times[:-1]
        tied[1:]|=equal; tied[:-1]|=equal
    amb=np.r_[tied[1:],tied[qi]][idx]
    clocks=both_t[idx]; kinds=kind[idx]
    prior=np.r_[tied[0],amb[:-1]] if len(amb) else np.empty(0,bool)
    fixed=[];moving=[];fm=[];mm=[];attr=[]
    for level,d in zip(o.nearest,(-1,1)):
        f=np.flatnonzero(d*(prices-o.geometry.levels[level])>=0)
        m=np.flatnonzero(d*(p-b[:,level])>=0)
        fixed.append(bool(len(f))); moving.append(bool(len(m)))
        fm.append(int(times[f[0]]) if len(f) else None)
        if len(m):
            k=m[0]; mm.append(int(clocks[k]))
            attr.append("tied" if amb[k] or prior[k] else "raw" if kinds[k]==0 else "publication")
        else:
            mm.append(None); attr.append("none")
    x=(prices-o.price)/o.scale
    return ReachObservation(end,"RESOLVED",(float(x.min()),float(x.max()),float(x[-1])),
                int(np.sum(prices[-1]>bounds[0])),tuple(fixed),tuple(moving),tuple(fm),tuple(mm),tuple(attr))