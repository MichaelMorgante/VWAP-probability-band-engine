"""Sequential native raw contacts; publications never constitute price contacts."""
from dataclasses import dataclass
from math import isfinite
from .adaptive_geometry import StructuralPublication, LocalPublication
from .adaptive_occupancy import occupancy_at, GAUSSIAN

SYSTEMS = ("Structural", "Local Gaussian", "Local empirical")
REARM_MS = 30_000
END_MS = 23_340_000


@dataclass(frozen=True)
class BoundaryGeometry:
    session: object
    publication_ms: int
    system: str
    reference: float | None
    width: float | None
    levels: tuple | None
    segment: int | None
    release: object = None
    age_limit_s: int | None = None

    @property
    def ready(self):
        return (self.levels is not None and len(self.levels)==6
                and self.reference is not None and self.width is not None
                and all(isfinite(x) for x in (self.reference,self.width,*self.levels))
                and self.width>0 and tuple(sorted(self.levels))==self.levels
                and self.levels[0]<self.levels[-1])


def structural_geometry(p):
    if not isinstance(p,StructuralPublication) or p.model!="RMS15":
        raise ValueError("Original RMS15 necessary")
    return BoundaryGeometry(p.session,p.publication_ms,SYSTEMS[0],p.reference,p.width,p.levels,None)


def local_geometry(p, system, releases=()):
    if not isinstance(p,LocalPublication) or p.model!="m60_H60_5s" or system not in SYSTEMS[1:]:
        raise ValueError("Original local geometry necessary")
    release=None
    levels=None
    if p.ready:
        if system==SYSTEMS[1]:
            levels=tuple(p.centre+p.width*x for x in GAUSSIAN)
        else:
            o=occupancy_at(p,releases)
            if o.status=="empirical_descriptive":
                levels,release=o.levels,o.release
    return BoundaryGeometry(p.session,p.publication_ms,system,p.centre,p.width,
                            levels,p.segment,release,p.age_limit_s)


@dataclass(frozen=True)
class RawBoundaryContact:
    session: object
    origin_ms: int
    sequence: int
    geometry: BoundaryGeometry
    level_index: int
    approach: int
    price: float
    prior_price: float
    spread: float
    age_limit_s: int
    segment: int

    @property
    def level(self):
        return self.geometry.levels[self.level_index]

    @property
    def native_price(self):
        return "bid" if self.geometry.system==SYSTEMS[0] else "midpoint"


class RawContactState:
    """Call complete timestamp groups, then any coincident geometry publication."""
    def __init__(self, clock, system, age_limit_s=5):
        if system not in SYSTEMS or age_limit_s not in (2,5):
            raise ValueError("Unsupported contact population")
        self.clock,self.system,self.age_limit_s=clock,system,age_limit_s
        self.geometry=self.quote=None
        self.time=clock.context_ms-1
        self.segment=self.run=0
        self.ambiguous=False
        self.previous=None
        self.accepted=[None]*6

    @property
    def native_price(self):
        return "bid" if self.system==SYSTEMS[0] else "midpoint"

    def ready_at(self,t):
        g,q=self.geometry,self.quote
        return bool(g and q and g.ready and g.publication_ms<=t
                    and 0<=t-q.timestamp_ms<=self.age_limit_s*1000
                    and (g.segment is None or g.segment==self.segment))

    def _price(self):
        return self.quote.bid if self.native_price=="bid" else self.quote.midpoint

    def _step(self,t,raw):
        g,q=self.geometry,self.quote
        ready=self.ready_at(t)
        price=self._price() if q else None
        signs=tuple(int(price>b)-int(price<b) for b in g.levels) if ready else None
        prev=self.previous
        continuous=bool(ready and prev and prev[0] is not None and prev[1]==self.segment)
        if not continuous:
            self.run+=1
        out=[]
        if raw and continuous and not (self.ambiguous or prev[2]) and t>=self.clock.at(9,30):
            for j,(old,new) in enumerate(zip(prev[0],signs)):
                if old==0 or new==old:
                    continue
                previous=self.accepted[j]
                if previous is not None and previous[0]==self.run and t-previous[1]<REARM_MS:
                    continue
                self.accepted[j]=(self.run,t)
                out.append(RawBoundaryContact(self.clock.session,t,q.sequence,g,j,-old,
                           price,prev[3],q.ask-q.bid,self.age_limit_s,self.segment))
        self.previous=(signs,self.segment,self.ambiguous,price)
        self.time=t
        return tuple(out)

    def observe_group(self,group):
        group=tuple(group)
        if not group:
            raise ValueError("Empty timestamp group")
        t=group[0].timestamp_ms
        cadence=60000 if self.system==SYSTEMS[0] else 5000
        if self.geometry and t>self.geometry.publication_ms+cadence:
            raise ValueError("Publish due geometry before processing later quotes")
        if not self.time<t<=self.clock.context_ms+END_MS or any(q.timestamp_ms!=t for q in group):
            raise ValueError("Late, split or out-of-domain group")
        if any(b.sequence<=a.sequence for a,b in zip(group,group[1:])) or (
                self.quote and group[0].sequence<=self.quote.sequence):
            raise ValueError("Source sequence must increase")
        if self.quote is None or t-self.quote.timestamp_ms>1000*self.age_limit_s:
            self.segment+=1
        self.ambiguous=len(group)>1
        out=[]
        for q in group:
            self.quote=q
            out.extend(self._step(t,True))
        return tuple(out)

    def publish(self,g):
        t=g.publication_ms
        cadence=60000 if self.system==SYSTEMS[0] else 5000
        if (g.system!=self.system or g.session!=self.clock.session
                or t<self.time or t>self.clock.context_ms+END_MS
                or (t-self.clock.context_ms)%cadence
                or (self.geometry and t-self.geometry.publication_ms!=cadence)
                or (self.system!=SYSTEMS[0] and g.age_limit_s!=self.age_limit_s)):
            raise ValueError("Invalid geometry publication")
        self.geometry=g
        self._step(t,False)