"""Canonical native states, complete event ordering and origin-time publications."""
from dataclasses import dataclass
from .adaptive_clock import PreviousQuoteGrid,SessionClock
from .adaptive_event_clock import SessionEventClock
from .adaptive_geometry import StructuralState,LocalState,LOCAL_MODELS
from .adaptive_occupancy import occupancy_at
from .adaptive_features import NativeReturns,GeometryContext
from .adaptive_variation import MidpointVariation
from .adaptive_terminal_state import MinutePredictiveState
from .adaptive_structural_transition import StructuralTransitionState
from .adaptive_contacts import SYSTEMS,RawContactState,structural_geometry,local_geometry
from .adaptive_completed_contacts import CompletedContactState
from .adaptive_economic_context import CommonOriginGeometry

PRIMARY_LOCAL="m60_H60_5s"


@dataclass(frozen=True)
class NativeUpdate:
    session: object
    timestamp_ms: int
    quote_group: tuple
    structural: tuple
    local: tuple
    occupancy: object | None
    raw_contacts: tuple
    completed_contacts: tuple
    forecasts: object | None = None


class AdaptiveCoordinator:
    """One owner per session and age-support configuration.

    No broker dependency. Only feed-confirmed watermarks are accepted.
    A component error poisons the session; restart from complete context.
    """
    def __init__(self,calibration,*,age_limit_s=5):
        if age_limit_s not in (2,5):
            raise ValueError("Original age convention required")
        self.calibration=calibration
        self.clock=SessionClock(calibration.session)
        self.age_limit_s=age_limit_s
        self.events=SessionEventClock(self.clock)
        self.failed=False
        self.grids={s:PreviousQuoteGrid(self.clock,step_s=s,age_limit_s=age_limit_s) for s in (1,3,5)}
        self.strict=PreviousQuoteGrid(self.clock,step_s=5,age_limit_s=age_limit_s,strict_before=True)
        self.strict_bid=NativeReturns(self.clock,step_s=5,age_limit_s=age_limit_s,
                                      native_price="bid",strict_before=True)
        self.bid=NativeReturns(self.clock,step_s=1,age_limit_s=age_limit_s,native_price="bid")
        self.variation=None if calibration.profile is None else MidpointVariation(
            self.clock,calibration.profile,age_limit_s,calibration.har)
        self.mid=self.variation.one if self.variation is not None else NativeReturns(
            self.clock,step_s=1,age_limit_s=age_limit_s,native_price="midpoint")
        self.solid={f"RMS{h}":StructuralState(self.clock,half_life=h) for h in (5,15,30)}
        self.local={m:LocalState(self.clock,model=m) for m in LOCAL_MODELS}
        self.local_by_step={s:tuple(m for m,(_,_,step) in LOCAL_MODELS.items() if step==s)
                            for s in (1,3,5)}
        self.context={m:GeometryContext(m) for m in (*self.solid,*self.local)}
        self.raw={s:RawContactState(self.clock,s,age_limit_s) for s in SYSTEMS}
        self.common=CommonOriginGeometry(self.clock,age_limit_s,calibration.economic_shapes)
        self.minute=None if calibration.profile is None else MinutePredictiveState(self.clock,calibration.profile)
        self.completed=None if self.minute is None else CompletedContactState(
            self.clock,self.solid["RMS15"],self.minute,calibration.contact_scale)
        self.transition=StructuralTransitionState(self.clock,calibration.structural_transition)
        self.latest_local={}
        self.latest_occupancy=None

    def advance(self,through_ms,*,quotes=(),bars=()):
        if self.failed:
            raise RuntimeError("Session failed: reconstruct from exact causal context")
        events=self.events.admit(through_ms,quotes=quotes,bars=bars)
        out=[]
        try:
            for e in events:
                p=self._apply(e)
                if p is not None:
                    out.append(p)
        except Exception:
            self.failed=True
            raise
        return tuple(out)

    def _apply(self,e):
        t=e.timestamp_ms
        contacts=[]
        completed=()
        local=[]
        solid=[]
        occ=None
        if e.strict_five:
            # Strict-before cutoff excludes the entire coincident quote group.
            self.strict_bid.update(self.strict.publish(t))
        if e.quotes and t<=self.events.native_end:
            # Native raw events see only previously visible geometry.
            for s in self.raw.values():
                contacts.extend(s.observe_group(e.quotes))
            for q in e.quotes:
                for g in (*self.grids.values(),self.strict):
                    g.observe(q)
        for s in e.inclusive_steps:
            sample=self.grids[s].publish(t)
            if s==1:
                self.bid.update(sample)
                if self.variation is None:
                    self.mid.update(sample)
            if self.variation is not None and s in (1,5):
                self.variation.update(s,sample)
            for m in self.local_by_step[s]:
                p=self.local[m].update(sample)
                self.context[m].update(p)
                self.latest_local[m]=p
                local.append(p)
                if m==PRIMARY_LOCAL:
                    occ=occupancy_at(p,self.calibration.occupancy)
                    self.latest_occupancy=occ
                    self.common.update_ghost(p)
                    for system in SYSTEMS[1:]:
                        self.raw[system].publish(local_geometry(p,system,self.calibration.occupancy))
        if e.bar is not None:
            # Contact uses prior structural and prior minute state, then update once.
            if self.completed is not None:
                completed=self.completed.observe(e.bar,as_of_ms=t)
            for m,state in self.solid.items():
                p=state.update(e.bar,as_of_ms=t)
                self.context[m].update(p)
                solid.append(p)
                if m=="RMS15":
                    self.transition.update(e.bar,p,state.cum_v)
                    self.common.update_solid(p)
                    if t<=self.events.native_end:
                        self.raw[SYSTEMS[0]].publish(structural_geometry(p))
            if self.minute is not None:
                self.minute.update(e.bar,as_of_ms=t)
        if not (solid or local or contacts or completed):
            return None
        # Future adapter/replay may consume only these immutable publications.
        return NativeUpdate(self.clock.session,t,e.quotes,tuple(solid),tuple(local),occ,
                            tuple(contacts),completed,self._issue(e,tuple(contacts),completed))

    def _issue(self,e,contacts,completed):
        # Forecast wiring is the following commit; no deferred as-of reads.
        return None