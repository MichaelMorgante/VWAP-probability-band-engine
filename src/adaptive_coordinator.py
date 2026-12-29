"""Canonical native states, complete event ordering and origin-time publications."""
from dataclasses import dataclass
from .adaptive_clock import PreviousQuoteGrid,SessionClock
from .adaptive_event_clock import SessionEventClock,NativeEvent
from .adaptive_tape import QuoteTape
from .adaptive_held_session import HeldSession
from .adaptive_outcomes import OutcomeBook
from .adaptive_geometry import StructuralState,LocalState,LOCAL_MODELS
from .adaptive_occupancy import occupancy_at
from .adaptive_features import NativeReturns,GeometryContext
from .adaptive_variation import MidpointVariation
from .adaptive_terminal_state import MinutePredictiveState
from .adaptive_structural_transition import StructuralTransitionState
from .adaptive_contacts import SYSTEMS,RawContactState,structural_geometry,local_geometry
from .adaptive_completed_contacts import CompletedContactState
from .adaptive_economic_context import CommonOriginGeometry,CE_START_MS,CE_LAST_MS
from .adaptive_features import scheduled_origin
from .adaptive_boundary_reach import reach_origin,issue_reach,HORIZONS
from .adaptive_scheduled_events import scheduled_event_origin,issue_scheduled_events
from .adaptive_midpoint_terminal import issue_midpoint_terminal
from .adaptive_terminal_state import bid_origin_features
from .adaptive_terminal import issue_terminal
from .adaptive_executable_risk import issue_executable_risk,SCENARIOS
from .adaptive_raw_competing import issue_raw_competing
from .adaptive_contact_law import issue_contact,CAUSES
from .adaptive_contact_terminal import issue_contact_terminal

PRIMARY_LOCAL="m60_H60_5s"


@dataclass(frozen=True)
class OriginIssues:
    session: object
    origin_ms: int
    age_limit_s: int
    calibration_status: str
    bid_terminal: object | None
    midpoint_terminal: tuple
    midpoint_variation: tuple
    minute_variation: tuple
    structural_transition: tuple
    reach: tuple
    scheduled: tuple
    raw_competing: tuple
    completed: tuple
    contact_terminal: tuple
    economic_context: object | None
    executable: tuple
    executable_status: str
    recent_mid_300: float | None = None
    recent_bid_900: float | None = None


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
    timing_contacts: tuple = ()
    held_origins: tuple = ()
    held_forecasts: tuple = ()
    held_outcomes: tuple = ()
    resolved: tuple = ()
    issuance_mode: str = "validated_archive"
    candidate_id: str | None = None


class AdaptiveCoordinator:
    """One owner per session and age-support configuration.

    No broker dependency. Only feed-confirmed watermarks are accepted.
    A component error poisons the session; restart from complete context.
    """
    def __init__(self,calibration,*,age_limit_s=5):
        if age_limit_s not in (2,5):
            raise ValueError("Original age convention required")
        candidate=getattr(calibration,"candidate_id",None)
        if candidate is not None and (calibration.session.year<2027 or calibration.status!="prospective_shadow_unvalidated"):
            raise ValueError("Invalid prospective session identity")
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
        self.raw={s:RawContactState(self.clock,s,age_limit_s,timing_history=(s==SYSTEMS[0]))
                  for s in SYSTEMS}
        self.timing_ghost=RawContactState(self.clock,SYSTEMS[2],age_limit_s,timing_history=True)
        self.tape=QuoteTape()
        self.held=HeldSession(self.clock,self.tape,calibration.held_ghost,calibration.held_structural)
        self.outcomes=OutcomeBook(self.tape,self.mid)
        self.common=CommonOriginGeometry(self.clock,age_limit_s,calibration.economic_shapes)
        self.minute=None if calibration.profile is None else MinutePredictiveState(self.clock,calibration.profile)
        self.completed=None if self.minute is None else CompletedContactState(
            self.clock,self.solid["RMS15"],self.minute,calibration.contact_scale)
        self.transition=StructuralTransitionState(self.clock,calibration.structural_transition)
        self.latest_local={}
        self.latest_occupancy=None

    def _next_due(self):
        return min((t for t in (self.held.next_due,self.outcomes.next_due) if t is not None),default=None)

    def advance(self,through_ms,*,quotes=(),bars=()):
        if self.failed:
            raise RuntimeError("Session failed: reconstruct from exact causal context")
        events=self.events.admit(through_ms,quotes=quotes,bars=bars)
        out=[]
        try:
            def emit(e):
                p=self._apply(e)
                if p is not None:
                    out.append(p)
            for e in events:
                while self._next_due() is not None and self._next_due()<e.timestamp_ms:
                    emit(NativeEvent(self._next_due(),(),None,(),False))
                emit(e)
            while self._next_due() is not None and self._next_due()<=through_ms:
                emit(NativeEvent(self._next_due(),(),None,(),False))
            self.tape.advance(through_ms)
        except Exception:
            self.failed=True
            raise
        return tuple(out)

    def _apply(self,e):
        t=e.timestamp_ms
        contacts=[]
        timing=[]
        if e.quotes:
            self.tape.append(e.quotes)
            self.held.observe_group(e.quotes)
        else:
            self.tape.advance(t)
        completed=()
        local=[]
        solid=[]
        occ=None
        if e.strict_five:
            # Strict-before cutoff excludes the entire coincident quote group.
            self.strict_bid.update(self.strict.publish(t))
        if e.quotes and t<=self.events.native_end:
            # Native raw events see only previously visible geometry.
            for system,state in self.raw.items():
                raw=state.observe_group(e.quotes)
                if system==SYSTEMS[0]:
                    timing.extend(raw)
                    contacts.extend(c for c in raw if c.level_index<6)
                else:
                    contacts.extend(raw)
            timing.extend(self.timing_ghost.observe_group(e.quotes))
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
                    self.timing_ghost.publish(local_geometry(p,SYSTEMS[2],self.calibration.held_shapes))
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
        origins=self.held.start(tuple(c for c in timing if c.timing_geometry_ready
                                      and c.prior_occupation is not None),self.bid,self.mid,t)
        held,final=self.held.due(t,self.bid,self.mid,{"ghost":self.timing_ghost.geometry,
                                                     "structural":self.raw[SYSTEMS[0]].geometry})
        self.outcomes.observe_native(e.bar,tuple(s.geometry for s in self.raw.values()
                                   if s.geometry is not None and s.geometry.publication_ms==t))
        resolved=self.outcomes.due(t)
        if not (solid or local or contacts or completed or timing or held or final or resolved):
            return None
        forecasts=self._issue(e,tuple(contacts),completed)
        resolved+=self.outcomes.register(forecasts)
        return NativeUpdate(self.clock.session,t,e.quotes,tuple(solid),tuple(local),occ,
                            tuple(contacts),completed,forecasts,
                            tuple(timing),origins,held,final,resolved,
                            "provisional_shadow" if getattr(self.calibration,"candidate_id",None) else (
                                "validated_archive" if self.clock.session.year==2025 else "unapproved_geometry"),
                            getattr(self.calibration,"candidate_id",None))

    def _issue(self,e,contacts,completed):
        t=e.timestamp_ms
        c=self.calibration
        terminal=None
        mid,midvar,minutevar,transition,reach,scheduled,raw,e0,ct,risk=[],[],[],[],[],[],[],[],[],[]
        economic=None
        risk_status="not_scheduled"
        if e.bar is not None and self.clock.at(9,30)<=t<=self.clock.at(13,45):
            transition.extend(self.transition.issue(t))
        if 1 in e.inclusive_steps:
            for system,state in self.raw.items():
                history=self.bid if system==SYSTEMS[0] else self.mid
                cadence=60 if system==SYSTEMS[0] else 15
                if scheduled_origin(self.clock,t,cadence,HORIZONS[system][-1]):
                    origin=reach_origin(state,history,t)
                    reach.extend(issue_reach(origin,h,c.reach,c.reach_marginals)
                                 for h in HORIZONS[system])
            for history, cadence,h, releases in (
                    (self.mid,15,60,c.scheduled_midpoint),(self.bid,60,300,c.scheduled_bid)):
                if scheduled_origin(self.clock,t,cadence,h):
                    origin=scheduled_event_origin(history,self.context,t)
                    scheduled.extend(issue_scheduled_events(origin,releases))
            if self.variation is not None:
                for h in (30,60,300):
                    if scheduled_origin(self.clock,t,15,h):
                        forecasts=issue_midpoint_terminal(self.variation,self.latest_local[PRIMARY_LOCAL],
                                                           t,h,c.midpoint,c.midpoint_atoms)
                        mid.extend(forecasts)
                        if forecasts:
                            midvar.extend(forecasts[0].variation_inputs)
            if self.minute is not None and scheduled_origin(self.clock,t,60,900):
                bid_origin=bid_origin_features(self.minute,self.strict_bid,t,closed_origin_group=e.quotes)
                terminal=issue_terminal(bid_origin,c.common_path,c.fine)
            if self.minute is not None and scheduled_origin(self.clock,t,900,900):
                minutevar.extend(self.minute.variation(t))
            elapsed=t-self.clock.context_ms
            if CE_START_MS<=elapsed<=CE_LAST_MS and elapsed%60000==0:
                economic=self.common.issue(self.bid,self.mid,t)
                if terminal is None:
                    risk_status=("calibration_unavailable" if self.minute is None
                                 else "outside_common_path_origin_domain")
                else:
                    risk.extend(issue_executable_risk(terminal.path,economic,scenario) for scenario in SCENARIOS)
                    risk_status="issued"
        for contact in contacts:
            raw.extend(issue_raw_competing(contact,h,c.raw_competing) for h in HORIZONS[contact.geometry.system])
        for contact in completed:
            e0.extend(issue_contact(contact,f,h,c.completed_laws,operator=op)
                      for f in CAUSES for h in (60,900) for op in ("ordered","coarse"))
            if terminal is not None:
                ct.append(issue_contact_terminal(contact,terminal.path.origin,c.completed_laws,c.fine))
        if not (terminal or mid or minutevar or transition or reach or scheduled or raw or e0 or economic):
            return None
        recent_mid = self.mid.rv(300) if any(f.horizon_s == 300 for f in midvar) else None
        recent_bid = None
        if minutevar and len(self.minute.post) >= 16:
            closes = self.minute.post[-16:]
            recent_bid = sum((b-a)**2 for a,b in zip(closes, closes[1:]))
        return OriginIssues(self.clock.session,t,self.age_limit_s,c.status,terminal,tuple(mid),tuple(midvar),
                            tuple(minutevar),tuple(transition),tuple(reach),tuple(scheduled),tuple(raw),
                            tuple(e0),tuple(ct),economic,tuple(risk),risk_status,recent_mid,recent_bid)
