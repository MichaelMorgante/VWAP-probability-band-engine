"""Held-risk episodes with native millisecond landmarks and fixed expiry."""
from dataclasses import dataclass
from .adaptive_release_policy import ProspectiveReleases,preserve_selection
from heapq import heappush,heappop
from .adaptive_held_risk import held_price_context,held_origin_from_contact,HeldRiskState,issue_held
from .adaptive_executable_risk import SCENARIOS

@dataclass(frozen=True)
class HeldResolution:
    risk: object
    forecasts: tuple

class HeldSession:
    def __init__(self,clock,tape,ghost_releases,structural_releases):
        self.clock,self.tape=clock,tape
        self.releases={"ghost":preserve_selection(ghost_releases),"structural":preserve_selection(structural_releases)}
        self.cases={}
        self.deadlines=[]

    @property
    def next_due(self):
        return self.deadlines[0][0] if self.deadlines else None

    @staticmethod
    def key(o):
        return (o.track,o.origin_ms,o.price.quote.sequence,o.level_index,o.approach)

    def context(self,history,t):
        return held_price_context(history,self.tape.window(t-300000,t,predecessor=True),t)

    def start(self,contacts,bid,mid,t):
        contexts={}
        out=[]
        for contact in contacts:
            if contact.origin_ms!=t:
                raise ValueError("Current timing contact required")
            native=contact.native_price
            if native not in contexts:
                contexts[native]=self.context(bid if native=="bid" else mid,t)
            track="ghost" if native=="midpoint" else "structural"
            r=self.releases[track]
            candidate=r.candidate_id if isinstance(r,ProspectiveReleases) and r.session==self.clock.session else None
            o=held_origin_from_contact(contact,contexts[native],candidate_id=candidate)
            if o is None or not o.ready:
                continue
            key=self.key(o)
            if key in self.cases:
                raise ValueError("Duplicate held origin")
            states=tuple(HeldRiskState(o,side,scenario)
                         for side in ("long","short") for scenario in SCENARIOS)
            self.cases[key]=(states,[])
            landmarks=(t+5000,t+15000) if o.track=="ghost" else (
                self.clock.context_ms+((t-self.clock.context_ms)//60000+1)*60000,)
            for at in (*landmarks,o.expiry_ms):
                heappush(self.deadlines,(at,key))
            out.append(o)
        return tuple(out)

    def observe_group(self,q):
        # Called before due landmarks at this timestamp, and before new origins.
        for states,_ in self.cases.values():
            for state in states:
                if q[0].timestamp_ms<=state.origin.expiry_ms:
                    state.observe_group(q)

    def due(self,t,bid,mid,geometries):
        if self.next_due is not None and self.next_due<t:
            raise ValueError("Skipped exact held landmark or expiry")
        contexts={}
        forecasts=[]; outcomes=[]
        while self.next_due==t:
            _,key=heappop(self.deadlines)
            states,issued=self.cases[key]
            o=states[0].origin
            if t==o.expiry_ms:
                for state in states:
                    risk=state.advance(t)
                    matches=tuple(x for x in issued if x.risk.side==risk.side
                                  and x.risk.scenario==risk.scenario)
                    outcomes.append(HeldResolution(risk,matches))
                del self.cases[key]
                continue
            track=o.track
            if track not in contexts:
                contexts[track]=self.context(mid if track=="ghost" else bid,t)
            for state in states:
                risk=state.advance(t)
                f=issue_held(risk,contexts[track],geometries[track],self.releases[track])
                forecasts.extend(f)
                issued.extend(f)
        return tuple(forecasts),tuple(outcomes)