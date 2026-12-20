"""Geometry-specific raw-contact competing probabilities and observed event labels."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from datetime import date
from math import isfinite
from .adaptive_contacts import RawBoundaryContact,SYSTEMS,END_MS
from .adaptive_boundary_reach import PARAMETERS,PARAM_SHA,HORIZONS
from .adaptive_clock import SessionClock
from .adaptive_event_model import frozen_table,probability_vector,conditional_direction

GROUP_ARCHIVE="artifacts/research_tables/sequential_boundary/competing_contact_monthly_parameters.csv"
GROUP_SHA="311b0d48584080b722428713fb5cf9ed632e48144af9ec9268237f1f0bacf77f"
LEVELS={SYSTEMS[0]:("3-","2-","1-","1+","2+","3+"),
        **{s:("q0.005","q0.05","q0.15","q0.85","q0.95","q0.995") for s in SYSTEMS[1:]}}
PRINCIPAL={SYSTEMS[0]:(1,2,3,4),SYSTEMS[1]:(1,4),SYSTEMS[2]:(1,4)}


@dataclass(frozen=True)
class CompetingRelease:
    system: str
    effective: date
    latest_training_session: date
    horizon_s: int
    training_sessions: int
    training_contacts: int
    pooled: tuple
    groups: tuple
    archive_identity: str

    def group(self,level,approach):
        return next((p for l,a,p in self.groups if (l,a)==(level,approach)),None)


def load_competing_releases(parameters_path,groups_path):
    p=frozen_table(parameters_path,PARAM_SHA)
    g=frozen_table(groups_path,GROUP_SHA)
    keys=["system","refit_date","horizon"]
    if len(p)!=52 or len(g)!=280 or p.duplicated(keys).any() or g.duplicated(keys+["level","approach"]).any():
        raise ValueError("Original raw competing population differs")
    result=[]
    for r in p.itertuples(index=False):
        d=date.fromisoformat(r.refit_date); latest=date.fromisoformat(r.latest_contact_session)
        a=g.loc[g.system.eq(r.system)&g.refit_date.eq(r.refit_date)&g.horizon.eq(r.horizon)]
        expected={(LEVELS[r.system][i],side) for i in PRINCIPAL[r.system] for side in (-1,1)}
        if ((set(zip(a.level,a.approach))!=expected) or latest>=d
                or r.contact_sessions<1 or r.contact_n<1 or r.horizon not in HORIZONS[r.system]):
            raise ValueError("Invalid original competing release")
        groups=tuple((x.level,int(x.approach),probability_vector((x.survival,x.continuation,x.rejection)))
                     for x in a.itertuples(index=False))
        result.append(CompetingRelease(r.system,d,latest,int(r.horizon),int(r.contact_sessions),
                      int(r.contact_n),probability_vector((r.competing0,r.competing1,r.competing2)),
                      groups,PARAM_SHA+":"+GROUP_SHA))
    for r in result:
        peer=[x for x in result if x.system==r.system and x.effective==r.effective]
        if len(peer)!=2 or any((x.training_sessions,x.training_contacts,x.latest_training_session)!=
            (r.training_sessions,r.training_contacts,r.latest_training_session) for x in peer):
            raise ValueError("Common longest-horizon raw competing risk-set differs")
    return tuple(result)


@dataclass(frozen=True)
class RawCompetingForecast:
    contact: RawBoundaryContact
    horizon_s: int
    release: CompetingRelease | None
    status: str
    pooled: tuple | None
    probabilities: tuple | None

    categories=("none","continuation","rejection")
    risk_set="primary_matched_longest_horizon_nonambiguous_contact_labels"

    @property
    def expiry_ms(self):
        return self.contact.origin_ms+1000*self.horizon_s

    @property
    def occurrence(self):
        return None if self.probabilities is None else sum(self.probabilities[1:])

    @property
    def direction_given_event(self):
        return conditional_direction(self.probabilities)


def issue_raw_competing(contact,horizon_s,releases):
    system=contact.geometry.system
    if horizon_s not in HORIZONS[system] or contact.approach not in (-1,1):
        raise ValueError("Unsupported contact target")
    if contact.geometry.session!=contact.session or contact.geometry.publication_ms>=contact.origin_ms:
        raise ValueError("Strict prior-visible contact geometry required")
    end=SessionClock(contact.session).context_ms+END_MS
    eligible=(contact.level_index in PRINCIPAL[system]
              and contact.origin_ms+1000*HORIZONS[system][-1]<=end)
    r=max((r for r in releases if r.system==system and r.horizon_s==horizon_s
           and release_allowed(contact.session,releases) and r.effective<=contact.session),
          key=lambda r:r.effective,default=None)
    status="ineligible" if not eligible else "release_unavailable" if r is None else "ready"
    p=None
    if status=="ready":
        p=r.group(LEVELS[system][contact.level_index],contact.approach)
        if p is None:
            raise ValueError("Missing original principal group")
    return RawCompetingForecast(contact,horizon_s,r,status,r.pooled if status=="ready" else None,p)


@dataclass(frozen=True)
class ObservedFirstEvent:
    status: str
    event_ms: int | None
    expiry_ms: int


class NativeFirstEvent:
    """Observed symmetric barriers, NOT executable payoffs.

    Shared by scheduled (approach=+1) and raw relative events (approach=+/−1).
    Groups strictly after the decision and through inclusive expiry only.
    """
    def __init__(self,*,origin_ms,last_quote_ms,price,approach,distance,horizon_s,age_limit_s,native_price):
        if (approach not in (-1,1) or age_limit_s not in (2,5) or native_price not in ("bid","midpoint")
                or not isfinite(price) or not isfinite(distance) or distance<=0
                or horizon_s<=0 or not 0<=origin_ms-last_quote_ms<=1000*age_limit_s):
            raise ValueError("Invalid first-event origin")
        self.origin,self.last,self.price=origin_ms,last_quote_ms,price
        self.approach,self.distance=approach,distance
        self.expiry=origin_ms+1000*horizon_s
        self.cap=1000*age_limit_s
        self.native_price=native_price
        self.watermark=origin_ms
        self.result=None

    def observe_group(self,quotes):
        q=tuple(quotes)
        if not q:
            raise ValueError("Empty group")
        t=q[0].timestamp_ms
        if (not self.watermark<t<=self.expiry or t<=self.last
                or any(x.timestamp_ms!=t for x in q)
                or any(b.sequence<=a.sequence for a,b in zip(q,q[1:]))):
            raise ValueError("Late or split event group")
        if self.result is None:
            if t-self.last>self.cap:
                self.result=ObservedFirstEvent("CENSORED",None,self.expiry)
            else:
                x=[self.approach*((v.bid if self.native_price=="bid" else v.midpoint)-self.price) for v in q]
                a=max(x)>=self.distance; b=min(x)<=-self.distance
                if a or b:
                    self.result=ObservedFirstEvent("AMBIGUOUS" if a and b else "POSITIVE" if a else "NEGATIVE",t,self.expiry)
        self.last=t
        self.watermark=t
        return self.result

    def advance(self,t):
        """A complete feed watermark, not wall-clock time during an outage."""
        if not self.watermark<=t<=self.expiry:
            raise ValueError("Invalid first-event watermark")
        self.watermark=t
        if self.result is None:
            if t-self.last>self.cap:
                self.result=ObservedFirstEvent("CENSORED",None,self.expiry)
            elif t==self.expiry:
                self.result=ObservedFirstEvent("NONE",None,self.expiry)
        return self.result