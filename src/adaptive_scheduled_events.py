"""Origin-only native scheduled 10pt/60s and 25pt/300s first-event queries."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from math import isfinite
from .adaptive_features import scheduled_price_context,GeometryContext
from .adaptive_scheduled_release import GHOST_MODELS,SOLID_MODELS,RETAINED
from .adaptive_event_model import conditional_direction


@dataclass(frozen=True)
class ScheduledEventOrigin:
    price_context: object
    geometry_features: tuple
    required_models: tuple

    @property
    def common_ready(self):
        return (self.price_context.ready
                and tuple(k for k,_ in self.geometry_features)==self.required_models
                and all(v is not None and len(v)==5 and all(isfinite(x) for x in v)
                        for _,v in self.geometry_features))

    @property
    def session(self):
        return self.price_context.session

    @property
    def origin_ms(self):
        return self.price_context.origin_ms

    @property
    def expiry_ms(self):
        return self.origin_ms+1000*self.price_context.horizon_s


def scheduled_event_origin(history,geometry_contexts,t):
    """Consume canonical shared feature contexts; never create estimators here."""
    c=scheduled_price_context(history,t)
    names=GHOST_MODELS if c.native_price=="midpoint" else SOLID_MODELS
    rows=[]
    for name in names:
        ctx=geometry_contexts.get(name)
        if ctx is not None and (not isinstance(ctx,GeometryContext) or ctx.model!=name):
            raise ValueError("Incompatible geometry context")
        rows.append((name,None if ctx is None else ctx.features(c)))
    return ScheduledEventOrigin(c,tuple(rows),names)


@dataclass(frozen=True)
class ScheduledEventForecast:
    origin: ScheduledEventOrigin
    model: str
    release: object
    status: str
    probabilities: tuple | None

    categories=("none","upper_first","lower_first")
    target="scheduled_native_symmetric_first_event"
    risk_set="original_common_ready_resolved_nonambiguous_training"

    @property
    def expiry_ms(self):
        return self.origin.expiry_ms

    @property
    def occurrence(self):
        return None if self.probabilities is None else sum(self.probabilities[1:])

    @property
    def direction_given_event(self):
        return conditional_direction(self.probabilities)


def issue_scheduled_events(origin,releases):
    native=origin.price_context.native_price
    release=max((r for r in releases if native==r.native_price
                 and release_allowed(origin.session,releases) and r.effective<=origin.session),
                key=lambda r:r.effective,default=None)
    status=("release_unavailable" if release is None else
            "state_unavailable" if not origin.common_ready else "ready")
    result=[]
    own=dict(origin.geometry_features)
    for name in ("Earlier rate","Price context",*RETAINED[native]):
        p=None
        if status=="ready":
            if name=="Earlier rate":
                p=release.pooled
            else:
                fit=release.model(name)
                if fit is None:
                    raise ValueError("Incomplete scheduled calibration")
                x=origin.price_context.values
                if name!="Price context":
                    x=(*x,*own[name])
                p=fit.probabilities(x)
        result.append(ScheduledEventForecast(origin,name,release,status,p))
    return tuple(result)