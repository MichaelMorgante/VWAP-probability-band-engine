"""Native bid terminal laws and the frozen causal standalone M15 router."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from math import sqrt

from .adaptive_geometry import StructuralPublication
from .adaptive_path_query import issue_path
from .adaptive_terminal_state import BidOriginFeatures, fine_variances
from .dynamic_distribution import Gaussian, TwoPieceStudentT
from .price_probability import PriceDistribution


@dataclass(frozen=True)
class TerminalForecast:
    origin: BidOriginFeatures
    horizon_s: int
    route: str
    status: str
    release: object
    law: PriceDistribution | None

    target="native_bid_terminal_price"
    native_price="bid"
    point_units="price_points"

    @property
    def ready(self):
        return self.status=="ready"

    @property
    def expiry_ms(self):
        return self.origin.origin_ms+1000*self.horizon_s

    def require_law(self):
        if not self.ready:
            raise ValueError(f"Terminal law unavailable: {self.status}")
        return self.law

    def diagnostic_grid(self):
        edges=tuple(self.origin.native_bid+5*j for j in range(-20,21))
        return edges,self.require_law().partition_masses(edges)

    def structural_zones(self, publication):
        if (not isinstance(publication,StructuralPublication) or
                publication.session!=self.origin.session or
                publication.publication_ms!=self.origin.origin_ms or
                publication.model!="RMS15" or not publication.post_anchor):
            raise ValueError("Current frozen RMS15 structural publication required")
        return self.require_law().partition_masses(publication.levels)


@dataclass(frozen=True)
class TerminalIssue:
    path: object
    m1: TerminalForecast
    m5: TerminalForecast
    path_m15: TerminalForecast
    standalone_m15: TerminalForecast
    fine_alternatives: tuple

    def gaussian_control(self, horizon_s):
        if horizon_s not in (60,300,900):
            raise ValueError("Unsupported terminal horizon")
        p=self.path
        law=None
        if p.ready:
            law=PriceDistribution(p.origin.native_bid,p.origin.base_m1*p.release.normal_sd(horizon_s),Gaussian().freeze())
        return TerminalForecast(p.origin,horizon_s,"Same-history Gaussian",p.status,p.release,law)


def issue_terminal(origin, path_releases, fine_releases):
    path=issue_path(origin,path_releases)

    def empirical(h):
        law=None
        if path.ready:
            law=PriceDistribution(origin.native_bid,origin.base_m1,path.release.marginal(h))
        return TerminalForecast(origin,h,"Common-path empirical",path.status,path.release,law)

    m1,m5,m15=(empirical(h) for h in (60,300,900))
    # No extension of the approved 2025 parameter policy into protected sessions.
    values=fine_variances(origin,fine_releases if release_allowed(origin.session,fine_releases) else ())
    alternatives=[]
    for v in values:
        if v.model not in ("Fine direct","C-SC","Minute direct","Fine RV transfer"):
            continue
        law=None
        if v.status=="ready":
            law=PriceDistribution(origin.native_bid,sqrt(v.variance),TwoPieceStudentT(v.release.df).freeze())
        alternatives.append(TerminalForecast(origin,900,v.model,v.status,v.release,law))
    fine=next(v for v in alternatives if v.route=="Fine direct")
    if fine.ready:
        routed=fine
    elif m15.ready:
        routed=TerminalForecast(origin,900,"Empirical fallback","ready",m15.release,m15.law)
    else:
        status=("release_unavailable" if fine.release is None and path.release is None
                else "state_unavailable")
        routed=TerminalForecast(origin,900,"Unavailable",status,None,None)
    return TerminalIssue(path,m1,m5,m15,routed,tuple(alternatives))