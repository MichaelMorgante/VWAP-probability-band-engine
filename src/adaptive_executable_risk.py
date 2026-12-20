"""Signed native M5 payoff proxy on the already released common-path measure."""
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, sqrt, pi, exp

import numpy as np
from scipy.special import ndtr, ndtri

from .adaptive_path_query import IssuedPath
from .adaptive_economic_context import CommonOrigin
from .dynamic_distribution import Empirical, Gaussian
from .price_probability import PriceDistribution

ALPHA=.05
SIDES=("long","short")
EMPIRICAL="Bid empirical transfer"
NORMAL="Bid Gaussian transfer"


@dataclass(frozen=True)
class ExecutionScenario:
    name: str
    latency_ms: int
    slippage_per_leg: float
    fee: float

    @property
    def first_delay_ms(self):
        # Both scenarios exclude the decision/expiry timestamp itself.
        return max(1,self.latency_ms)

    def proxy_cost(self, spread):
        if not isfinite(spread) or spread<0:
            raise ValueError("Finite nonnegative issuance spread required")
        return spread+2*self.slippage_per_leg+self.fee


QUOTE=ExecutionScenario("quote",0,0.,0.)
STRESS=ExecutionScenario("stress",250,.5,.5)
SCENARIOS=(QUOTE,STRESS)


@lru_cache(maxsize=18)
def signed_atoms(release,side):
    if side=="long":
        return release.marginal(300)
    if side=="short":
        return Empirical.from_atoms(-release.atoms_at(300))
    raise ValueError("Unsupported payoff side")


@dataclass(frozen=True)
class Downside:
    lower_quantile: float
    lower_expected_shortfall: float
    loss_probability: float
    lower_partial_loss_moment: float
    alpha: float=ALPHA


@dataclass(frozen=True)
class SignedPayoffLaw:
    side: str
    model: str
    law: PriceDistribution

    def downside(self):
        # Signed 5% quantile/ES (negative values indicate losses).
        d=self.law.distribution
        loc,scale=self.law.location,self.law.scale
        if isinstance(d,Empirical):
            n=d.n; whole,rem=divmod(n,20)
            nq=float(d.sample[(n+19)//20-1])
            ne=float((d.cumulative[whole]+(rem/20)*d.sample[whole])/(n/20))
            q=loc+scale*nq; es=loc+scale*ne
            # Exact strict-zero predicate on affine payoffs, not a rounded inverse cut.
            prob=self.law.cdf_left(0.)
            k=int(round(prob*n))
            lpm=-(loc*k+scale*d.cumulative[k])/n
            if lpm< -1e-10:
                raise ArithmeticError("Negative lower partial moment")
            lpm=max(0.,float(lpm))
        elif isinstance(d,Gaussian):
            z=-loc/scale; nq=float(ndtri(ALPHA))
            phi=lambda x: exp(-.5*x*x)/sqrt(2*pi)
            q=loc+scale*nq
            es=loc-scale*phi(nq)/ALPHA
            prob=float(ndtr(z))
            lpm=scale*(z*prob+phi(z))
        else:
            raise TypeError("Only empirical and same-history Gaussian payoff laws supported")
        if not all(isfinite(x) for x in (q,es,prob,lpm)) or es>q+1e-10 or not 0<=prob<=1 or lpm<0:
            raise ArithmeticError("Invalid signed downside metrics")
        return Downside(float(q),float(es),float(prob),float(lpm))


@dataclass(frozen=True)
class RiskIssue:
    path: IssuedPath
    context: CommonOrigin
    scenario: ExecutionScenario
    status: str
    forecasts: tuple

    target="native_executable_signed_fixed_expiry_payoff_proxy"
    risk_set="common_path_ready_and_original_common_origin_ready"
    native_price="bid_transfer_to_executable_payoff"
    horizon_s=300
    point_units="price_points"

    @property
    def ready(self):
        return self.status=="ready"

    @property
    def expiry_ms(self):
        return self.context.origin_ms+300000

    @property
    def maturity_ms(self):
        return self.expiry_ms+1000*self.context.age_limit_s

    @property
    def key(self):
        c=self.context
        return c.session,c.origin_ms,c.age_limit_s,self.scenario.name

    def require_law(self,side,model=EMPIRICAL):
        if not self.ready:
            raise ValueError(f"Executable risk unavailable: {self.status}")
        for f in self.forecasts:
            if f.side==side and f.model==model:
                return f
        raise ValueError("Unsupported side or payoff model")


def issue_executable_risk(path,context,scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Only original quote/stress scenarios supported")
    o=path.origin
    if (o.session,o.origin_ms,o.age_limit_s)!=(context.session,context.origin_ms,context.age_limit_s):
        raise ValueError("Common-origin/path mismatch")
    if not path.ready:
        return RiskIssue(path,context,scenario,path.status,())
    if not context.common_ready:
        return RiskIssue(path,context,scenario,"common_origin_unavailable",())
    if context.quote is None or context.spread is None:
        raise ValueError("Ready common origin lacks its issuance quote")
    cost=scenario.proxy_cost(context.spread)
    a=o.base_m1; r=path.release
    laws=[]
    for side in SIDES:
        e=PriceDistribution(-cost,a,signed_atoms(r,side))
        g=PriceDistribution(-cost,a*r.normal_sd(300),Gaussian().freeze())
        laws.extend((SignedPayoffLaw(side,EMPIRICAL,e),SignedPayoffLaw(side,NORMAL,g)))
    return RiskIssue(path,context,scenario,"ready",tuple(laws))