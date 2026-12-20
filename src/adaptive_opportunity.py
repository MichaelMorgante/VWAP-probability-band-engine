"""Matched resolved scoring and finite-sample opportunity identification."""
from dataclasses import dataclass
from math import fsum,isfinite

from .adaptive_executable_risk import ALPHA


@dataclass(frozen=True)
class OpportunitySummary:
    issued: int
    resolved: int
    no_fill: int
    filled_unresolved: int
    resolved_losses: int
    loss_fraction_lower: float | None
    loss_fraction_upper: float | None
    resolved_mean: float | None
    opportunity_mean: float | None


def _validate_resolved(i,y):
    if (y.entry_ms is None or y.exit_ms is None or not
        i.context.origin_ms+i.scenario.first_delay_ms<=y.entry_ms<=
        i.context.origin_ms+i.context.age_limit_s*1000 or not
        i.expiry_ms+i.scenario.first_delay_ms<=y.exit_ms<=i.maturity_ms or
        y.long_net is None or y.short_net is None or
        not all(isfinite(v) for v in (y.long_net,y.short_net))):
        raise ValueError("Invalid resolved label")


def summarize_opportunities(issues,outcomes,side):
    """Require a complete issued cohort and its finalized outcome register."""
    if side not in ("long","short"):
        raise ValueError("Unsupported payoff side")
    issued=tuple(issues); labels=tuple(outcomes)
    im={x.key:x for x in issued}; lm={x.key:x for x in labels}
    if (len(im)!=len(issued) or len(lm)!=len(labels) or set(im)!=set(lm)
            or any(not i.ready for i in issued)):
        raise ValueError("Require unique finalized outcomes for the entire issued cohort")
    if len({(i.context.age_limit_s,i.scenario.name) for i in issued})>1:
        raise ValueError("Do not pool support conventions or scenarios")
    values=[]; no=unknown=0
    for key,i in im.items():
        y=lm[key]
        if y.maturity_ms!=i.maturity_ms:
            raise ValueError("Outcome maturity mismatch")
        if y.status=="RESOLVED":
            _validate_resolved(i,y)
            values.append(y.payoff(side))
        elif y.status in ("NO_FILL","UNRESOLVED"):
            if y.long_net is not None or y.short_net is not None or y.exit_ms is not None:
                raise ValueError("Unsupported payoff must remain absent")
            if y.status=="NO_FILL":
                if y.entry_ms is not None:
                    raise ValueError("No-fill cannot carry entry")
                no+=1
            else:
                if y.entry_ms is None or not i.context.origin_ms+i.scenario.first_delay_ms<=y.entry_ms<=i.context.origin_ms+i.context.age_limit_s*1000:
                    raise ValueError("Filled-unresolved requires observed entry")
                unknown+=1
        else:
            raise ValueError("Pending is not a finalized outcome")
    n=len(issued); k=sum(v<0 for v in values); total=fsum(values)
    # No attempt fee in either original scenario: explicit no-fill contributes
    # zero only to the opportunity mean, never to resolved payoff calibration.
    return OpportunitySummary(n,len(values),no,unknown,k,
        k/n if n else None,(k+unknown)/n if n else None,
        total/len(values) if values else None,total/n if n and not unknown else None)


def score_resolved(issue,outcome,side,model):
    if (not issue.ready or outcome.key!=issue.key or outcome.maturity_ms!=issue.maturity_ms
            or outcome.status!="RESOLVED"):
        raise ValueError("Scores require a matched resolved executable label")
    _validate_resolved(issue,outcome)
    f=issue.require_law(side,model)
    y=outcome.payoff(side)
    if y is None or not isfinite(y):
        raise ValueError("Missing resolved payoff")
    d=f.downside(); error=y-d.lower_quantile
    return {
        "CRPS":f.law.crps(y),
        "lower 5% pinball":max(ALPHA*error,(ALPHA-1)*error),
        "loss Brier":(d.loss_probability-(y<0))**2,
        "downside moment SE":(d.lower_partial_loss_moment-max(-y,0.))**2,
        "strict_quantile_hit":y<d.lower_quantile,
        "inclusive_quantile_hit":y<=d.lower_quantile,
        "ES_calibration_moment":max(d.lower_quantile-y,0.)-ALPHA*(d.lower_quantile-d.lower_expected_shortfall),
    }