"""Fixed prior-green crossing and price-motion comparator."""
from math import isfinite

from .strategy_execution import Action


def signal(view, name, last):
    if name not in ("MOVE", "CROSS"):
        raise ValueError("Unknown pilot")
    a, b = view.prior_solid, view.solid
    if view.t > last or a is None or b is None:
        return Action.FLAT
    if (a.publication_ms != view.t-60000 or b.publication_ms != view.t
            or a.session != b.session or a.model != "RMS15" or b.model != a.model
            or not a.post_anchor or not b.post_anchor or b.anchor_reset):
        return Action.FLAT
    if len(a.levels) != 6:
        return Action.FLAT
    lo, hi = a.levels[2:4]
    p, q = a.close, b.close
    if (any(x is None or not isfinite(x) for x in (lo, hi, p, q))
            or lo >= hi or p == q):
        return Action.FLAT
    if name == "MOVE" or p <= hi < q or q < lo <= p:
        return Action.LONG if q > p else Action.SHORT
    return Action.FLAT


def pilot(last):
    return {k: (lambda view, state, name=k: signal(view, name, last))
            for k in ("MOVE", "CROSS")}