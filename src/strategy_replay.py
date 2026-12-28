"""Scheduled policy observations from one historical replay per support."""
from dataclasses import dataclass, replace
from itertools import groupby

from .adaptive_replay import AdaptiveReplay
from .adaptive_clock import SessionClock
from .strategy_execution import Action, Book


@dataclass(frozen=True)
class View:
    t: int
    quote: object
    solid: object
    local: object
    occupancy: object
    issues: object
    raw: tuple
    completed: tuple
    held: tuple
    prior_solid: object = None


def events(cal, quotes, bars, end, age, batch=60000):
    """Merge complete source groups and canonical emissions at each watermark."""
    engine = AdaptiveReplay(cal, iter(quotes), bars, age_limit_s=age)
    if type(batch) is not int or batch <= 0 or not engine.engine.events.watermark < end <= engine.engine.events.end:
        raise ValueError("Invalid batch or end")
    groups = iter(groupby(quotes, lambda q: q.timestamp_ms))
    key, rows = next(groups, (None, None))
    while engine.engine.events.watermark < end:
        w = min(end, engine.engine.events.watermark+batch)
        for u in engine.run(w, batch_ms=batch):
            t = u.timestamp_ms
            while key is not None and key < t:
                yield key, tuple(rows), None
                key, rows = next(groups, (None, None))
            q = ()
            if key == t:
                q = tuple(rows)
                key, rows = next(groups, (None, None))
            if (q != u.quote_group or u.session != cal.session or u.candidate_id is not None
                    or u.issuance_mode != "validated_archive"):
                raise ValueError("Source or publication mismatch")
            yield t, q, u
        while key is not None and key <= w:
            yield key, tuple(rows), None
            key, rows = next(groups, (None, None))
        if w == end:
            yield w, (), None


def forecast_rows(view):
    f = view.issues
    if f is None or f.bid_terminal is None:
        return []
    out = []
    for name in ("m1", "m5", "path_m15", "standalone_m15"):
        x = getattr(f.bid_terminal, name)
        if x.origin.origin_ms != view.t:
            raise ValueError("Reissued terminal origin")
        row = dict(t=view.t, forecast=name, route=x.route, expiry=x.expiry_ms,
                   status=x.status, bid=x.origin.native_bid,
                   release=str(getattr(x.release, "effective", "")))
        if x.ready:
            row.update({k: float(x.require_law().ppf(p))
                        for k, p in zip(("q05", "q50", "q95"), (.05, .5, .95))})
        out.append(row)
    return out


def simulate(cal, quotes, bars, rules, policies, *, batch=60000, cadence=60000, costs=None):
    clock = SessionClock(cal.session)
    start, end, age = rules.start, rules.close+rules.cap, rules.cap//1000
    if (not isinstance(quotes, tuple) or not policies or type(cadence) is not int
            or cadence < 60000 or cadence % 60000 or start % 60000
            or not clock.context_ms <= start < end <= clock.at(14, 0)):
        raise ValueError("Expected repeatable quotes and supported minute schedule")
    scenarios = (rules.cost,) if costs is None else tuple(costs)
    if not scenarios or len({c.name for c in scenarios}) != len(scenarios):
        raise ValueError("Distinct scenarios required")
    runs = {(k if costs is None else (c.name, k)): (Book(replace(rules, cost=c)), fn)
            for c in scenarios for k, fn in policies.items()}
    books = {k: pair[0] for k, pair in runs.items()}
    geometry, forecasts, counts = [], [], {}
    latest = solid = local = occ = prior_solid = None
    previous = -1
    due = start
    n = 0
    for t, q, u in events(cal, quotes, bars, end, age, batch):
        if t == previous and not q and u is None:
            continue
        if t <= previous:
            raise ValueError("Event order violation")
        previous = t
        if q:
            latest = q[-1]
            n += len(q)
        for book in books.values():
            book.advance(t, q)
        if u is None:
            continue
        f = u.forecasts
        if f is not None and (f.origin_ms != t or f.age_limit_s != age):
            raise ValueError("Forecast clock mismatch")
        for p in (*u.structural, *u.local):
            if p.publication_ms != t:
                raise ValueError("Geometry clock mismatch")
            if p.model == "RMS15":
                prior_solid, solid = solid, p
            elif p.model == "m60_H60_5s":
                local, occ = p, u.occupancy
                if occ is None or occ.publication_ms != t:
                    raise ValueError("Missing occupancy state")
            else:
                continue
            if start <= t < rules.close:
                structural = p is solid
                levels = p.levels if structural else occ.levels
                geometry.append(dict(t=t, model=p.model,
                    centre=p.reference if structural else p.centre,
                    price=p.close if structural else p.midpoint,
                    status="post_anchor" if structural and p.post_anchor else
                           "context" if structural else occ.status,
                    segment=None if structural else p.segment,
                    **dict(zip(("l3","l2","l1","u1","u2","u3"), levels or (None,)*6))))
        if not start <= t < rules.close:
            continue
        for k in ("raw_contacts", "completed_contacts", "held_forecasts"):
            counts[k] = counts.get(k, 0)+len(getattr(u, k))
        if f is not None:
            for k in ("midpoint_terminal", "midpoint_variation", "minute_variation",
                      "structural_transition", "reach", "scheduled", "raw_competing",
                      "completed", "contact_terminal", "executable"):
                counts[k] = counts.get(k, 0)+len(getattr(f, k))
        view = View(t, latest, solid, local, occ, f, u.raw_contacts,
                    u.completed_contacts, u.held_forecasts, prior_solid)
        forecasts.extend(forecast_rows(view))
        if t == due:
            if any(p is None or p.publication_ms != t for p in (solid, local, occ)):
                raise ValueError("Missing simultaneous publications")
            for name, (_, policy) in runs.items():
                books[name].decide(policy(view, books[name].state()))
            due += cadence
    if (due < rules.close or n != sum(q.timestamp_ms <= end for q in quotes)
            or any(b.active is not None for b in books.values())):
        raise RuntimeError("Incomplete schedule, quote stream or lifecycle")
    return books, geometry, forecasts, dict(counts, quote_rows_through_end=n)


def controls():
    return {a.name: (lambda view, state, side=a: side) for a in Action}