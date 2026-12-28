"""Post-replay reconciliation of fixed-expiry opportunities and feasible trades."""
from bisect import bisect_right
from itertools import groupby
from math import isclose

from src.adaptive_execution_labels import ExecutionAttempt, TimestampGroup
from src.adaptive_executable_risk import SCENARIOS
from src.strategy_execution import Action, Book
from src.strategy_replay import simulate, controls


def compare(issue, groups, rules, side):
    ref = ExecutionAttempt(issue)
    book = Book(rules)
    t = issue.context.origin_ms
    q = issue.context.quote
    if (issue.scenario != rules.cost or rules.hold != 300000
            or rules.cap != issue.context.age_limit_s*1000
            or issue.expiry_ms > rules.close or side == Action.FLAT
            or any(x is not None for x in
                   (rules.stop, rules.target, rules.breakeven, rules.trail))):
        raise ValueError("Incompatible fixed-expiry contract")
    book.advance(q.timestamp_ms, (q,))
    if q.timestamp_ms < t:
        book.advance(t)
    book.decide(side)
    for stamp, rows in groups:
        if not t < stamp <= issue.maturity_ms:
            raise ValueError("Unexpected group")
        ref.observe(TimestampGroup.from_quotes(rows))
        book.advance(stamp, rows)
    if book.now < issue.maturity_ms:
        book.advance(issue.maturity_ms)
    label = ref.advance(issue.maturity_ms)
    x, = book.rows
    expected = label.payoff(side.name.lower()) if label.status == "RESOLVED" else None
    if (x["status"].upper(), x["entry"], x["exit"]) != (
            label.status, label.entry_ms, label.exit_ms):
        raise AssertionError((issue.key, side, x, label))
    if expected is not None:
        if not isclose(x["net"], expected, rel_tol=0, abs_tol=1e-9):
            raise AssertionError((issue.key, side, x, label))
    elif x["net"] != (0. if label.status == "NO_FILL" else None):
        raise AssertionError("Incorrect missing payoff")
    return x


def reconcile(cal, quotes, bars, rules, batch=60000):
    views = {}
    def flat(view, state):
        # Record immutable scheduled inputs only. The action is constant.
        views.setdefault(view.t, view)
        return Action.FLAT
    books, geometry, laws, counts = simulate(
        cal, quotes, bars, rules, dict(controls(), FLAT=flat),
        costs=SCENARIOS, batch=batch)
    groups = [(t, tuple(g)) for t, g in groupby(quotes, lambda q:q.timestamp_ms)]
    stamps = [t for t, _ in groups]
    accounts = {key: {x["origin"]: x for x in b.rows} for key,b in books.items()}
    records = []
    for t, v in views.items():
        if t+300000 > rules.close:
            continue
        issues = () if v.issues is None else v.issues.executable
        mapped = {a.scenario.name:a for a in issues}
        if len(mapped) != len(issues):
            raise ValueError("Duplicate issue")
        lo = bisect_right(stamps, t)
        hi = bisect_right(stamps, t+300000+rules.cap)
        for cost in SCENARIOS:
            a = mapped.get(cost.name)
            for side in (Action.LONG, Action.SHORT):
                k = cost.name, side.name
                actual = accounts[k][t]
                row = dict(session=str(cal.session), age=rules.cap//1000, origin=t,
                           scenario=k[0], side=k[1], account=actual["status"],
                           support="absent" if a is None else a.status,
                           outcome="outside_support", net=None, entry=None, exit=None)
                if a is not None and a.ready:
                    if (a.context.origin_ms != t or a.context.quote != v.quote
                            or a.context.session != cal.session):
                        raise ValueError("Origin mismatch")
                    x = compare(a, groups[lo:hi], books[k].r, side)
                    row.update(outcome=x["status"], net=x["net"],
                               entry=x["entry"], exit=x["exit"])
                    if actual["status"] not in ("overlap", "blocked_unknown"):
                        for col in ("status","entry","exit","net"):
                            if actual[col] != x[col]:
                                raise AssertionError((k,t,col,actual,x))
                records.append(row)
    if not records:
        raise ValueError("No full horizon origins")
    return records, books, geometry, laws, counts