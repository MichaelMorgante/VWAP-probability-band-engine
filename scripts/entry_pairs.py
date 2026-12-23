"""Isolated five-minute outcomes independent of forecast issuance."""
from bisect import bisect_right
from itertools import groupby
from math import isclose

from src.strategy_execution import Action, Book, Rules
from src.adaptive_executable_risk import SCENARIOS


def paired(t, last, future, cap, cost, *, deadline=None):
    end_ms = t+300000 if deadline is None else deadline
    if type(end_ms) is not int or not cap < end_ms-t <= 300000:
        raise ValueError("Invalid remaining decision horizon")
    rules = Rules(t,end_ms,hold=end_ms-t,cap=cap,cost=cost)
    books = [Book(rules),Book(rules)]
    for b, side in zip(books,(Action.LONG,Action.SHORT)):
        if last:
            b.advance(last[0].timestamp_ms,last)
        if b.now<t:
            b.advance(t)
        b.decide(side)
    end = rules.close+cap
    for stamp, group in future:
        if not t<stamp<=end:
            raise ValueError("Invalid outcome slice")
        if books[0].active is None and books[1].active is None:
            break
        for b in books:
            b.advance(stamp,group)
    for b in books:
        if b.now<end:
            b.advance(end)
        if b.active is not None:
            raise ValueError("Incomplete attempt")
    x,y = [b.rows[0] for b in books]
    if any(x[k]!=y[k] for k in ("status","entry","exit","known")):
        raise ValueError("Side timing mismatch")
    status = x["status"]
    if status not in ("resolved","no_fill","stale","unresolved"):
        raise ValueError("Unexpected book state")
    direction = drag = None
    if status=="resolved":
        direction = (x["net"]-y["net"])/2
        drag = -(x["net"]+y["net"])/2
        if drag+1e-9<2*cost.slippage_per_leg+cost.fee:
            raise ValueError("Negative implicit friction")
        for a in (x,y):
            if not isclose(a["net"],a["side"]*(a["liquidation"]-a["price"])-cost.fee,
                           rel_tol=0,abs_tol=1e-9):
                raise ValueError("Cash identity")
    elif status=="no_fill":
        direction = drag = 0.
    return dict(origin=t,age=cap//1000,scenario=cost.name,status=status,
                entry=x["entry"],exit=x["exit"],known=x["known"],
                long_net=x["net"],short_net=y["net"],direction=direction,drag=drag)


def ledger(quotes, grid):
    groups = [(t,tuple(q)) for t,q in groupby(quotes,lambda x:x.timestamp_ms)]
    stamps = [t for t,_ in groups]
    if not stamps or any(a>=b for a,b in zip(stamps,stamps[1:])):
        raise ValueError("Expected ordered native quotes")
    for t in grid:
        i = bisect_right(stamps,t)
        last = groups[i-1][1] if i else ()
        for age in (5,2):
            cap = age*1000
            j = bisect_right(stamps,t+300000+cap)
            for cost in SCENARIOS:
                row = paired(t,last,groups[i:j],cap,cost)
                q = last[-1] if last else None
                row["lag_ms"] = t-q.timestamp_ms if q else None
                row["spread"] = q.ask-q.bid if q else None
                yield row