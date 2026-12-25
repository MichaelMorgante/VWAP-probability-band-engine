"""Fixed, decision-anchored competing exits on the canonical research Book."""
from bisect import bisect_right
from itertools import groupby
from math import isclose
from src.adaptive_clock import Quote
from src.adaptive_executable_risk import ExecutionScenario, QUOTE, STRESS
from src.strategy_execution import Action, Book, Rules

PRIMARY = ExecutionScenario("zero_fee", 250, .5, 0.)
# Seconds, stop, target
EXITS = {"B29": (3600,29,58), "B36": (3600,36,72),
         "T60": (3600,None,None), "T15": (900,None,None),
         "G10": (120,10,10), "T2": (120,None,None)}


def tape(ms,bid,ask):
    q = (Quote(int(t),i,float(b),float(a))
         for i,(t,b,a) in enumerate(zip(ms,bid,ask,strict=True)))
    groups = [(t,tuple(u)) for t,u in groupby(q,lambda v:v.timestamp_ms)]
    times = [t for t,_ in groups]
    if not times or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError("Native order required")
    return times,groups


def passage(data,t,side,rule,cost):
    times,groups = data
    seconds,b,a = EXITS[rule]
    end = t+seconds*1000
    if side not in (-1,1) or times[-1]<end+5000:
        raise ValueError("Side or coverage")
    i = bisect_right(times,t)
    book = Book(Rules(t,end,end-t,cost=cost,stop=b,target=a))
    if i:
        book.advance(*groups[i-1])
    if book.now<t:
        book.advance(t)
    book.decide(Action(side))
    row = book.rows[0]
    while book.active is not None and i<len(times) and times[i]<=end+5000:
        book.advance(*groups[i])
        i += 1
    if book.active is not None:
        book.advance(end+5000)
    assert book.active is None
    status = row["status"]
    reason = row.get("reason",status)
    cause = row.get("cause","unknown" if row["entry"] is not None else "none")
    if status=="resolved":
        assert cause in ("time","target","stop")
        assert isclose(row["net"],side*(row["liquidation"]-row["price"])-cost.fee,
                       abs_tol=1e-9,rel_tol=0)
    assert status in ("resolved","unresolved","no_fill","stale")
    return dict(origin=t,side=side,rule=rule,scenario=cost.name,status=status,
                reason=reason,cause=cause,trigger=row.get("trigger"),entry=row["entry"],
                price=row.get("price"),exit=row["exit"],liquidation=row.get("liquidation"),
                known=row["known"],net=row["net"])


def evaluate(data,jobs):
    assert (STRESS.latency_ms,STRESS.slippage_per_leg,STRESS.fee)==(250,.5,.5)
    for t,side,rule in jobs:
        z = passage(data,t,side,rule,PRIMARY)
        yield z
        # Fixed brackets have no fee-dependent amendments or signal rules.
        yield dict(z,scenario=STRESS.name,
                   net=z["net"]-STRESS.fee if z["status"]=="resolved" else z["net"])
        yield passage(data,t,side,rule,QUOTE)