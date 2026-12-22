"""Sparse decision-time labels using the existing bounded unit book."""
from bisect import bisect_right
from itertools import groupby
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_pair_archive import checkpoint
from scripts.strategy_support import digest as signature
from src.strategy_execution import Action,Book,Rules
from src.adaptive_executable_risk import SCENARIOS
from src.adaptive_replay import native_quotes


def labels(quotes,times,hold):
    groups=[(t,tuple(g)) for t,g in groupby(quotes,key=lambda q:q.timestamp_ms)]
    stamps=[t for t,_ in groups]
    if not stamps or any(a>=b for a,b in zip(stamps,stamps[1:])):
        raise ValueError("Quote order")
    rows=[]
    for t in times:
        i=bisect_right(stamps,t)
        if not i or t-stamps[i-1]>5000:
            raise ValueError("Stale event")
        end=t+hold+5000
        j=bisect_right(stamps,end)
        for cost in SCENARIOS:
            r=Rules(t,t+hold,hold=hold,cap=5000,cost=cost)
            books=[Book(r),Book(r)]
            for b,side in zip(books,(Action.LONG,Action.SHORT)):
                b.advance(*groups[i-1])
                if b.now<t:
                    b.advance(t)
                b.decide(side)
            for k in range(i,j):
                for b in books:
                    b.advance(*groups[k])
                if all(b.active is None for b in books):
                    break
            for b in books:
                if b.active is not None and b.now<end:
                    b.advance(end)
                if b.active is not None:
                    raise ValueError("Unfinished book")
            a,b=[z.rows[0] for z in books]
            keys=["status","entry","exit","known"]
            if any(a[k]!=b[k] for k in keys) or a["status"] not in ("resolved","no_fill","unresolved"):
                raise ValueError("Asymmetric lifecycle")
            rows.append(dict(origin=t,scenario=cost.name,age=5,long_net=a["net"],
                             short_net=b["net"],**{k:a[k] for k in keys}))
    return rows


def archive(actions,arms,hold=60000):
    from scripts.build_adaptive_seasonality import ROOT,admitted_inventory,load_quotes,digest
    from scripts.entry_population import calendar,origins
    from datetime import date
    if not __debug__ or hold!=60000:
        raise ValueError("Registered historical horizon required")
    days=calendar().query("role=='discovery'").session.tolist()
    if len(days)!=111 or sorted(actions.session.unique())!=days[20:]:
        raise ValueError("Discovery dates only")
    inv=admitted_inventory()
    dest=Path.home()/"vwap-research-local"/"entry-event-ledger-v1"
    dest.mkdir(parents=True,exist_ok=True)
    files=["scripts/"+n+".py" for n in ("entry_event_ledger","entry_pair_archive",
        "build_adaptive_seasonality","strategy_support","entry_ghost_policy")]
    files+=["src/"+n+".py" for n in ("strategy_execution","adaptive_execution_labels",
        "adaptive_executable_risk","adaptive_clock","adaptive_replay")]
    hashes={f:digest(ROOT/f) for f in files}
    parts=[]
    for i,d in enumerate(days[20:],1):
        h=actions.loc[actions.session.eq(d)].sort_values("origin")
        grid=origins(date.fromisoformat(d))
        if h.origin.tolist()!=list(range(grid[0],grid[-1]+1,5000)) or h.run_id.nunique()!=1:
            raise ValueError("Unregistered grid")
        times=h.loc[h[arms].ne(0).any(axis=1),"origin"].tolist()
        if not times:
            raise ValueError("No event date. Preserve zero accounts before continuing.")
        cfg=dict(day=d,grid=h.run_id.iloc[0],times=times,hold=hold,age=5,
                 quotes=inv.at[d,"utc_sha256"],code=hashes)
        key=signature(cfg)
        def compute():
            return labels(native_quotes(*load_quotes(d,inv)),times,hold)
        x=checkpoint(dest/(key+".json"),cfg,compute)
        expected=pd.MultiIndex.from_product([times,[c.name for c in SCENARIOS]])
        if not x.set_index(["origin","scenario"]).index.equals(expected):
            raise ValueError("Lifecycle support mismatch")
        known=x.status.isin(["resolved","no_fill"])
        for name in ["long_net","short_net"]:
            if not x[name].notna().eq(known).all():
                raise ValueError("Cash support")
        x["session"],x["ledger_id"]=d,key
        parts.append(x)
        print(i,91,d,len(times),flush=True)
    return pd.concat(parts,ignore_index=True)