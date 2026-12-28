"""Outcome-blind native ghost publications with complete cutoff groups."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_pair_archive import checkpoint
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature
from src.adaptive_clock import PreviousQuoteGrid, SessionClock
from src.adaptive_geometry import LocalState
from src.adaptive_occupancy import ARCHIVE, occupancy_at, load_occupancy_releases
from src.adaptive_replay import native_quotes

LEVELS=["lo3","lo2","lo1","hi1","hi2","hi3"]


def publish(clock,quotes,releases,start,last):
    grid=PreviousQuoteGrid(clock,step_s=5,age_limit_s=5)
    local=LocalState(clock)
    it=iter(quotes)
    q=next(it,None)
    out=[]
    while grid.next_ms<=last:
        t=grid.next_ms
        count=0
        low=high=None
        while q is not None and q.timestamp_ms<=t:
            grid.observe(q)
            m=q.midpoint
            low=m if low is None else min(low,m)
            high=m if high is None else max(high,m)
            count+=1
            q=next(it,None)
        s=grid.publish(t)
        g=local.update(s)
        if t<start-60000:
            continue
        o=occupancy_at(g,releases)
        r=o.release
        if r and not r.latest_training_session<r.effective<=clock.session:
            raise ValueError("Noncausal release")
        row=dict(origin=t,segment=s.segment,ready=g.ready,valid=s.valid,
                 route=o.status,release=r.effective.isoformat() if r else "none",
                 low=low,high=high,updates=count,mid=g.midpoint,centre=g.centre,
                 width=g.width,spread=None,age_ms=None,**dict.fromkeys(LEVELS))
        if s.valid:
            row.update(spread=s.quote.ask-s.quote.bid,age_ms=t-s.quote.timestamp_ms)
        if g.ready:
            row.update(zip(LEVELS,o.levels))
        out.append(row)
    return out


def sessions():
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__:
        raise RuntimeError("Use normal Python")
    roles=calendar()
    base=ROOT/"artifacts/research_tables/strategy_research"
    pd.testing.assert_frame_equal(roles,pd.read_csv(base/"entry_calendar.csv"),check_dtype=False)
    days=roles.query("role=='discovery'").session.tolist()
    if len(days)!=111 or days!=sorted(set(days)):
        raise ValueError("Discovery calendar")
    inv=admitted_inventory()
    releases=load_occupancy_releases(ROOT/ARCHIVE)
    files=[ARCHIVE,"scripts/entry_ghost_grid.py","scripts/build_adaptive_seasonality.py",
           "scripts/entry_population.py","scripts/entry_pair_archive.py"]
    files+=["src/adaptive_"+k+".py" for k in ("clock","geometry","occupancy","replay")]
    hashes={k:digest(ROOT/k) for k in files}
    dest=Path.home()/"vwap-research-local"/"entry-ghost-grid-v1"
    dest.mkdir(parents=True,exist_ok=True)
    for i,d in enumerate(days[20:],1):
        day=date.fromisoformat(d)
        grid=origins(day)
        start,last=grid[0],grid[-1]
        cfg=dict(day=d,start=start,last=last,context=60000,step=5000,age=5000,
                 code=hashes,source=inv.at[d,"utc_sha256"])
        key=signature(cfg)
        def compute():
            return publish(SessionClock(day),native_quotes(*load_quotes(d,inv)),
                           releases,start,last)
        x=checkpoint(dest/(key+".json"),cfg,compute)
        if x.origin.tolist()!=list(range(start-60000,last+1,5000)):
            raise ValueError("Grid mismatch")
        x["session"],x["run_id"],x["in_sample"]=d,key,x.origin.ge(start)
        if i%10==0 or i==91:
            print(i,91,d,flush=True)
        yield x