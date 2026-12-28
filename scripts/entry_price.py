"""Read-only discovery ledger and past-only native price states."""
from datetime import date
from pathlib import Path
import re

import pandas as pd

from scripts.entry_pair_archive import checkpoint, check
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature
from src.adaptive_clock import PreviousQuoteGrid, SessionClock
from src.adaptive_features import CONTEXT, NativeReturns, scheduled_price_context
from src.adaptive_replay import native_quotes


def states(day, quotes, times):
    clock = SessionClock(day)
    grid = PreviousQuoteGrid(clock, step_s=1, age_limit_s=5)
    history = NativeReturns(clock, step_s=1, age_limit_s=5, native_price="bid")
    it = iter(quotes)
    q = next(it,None)
    rows = []
    for t in times:
        while grid.next_ms<=t:
            u = grid.next_ms
            while q is not None and q.timestamp_ms<=u:
                grid.observe(q)
                q = next(it,None)
            history.update(grid.publish(u))
        ctx = scheduled_price_context(history,t)
        rows.append(dict(origin=t,ready=ctx.ready,**dict(zip(CONTEXT,ctx.values))))
    return rows


def read_pair(folder,key,d,grid,source,hashes,calendar_hash):
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Invalid record name")
    path = folder/(key+".json")
    if not path.is_file():
        raise FileNotFoundError(path)
    cfg = dict(code=hashes,calendar=calendar_hash,session=d,grid=grid,
               source=source,version=1)
    if signature(cfg)!=key:
        raise ValueError("Pair provenance changed for "+d)
    def missing():
        raise RuntimeError("Missing pair file")
    x = checkpoint(path,cfg,missing)
    check(x,grid)
    return x


def assemble():
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__:
        raise RuntimeError("Archive checks required")
    tab = ROOT/"artifacts/research_tables/strategy_research"
    dates = calendar()
    path = tab/"entry_calendar.csv"
    pd.testing.assert_frame_equal(dates,pd.read_csv(path),check_dtype=False)
    dates = dates.loc[dates.role.eq("discovery"),"session"].tolist()
    records = pd.read_csv(tab/"entry_pair_counts.csv")
    if (len(dates)!=111 or set(records.session)!=set(dates)
            or not records.groupby("session").record.nunique().eq(1).all()):
        raise ValueError("Discovery record list changed")
    inv = admitted_inventory()
    local = Path.home()/"vwap-research-local"
    base = local/"entry-pairs-v1"
    cache = local/"entry-price-v1"
    cache.mkdir(parents=True,exist_ok=True)
    files = ["scripts/"+k+".py" for k in ("entry_pairs","entry_pair_archive",
        "entry_population","strategy_support","build_adaptive_seasonality")]
    files += ["src/"+k+".py" for k in ("strategy_execution","adaptive_execution_labels",
        "adaptive_executable_risk","adaptive_clock","adaptive_features","adaptive_replay")]
    hashes = {k:digest(ROOT/k) for k in files}
    out = []
    for i,d in enumerate(dates,1):
        day = date.fromisoformat(d)
        grid = origins(day)
        key = records.loc[records.session.eq(d),"record"].iloc[0]
        x = read_pair(base,key,d,grid,inv.at[d,"utc_sha256"],hashes,digest(path))
        cfg = dict(pair=key,adapter=digest(Path(__file__)),age=5)
        name = signature(cfg)
        def compute():
            return states(day,native_quotes(*load_quotes(d,inv)),grid)
        f = checkpoint(cache/(name+".json"),cfg,compute)
        if f.origin.tolist()!=grid:
            raise ValueError("Incomplete feature grid")
        g = x.loc[x.age.eq(5)].merge(f,on="origin",validate="many_to_one")
        if len(g)!=530 or (g.ready & g.status.eq("stale")).any():
            raise ValueError("Clock disagreement")
        g["session"],g["feature_id"] = d,name
        g["record"] = key
        g["block"] = (g.origin-grid[0])//3600000
        out.append(g)
        if i%10==0 or i==len(dates):
            print(i,len(dates),d,flush=True)
    return pd.concat(out,ignore_index=True)