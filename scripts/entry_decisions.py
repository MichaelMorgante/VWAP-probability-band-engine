"""Project completed contacts onto a supplied decision grid."""
import numpy as np
import pandas as pd
from scripts.entry_corridor_accounts import attempts

KEY=["session","origin"]
# id, lock, resolution, restriction
SPECS=[("oldS","shared","hold","all"),("oldA","shared","reclaim","all"),
       ("splitS","split","hold","all"),("splitA","split","reclaim","all"),
       ("wick","split","hold","wick"),("aligned","split","hold","aligned"),
       ("adverse","split","hold","adverse"),("lag","split","hold","previous")]
ARMS=[s[0] for s in SPECS]
PAIRS=[("splitS","oldS"),("splitA","oldA"),("aligned","lag"),
       ("aligned","wick"),("adverse","wick"),("aligned","adverse")]+[
       (k,"flat") for k in ["splitS","splitA","wick","aligned","adverse","lag"]]


def decisions(grid,resolved):
    # Input is a stream of completed records only. Never join on start.
    x=grid[KEY].sort_values(KEY).reset_index(drop=True)
    if x.duplicated().any():
        raise ValueError("Duplicate grid")
    idx=pd.MultiIndex.from_frame(x)
    e=resolved.sort_values(["session","finish"]).reset_index(drop=True)
    if (not e.result.isin(["hold","reclaim"]).all() or not e.raw.isin([-1,1]).all()
            or not e.fresh_end.eq(1).all() or not e.valid_close.eq(1).all()
            or not e.finish.ge(e.origin).all()
            or not e.finish.eq(e.origin).equals(e.result.eq("hold"))):
        raise ValueError("Invalid completed observation")
    dest=idx.get_indexer(pd.MultiIndex.from_arrays([e.session,e.finish]))
    if (dest<0).any():
        raise ValueError("Off-grid resolution")
    for lock in ("shared","split"):
        if e.loc[e[lock].eq(1)].duplicated(["session","finish"]).any():
            raise ValueError("Unregistered simultaneous proposals")
    for name,lock,kind,gate in SPECS:
        keep=e[lock].eq(1)&e.result.eq(kind)
        if gate!="all":
            keep &= e.source_wick.eq(1)
        if gate in ("aligned","adverse"):
            keep &= e.source_colour.eq(gate)
        if gate=="previous":
            q=e.loc[keep]
            previous=q.groupby("raw",sort=False).source_colour.shift()
            keep &= previous.eq("aligned").reindex(e.index,fill_value=False)
        x[name]=0
        x.loc[dest[keep.to_numpy(bool)],name]=e.loc[keep,"raw"].to_numpy(int)
    x["flat"]=0
    return x


def exposure(x,price):
    cols=KEY+["scenario","status","entry","exit","long_net","short_net"]
    z=x.merge(price.loc[price.age.eq(5),cols],on=KEY,validate="one_to_many")
    if len(z)!=2*len(x) or z.duplicated(KEY+["scenario"]).any():
        raise ValueError("Exposure support")
    rows=[]
    for (day,c),g in z.groupby(["session","scenario"]):
        records=g.sort_values("origin").to_dict("records")
        for k in ["wick","aligned","adverse","lag"]:
            a=attempts(records,k)
            seconds=np.nan
            if a is not None:
                held=[(r["exit"]-r["entry"])/1000 for r in records
                      if r["origin"] in a and r["status"]=="resolved"]
                if not np.isfinite(held).all() or any(s<0 for s in held):
                    raise ValueError("Invalid fill duration")
                seconds=sum(held)
            rows.append(dict(session=day,scenario=c,policy=k,held_s=seconds,
                             proposals=int(g[k].ne(0).sum())))
    return pd.DataFrame(rows)