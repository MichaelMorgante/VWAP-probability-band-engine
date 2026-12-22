"""Fixed ghost policies on a supplied publication grid. No reward inputs."""
import numpy as np
import pandas as pd
from scripts.entry_ghost_events import transitions

ARMS=["outOld","outNow","outLag","wide","wideLag","inOld","inNow","reject"]
PAIRS=[("outNow","outOld"),("inNow","inOld"),("wide","outNow"),
       ("outNow","outLag"),("wide","wideLag")]+[(k,"flat") for k in ARMS]


def project(grid,events):
    x=grid[["session","origin"]].sort_values(["session","origin"]).reset_index(drop=True)
    if x.duplicated().any() or not x.session.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered grid")
    a=events.loc[events.level.isin(["hi1","lo1"])].copy()
    if a.duplicated(["session","origin","level"]).any():
        raise ValueError("Duplicate level")
    a["side"]=np.where(a.level.eq("hi1"),1,-1)
    out=a.orientation.eq("out")
    inward=a.orientation.eq("in")
    old=a.kind.isin(["both","fixed_only"])
    new=a.kind.isin(["both","updated_only"])
    if (out&new&~old).any() or (inward&old&~new).any():
        raise ValueError("Unexpected nesting")
    masks={"outOld":out&old,"outNow":out&new,"wide":out&new&a.clean,
           "inOld":inward&old,"inNow":inward&new,
           "reject":out&a.kind.eq("excursion")&a.fixed.lt(0)&a.updated.lt(0)}
    idx=pd.MultiIndex.from_frame(x)
    for name,mask in masks.items():
        q=a.loc[mask,["session","origin","side"]]
        pos=idx.get_indexer(pd.MultiIndex.from_frame(q[["session","origin"]]))
        if (pos<0).any():
            raise ValueError("Event outside grid")
        votes=np.bincount(pos,weights=q.side.to_numpy(float),minlength=len(x))
        x[name+"_conflict"]=np.bincount(pos,minlength=len(x))>1
        x[name]=np.sign(votes).astype(int)*(1 if name in ("outOld","outNow","wide") else -1)
    for parent,child,lag in [("outOld","outNow","outLag"),("outNow","wide","wideLag")]:
        if not (x[child].eq(0)|x[child].eq(x[parent])).all():
            raise ValueError("Unexpected proposal conflict")
        x[lag]=0
        for d in [-1,1]:
            ids=x.index[x[parent].eq(d)]
            bits=x.loc[ids,child].eq(d)
            x.loc[ids,lag]=bits.shift(fill_value=False).astype(int).to_numpy()*d
    x["flat"]=0
    return x


def build(days):
    grids,events=[],[]
    for h in days:
        grids.append(h.loc[h.in_sample,["session","origin","run_id","route"]])
        a=transitions(h)
        events.append(a.loc[a.level.isin(["hi1","lo1"])&a.kind.ne("clear"),
            ["session","origin","level","orientation","kind","clean","fixed","updated"]])
    grid=pd.concat(grids,ignore_index=True)
    actions=project(grid,pd.concat(events,ignore_index=True))
    return actions.merge(grid,on=["session","origin"],validate="one_to_one")