"""Expanding matched-support local action estimates. Discovery only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scripts.entry_geometry import PRICE, SOLID, GHOST
from scripts.entry_pair_archive import checkpoint
from scripts.strategy_support import digest as signature

KEY=["session","origin"]
ARMS=["P","PS","PG","PSG"]
FEATURES=KEY+["ready","ghost_window"]+PRICE+SOLID+GHOST


def predict(train, now):
    if (list(now)!=FEATURES or now.session.nunique()!=1 or train.empty
            or train.session.max()>=now.session.iloc[0]):
        raise ValueError("Require earlier history and a single feature-only day")
    h=train.loc[train.ready & train.ghost_window & train.lag_ms.le(5000)].copy()
    known=h.status.isin(["resolved","no_fill"])
    past=h.loc[known]
    if past.session.nunique()<10:
        raise ValueError("Insufficient represented training sessions")
    y=past[["direction","drag"]].to_numpy(float)
    if not np.isfinite(y).all() or (y[:,1]<0).any():
        raise ValueError("Invalid known pairs")
    sz=past.groupby("session").origin.transform("size").to_numpy(float)
    starts=np.flatnonzero(~past.session.duplicated().to_numpy())
    if not past.session.is_monotonic_increasing:
        raise ValueError("Session order")
    out=now[KEY].copy().reset_index(drop=True)
    valid=(now.ready & now.lag_ms.le(5000)).to_numpy(bool)
    joint=valid & now.ghost_window.to_numpy(bool)
    out["joint"]=joint
    out["interior"]=now.solid_z.abs().lt(1).to_numpy()
    for arm in ARMS:
        out[arm]=0
        for k in ("mu","cost","ess"):
            out[arm+"_"+k]=np.nan
    def scale(cols):
        a=h[cols].to_numpy(float)
        if not np.isfinite(a).all():
            raise ValueError("Incomplete training support")
        std=a.std(axis=0)
        if np.any(std<=1e-10):
            raise ValueError("Degenerate historical coordinate")
        return a.mean(axis=0),std
    blocks=[PRICE,SOLID,GHOST]
    stats=[scale(cols) for cols in blocks]
    def values(f,i):
        m,s=stats[i]
        z=(f[blocks[i]].to_numpy(float)-m)/s
        if not np.isfinite(z).all():
            raise ValueError("Missing scoring coordinate")
        return np.clip(z,-4,4)
    ref=[values(past,i) for i in range(3)]
    for mask,arms in ((joint,ARMS),(valid & ~joint,["P"])):
        ids=np.flatnonzero(mask)
        for j in range(0,len(ids),32):
            ix=ids[j:j+32]
            def distance(i):
                return cdist(values(now.iloc[ix],i),ref[i],"sqeuclidean")/len(blocks[i])
            p=distance(0)
            if len(arms)>1:
                s,g=distance(1),distance(2)
            for arm in arms:
                d=p.copy()
                if "S" in arm:
                    d+=s
                if "G" in arm:
                    d+=g
                w=np.exp(-2*(d-d.min(axis=1,keepdims=True)))/sz
                w/=w.sum(axis=1,keepdims=True)
                mu,fee=np.einsum("ij,jk->ik",w,y).T
                mass=np.add.reduceat(w,starts,axis=1)
                out.loc[ix,arm+"_ess"]=1/(mass**2).sum(axis=1)
                out.loc[ix,arm+"_mu"]=mu
                out.loc[ix,arm+"_cost"]=fee
                out.loc[ix,arm]=np.where(np.abs(mu)>fee,np.sign(mu),0).astype(int)
    for arm in ARMS[1:]:
        out.loc[~joint,arm]=out.loc[~joint,"P"]
    return out


def expanding(geom,price):
    from scripts.build_adaptive_seasonality import digest
    from scripts.entry_population import calendar
    roles=calendar()
    days=roles.loc[roles.role.eq("discovery"),"session"].tolist()
    if len(days)!=111 or set(geom.session)!=set(days) or set(price.session)!=set(days):
        raise ValueError("Discovery dates only")
    stress=price.loc[price.scenario.eq("stress") & price.age.eq(5)]
    z=geom[FEATURES+["geometry_id"]].merge(stress[KEY+["record","feature_id",
        "status","direction","drag"]],on=KEY,validate="one_to_one").sort_values(KEY)
    if len(z)!=29415 or not z.groupby("session").size().eq(265).all():
        raise ValueError("Broken origin grid")
    ids=z.groupby("session")[["record","feature_id","geometry_id"]].first()
    folder=Path.home()/"vwap-research-local"/"entry-kernel-v1"
    folder.mkdir(parents=True,exist_ok=True)
    source=digest(Path(__file__))
    output=[]
    for i,d in enumerate(days[20:],20):
        cfg=dict(version=1,script=source,day=d,inputs=ids.loc[days[:i+1]].to_dict("index"))
        key=signature(cfg)
        now=z.loc[z.session.eq(d),FEATURES]
        def compute():
            a=predict(z.loc[z.session<d],now)
            return a.astype(object).where(a.notna(),None).to_dict("records")
        a=checkpoint(folder/(key+".json"),cfg,compute)
        if (a.origin.tolist()!=now.origin.tolist() or not a.session.eq(d).all()
                or not a[ARMS].isin([-1,0,1]).all().all()):
            raise ValueError("Invalid decision cache")
        a["run_id"]=key
        output.append(a)
        if len(output)%10==0 or i==110:
            print(len(output),91,d,flush=True)
    return pd.concat(output,ignore_index=True)