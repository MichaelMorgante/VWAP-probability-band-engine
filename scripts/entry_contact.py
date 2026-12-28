"""Frozen structural contact episodes from completed minutes and native bids."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_pair_archive import checkpoint
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature

# Name, boundary radius, direction relative to the initial half-plane.
LEVELS=[("centre",0,1),("green",1,1),("inside",1,-1),("orange",2,-1),("red",3,-1)]
FIELDS=["session","origin","close","centre","width","lag_ms"]


def episodes(day,ms,bid):
    h=day[FIELDS].sort_values("origin")
    ms=np.asarray(ms,np.int64)
    bid=np.asarray(bid,float)
    t=h.origin.to_numpy(np.int64)
    p,v,w=h[["close","centre","width"]].to_numpy(float).T
    fresh=h.lag_ms.between(0,5000).fillna(False).to_numpy(bool)
    if (h.session.nunique()!=1 or not np.all(np.diff(t)==60000)
            or not np.isfinite([p,v,w]).all() or (w<=0).any()
            or len(ms)!=len(bid) or not np.isfinite(bid).all()
            or (np.diff(ms)<0).any()):
        raise ValueError("Invalid contact inputs")
    idx=np.searchsorted(ms,t,side="left")
    active={}
    out=[]
    for i,end in enumerate(t):
        path=None
        if i:
            a,b=idx[i-1:i+1]
            if a<b and np.diff(np.r_[t[i-1],ms[a:b],end]).max()<=5000:
                path=np.r_[p[i-1],bid[a:b],p[i]]
        for name,k,u in LEVELS:
            r=dict(origin=int(end),level=name,state="warmup",start=None,side=0,
                   barrier=None,occ=None,eff=None,depth=None,delay=None,signal=0)
            out.append(r)
            if i<5:
                continue
            if path is None:
                prev=active.pop(name,None)
                if prev is not None:
                    r.update(prev,state="interrupted")
                else:
                    r["state"]="gap"
                continue
            if name not in active:
                s=int(np.sign(p[i-1]-v[i-1]))
                d=s*u
                B=v[i-1]+s*k*w[i-1]
                if not 0<d*(p[i-1]-B)<w[i-1]:
                    r["state"]="outside"
                    continue
                y=d*(path-B)
                hits=np.flatnonzero(y<=0)
                if not len(hits):
                    r["state"]="clear"
                    continue
                j=slice(i-5,i)
                z=d*(p[j]-v[j]-s*k*w[j])/w[j]
                approach=np.r_[p[j],path[1:hits[0]+1]]
                travel=np.abs(np.diff(approach)).sum()
                if travel<=0:
                    raise ValueError("Contact without travel")
                active[name]=dict(start=int(end),side=int(d),barrier=float(B),
                    occ=float(((z>0)&(z<1)).mean()),
                    eff=float(d*(approach[0]-approach[-1])/travel),
                    depth=float(max(0.,-y.min())/w[i-1]))
            event=active[name]
            lag=(int(end)-event["start"])//60000
            r.update(event,delay=lag)
            if event["side"]*(p[i]-event["barrier"])>0:
                r["state"]="hold" if lag==0 else "reclaim"
                if fresh[i]:
                    r["signal"]=event["side"]
                del active[name]
            else:
                r["state"]="loss" if lag==0 else "pending"
    return out


def build(geometry):
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__:
        raise RuntimeError("Checks required")
    days=calendar().query("role=='discovery'").session.tolist()
    if len(days)!=111 or days!=sorted(set(days)) or set(geometry.session)!=set(days):
        raise ValueError("Discovery calendar mismatch")
    inv=admitted_inventory()
    base=Path.home()/"vwap-research-local"/"entry-contact-v1"
    base.mkdir(parents=True,exist_ok=True)
    parts=[]
    for i,d in enumerate(days[20:],1):
        h=geometry.loc[geometry.session.eq(d)].sort_values("origin")
        grid=origins(date.fromisoformat(d))
        if h.origin.tolist()!=grid or h.geometry_id.nunique()!=1:
            raise ValueError("Bad geometry schedule")
        cfg=dict(day=d,grid=grid,geometry=h.geometry_id.iloc[0],
                 freshness=h.lag_ms.between(0,5000).fillna(False).tolist(),
                 source=inv.at[d,"utc_sha256"],code=digest(Path(__file__)),
                 loader=digest(ROOT/"scripts/build_adaptive_seasonality.py"))
        key=signature(cfg)
        def compute():
            return episodes(h,*load_quotes(d,inv)[:2])
        f=checkpoint(base/(key+".json"),cfg,compute)
        expect=pd.MultiIndex.from_product([grid,[a for a,_,_ in LEVELS]])
        if not f.set_index(["origin","level"]).index.equals(expect):
            raise ValueError("Checkpoint schedule mismatch")
        f["run_id"],f["session"]=key,d
        parts.append(f)
        if i%10==0 or i==91:
            print(i,91,d,flush=True)
    return pd.concat(parts,ignore_index=True)


def support(events):
    x=events.copy()
    x["start_event"]=x.state.isin(["hold","loss"])
    x["terminal"]=x.state.isin(["hold","reclaim"])
    x["stale"]=x.terminal & x.signal.eq(0)
    x["censored"]=x.state.isin(["loss","pending"]) & x.origin.eq(
        x.groupby(["session","level"]).origin.transform("max"))
    for k in ("hold","loss","reclaim","interrupted","gap","warmup","pending","outside","clear"):
        x[k]=x.state.eq(k)
    x["submitted_intent"]=x.signal.ne(0)
    x["occupied"]=x.submitted_intent & x.occ.gt(.5)
    x["indirect"]=x.submitted_intent & x.eff.le(.5)
    x["joint"]=x.occupied & x.indirect
    keys=["session","level","run_id"]
    tall=x.groupby(keys,as_index=False)[list(x.columns[x.columns.get_loc("start_event"):])].sum()
    if not (tall.loss==tall.reclaim+tall.interrupted+tall.censored).all():
        raise ValueError("Episode balance failure")
    return tall