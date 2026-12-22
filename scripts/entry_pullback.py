"""Two completed intervals, with the native bid path checked against both barriers."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_pair_archive import checkpoint
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature

ARMS=["turn","frozen","stepped","widen","resident","joint"]
PAIRS=[(a,"flat") for a in ARMS]+[("frozen","turn"),("stepped","turn"),
       ("stepped","frozen"),("widen","stepped"),("resident","stepped"),("joint","stepped")]
FIELDS=["session","origin","close","centre","width","lag_ms","translation","expansion"]


def classify(day,ms,bid):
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
        raise ValueError("Bad pullback inputs")
    if not np.allclose(h[["translation","expansion"]].iloc[1:].to_numpy(float),
                       np.diff(np.c_[v,w],axis=0),rtol=0,atol=1e-8):
        raise ValueError("Publication motion mismatch")
    idx=np.searchsorted(ms,t,side="left")
    paths=[None]
    for i in range(1,len(t)):
        a,b=idx[i-1:i+1]
        ok=a<b and np.diff(np.r_[t[i-1],ms[a:b],t[i]]).max()<=5000
        paths.append(np.r_[p[i-1],bid[a:b],p[i]] if ok else None)
    out=[]
    for i,end in enumerate(t):
        r=dict(origin=int(end),reason="warmup",route="none",occ=None,shift=None,
               width_change=None,fixed_gap=None,step_gap=None,**dict.fromkeys(ARMS,0))
        out.append(r)
        if i<6:
            continue
        a,b=i-2,i-1
        d=int(np.sign(p[a]-v[a]))
        B=v[a]+d*w[a]
        if not 0<d*(p[a]-B)<w[a]:
            r["reason"]="outside"
            continue
        if not (d*(p[b]-p[a])<0<d*(p[i]-p[b])):
            r["reason"]="no_turn"
            continue
        if paths[b] is None or paths[i] is None:
            r["reason"]="gap"
            continue
        if not fresh[i]:
            r["reason"]="stale"
            continue
        C=v[b]+d*w[b]
        first=(d*(paths[b]-B)).min()
        old=min(first,(d*(paths[i]-B)).min())
        new=min(first,(d*(paths[i]-C)).min())
        z=d*(p[a-4:a+1]-v[a-4:a+1])/w[a-4:a+1]
        occ=float(((z>1)&(z<2)).mean())
        dv=float(d*h.translation.iloc[b])
        dw=float(h.expansion.iloc[b])
        if not np.isclose(d*(C-B),dv+dw,atol=1e-8,rtol=0):
            raise ValueError("Boundary identity")
        route=("both" if old>0 else "step_only") if new>0 else ("fixed_only" if old>0 else "neither")
        r.update(reason="eligible",route=route,turn=d,occ=occ,shift=dv,width_change=dw,
                 fixed_gap=float(old/w[a]),step_gap=float(new/w[a]))
        if old>0:
            r["frozen"]=d
        if new>0:
            r["stepped"]=d
            r["widen"]=d if dw>0 else 0
            r["resident"]=d if occ>.5 else 0
            r["joint"]=d if dw>0 and occ>.5 else 0
    return out


def build(geometry):
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__:
        raise RuntimeError("Checks required")
    days=calendar().query("role=='discovery'").session.tolist()
    if len(days)!=111 or days!=sorted(set(days)) or set(geometry.session)!=set(days):
        raise ValueError("Discovery calendar mismatch")
    inv=admitted_inventory()
    base=Path.home()/"vwap-research-local"/"entry-pullback-v1"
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
            return classify(h,*load_quotes(d,inv)[:2])
        f=checkpoint(base/(key+".json"),cfg,compute)
        if f.origin.tolist()!=grid or not f[ARMS].isin([-1,0,1]).all().all():
            raise ValueError("Checkpoint schedule mismatch")
        f["run_id"],f["session"]=key,d
        parts.append(f)
        if i%10==0 or i==91:
            print(i,91,d,flush=True)
    return pd.concat(parts,ignore_index=True)