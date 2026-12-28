"""Fixed prior structural intervals. No fitted forecasts or future outcomes."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_pair_archive import checkpoint
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature

FIELDS=["session","origin","close","centre","width","price_move","translation",
        "expansion","ghost_window","ghost_occ"]
RULES=["outward","translated","relative","confirmed"]


def classify(day,ms,bid):
    h=day[FIELDS].sort_values("origin").reset_index(drop=True)
    ms=np.asarray(ms,dtype=np.int64)
    bid=np.asarray(bid,float)
    if (len(ms)!=len(bid) or not len(ms) or not np.isfinite(bid).all()
            or np.any(np.diff(ms)<0) or h.session.nunique()!=1 or
            not h.origin.diff().dropna().eq(60000).all()):
        raise ValueError("Invalid native stream or grid")
    rows=[]
    for i,r in enumerate(h.itertuples(index=False)):
        t=int(r.origin)
        x=dict(origin=t,reason="no_prior",lane=-1,d=0,move=None,centre_part=None,
               width_part=None,ghost_vote=0,**dict.fromkeys(RULES,0))
        rows.append(x)
        if i==0:
            continue
        prev=h.iloc[i-1]
        a,b=np.searchsorted(ms,[t-60000,t],side="left")
        if a==b:
            x["reason"]="empty"
            continue
        stamps=ms[a:b]
        if np.diff(np.r_[t-60000,stamps,t]).max()>5000:
            x["reason"]="gap"
            continue
        v,w=float(prev.centre),float(prev.width)
        if (not np.isfinite([v,w,prev.close,r.close,r.width,r.centre]).all() or w<=0
                or not np.allclose([r.price_move,r.translation,r.expansion],
                   [r.close-prev.close,r.centre-v,r.width-w],atol=1e-8,rtol=0)):
            raise ValueError("Structural motion mismatch")
        d=int(np.sign(prev.close-v))
        distance=d*prev.close
        k=next((j for j in range(3) if d*v+j*w<distance<d*v+(j+1)*w),None)
        if k is None:
            x["reason"]="outside_or_edge"
            continue
        path=d*np.r_[prev.close,bid[a:b],r.close]
        if path.min()<=d*v+k*w or path.max()>=d*v+(k+1)*w:
            x["reason"]="touch_or_cross"
            continue
        m=d*r.price_move
        c=d*r.translation
        e=(k+1)*r.expansion
        x.update(lane=int(k),d=d,move=float(m),centre_part=float(c),width_part=float(e))
        if not r.ghost_window or pd.isna(r.ghost_occ):
            x["reason"]="no_history"
            continue
        if not -1<=r.ghost_occ<=1:
            raise ValueError("Occupation outside support")
        x.update(reason="eligible",ghost_vote=int(np.sign(d*r.ghost_occ)))
        if m>0:
            x["outward"]=d
            x["translated"]=d if m-c>0 else 0
            x["relative"]=d if m-c-e>0 else 0
            x["confirmed"]=d if x["relative"] and x["ghost_vote"]>0 else 0
    return rows


def extract_all(geometry):
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__:
        raise RuntimeError("Archive checks required")
    days=calendar().query("role=='discovery'").session.tolist()
    if len(days)!=111 or set(geometry.session)!=set(days):
        raise ValueError("Discovery dates only")
    inv=admitted_inventory()
    root=Path.home()/"vwap-research-local"/"entry-corridor-v1"
    root.mkdir(parents=True,exist_ok=True)
    outputs=[]
    for i,d in enumerate(days,1):
        h=geometry.loc[geometry.session.eq(d)].sort_values("origin")
        times=origins(date.fromisoformat(d))
        if h.origin.tolist()!=times or h.geometry_id.nunique()!=1:
            raise ValueError("Incomplete session")
        cfg=dict(day=d,grid=times,geometry=h.geometry_id.iloc[0],source=inv.at[d,"utc_sha256"],
                 code=digest(Path(__file__)),loader=digest(ROOT/"scripts/build_adaptive_seasonality.py"))
        key=signature(cfg)
        def compute():
            ms,bid,_=load_quotes(d,inv)
            return classify(h,ms,bid)
        x=checkpoint(root/(key+".json"),cfg,compute)
        if x.origin.tolist()!=times or not x[RULES].isin([-1,0,1]).all().all():
            raise ValueError("Bad corridor checkpoint")
        x["session"],x["run_id"]=d,key
        outputs.append(x)
        if i%10==0 or i==111:
            print(i,111,d,flush=True)
    return pd.concat(outputs,ignore_index=True)