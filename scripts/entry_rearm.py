"""Green source and resolution records for support studies only."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_contact import episodes, FIELDS
from scripts.entry_pair_archive import checkpoint
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature


def candle(p,d,B,W):
    o,c=float(p[0]),float(p[-1])
    lo,hi=float(min(p)),float(max(p))
    r=hi-lo
    u,v=d*(o-B),d*(c-B)
    worst=min(d*(lo-B),d*(hi-B))
    return dict(colour="aligned" if v>u else "adverse" if v<u else "doji",
        opens="through" if u<0 else "at" if u==0 else "safe",
        cross=int(u*v<0),wick=int(min(u,v)>0 and worst<=0),
        body=(v-u)/r if r else None,
        location=((c-lo) if d==1 else (hi-c))/r if r else None,
        penetration=max(0.,-worst)/W,clearance=v/W)


def timing(ms,bid,d,B):
    z=d*(bid-B)
    safe=z>0
    change=np.diff(np.r_[True,safe].astype(int))
    back=np.flatnonzero(change==1)
    def duration(mask):
        hits=np.flatnonzero(mask)
        if len(hits):
            after=back[back>hits[0]]
            if len(after):
                return int(ms[after[0]]-ms[hits[0]])
        return None
    return dict(touch_ms=duration(z<=0),breach_ms=duration(z<0),
                returns=int(len(back)),breached=int((z<0).any()))


def extract(day,ms,bid):
    h=day[FIELDS].sort_values("origin")
    ms,bid=np.asarray(ms,np.int64),np.asarray(bid,float)
    ref=[r for r in episodes(h,ms,bid) if r["level"]=="green"]
    t=h.origin.to_numpy(np.int64)
    p,v,w=h[["close","centre","width"]].to_numpy(float).T
    idx=np.searchsorted(ms,t,side="left")
    fresh=h.lag_ms.between(0,5000).fillna(False).to_numpy(bool)
    out=[]
    # Every raw start has one frozen resolution, independent of admission.
    shared=None
    sides={}
    for i,end in enumerate(t):
        now=int(end)
        row=dict(origin=now,raw=0,shared=0,split=0,busy=0,other=0,
                 old_signal=ref[i]["signal"],old_state=ref[i]["state"],
                 old_start=ref[i]["start"],same=0,extra=0,lost=0)
        out.append(row)
        if i<5:
            continue
        a,b=idx[i-1:i+1]
        if a==b or np.diff(np.r_[t[i-1],ms[a:b],end]).max()>5000:
            for event in sides.values():
                event.update(result="interrupted",finish=now)
            if shared is not None:
                shared.update(result="interrupted",finish=now)
            shared=None
            sides.clear()
            continue
        d=int(np.sign(p[i-1]-v[i-1]))
        W=float(w[i-1])
        B=float(v[i-1]+d*W)
        q=bid[a:b]
        if (0<d*(p[i-1]-B)<W and
                min((d*(q-B)).min(),d*(p[i]-B))<=0):
            old=shared is None
            new=d not in sides
            row.update(raw=d,shared=int(old),split=int(new),
                busy=int(not old),other=int(not old and shared["raw"]!=d),
                same=int(old and new),extra=int(new and not old),lost=int(old and not new),
                side_block=int(not new),parallel=int(new and -d in sides))
            if old or new:
                row.update(barrier=B,width=W,index=i,result="censored",finish=None,
                           valid_close=int(q[-1]==p[i]),fresh_end=0)
                row.update({"source_"+k:x for k,x in candle(q,d,B,W).items()})
                row["open_jump"]=float(d*(q[0]-p[i-1])/W)
                if old:
                    shared=row
                if new:
                    sides[d]=row
        # Start decisions use the locks at the beginning of this interval.
        live={r["origin"]:r for r in sides.values()}
        if shared is not None:
            live[shared["origin"]]=shared
        for event in live.values():
            side=event["raw"]
            level=event["barrier"]
            event["valid_close"]*=int(q[-1]==p[i])
            if side*(p[i]-level)<=0:
                continue
            j=event["index"]
            event.update(finish=now,result="hold" if j==i else "reclaim",
                         fresh_end=int(fresh[i]))
            event.update({"end_"+k:x for k,x in candle(q,side,level,event["width"]).items()})
            sl=slice(idx[j-1],b)
            event.update(timing(ms[sl],bid[sl],side,level))
            if shared is event:
                shared=None
            if sides.get(side) is event:
                del sides[side]
    return out


def build(geometry):
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__:
        raise RuntimeError("Checks required")
    days=calendar().query("role=='discovery'").session.tolist()
    if len(days)!=111 or days!=sorted(set(days)) or set(geometry.session)!=set(days):
        raise ValueError("Discovery calendar mismatch")
    inv=admitted_inventory()
    base=Path.home()/"vwap-research-local"/"entry-rearm-v1"
    base.mkdir(parents=True,exist_ok=True)
    parts=[]
    for i,d in enumerate(days[20:],1):
        h=geometry.loc[geometry.session.eq(d)].sort_values("origin")
        grid=origins(date.fromisoformat(d))
        if h.origin.tolist()!=grid or h.geometry_id.nunique()!=1:
            raise ValueError("Bad geometry schedule")
        cfg=dict(benchmark=digest(ROOT/"scripts/entry_contact.py"),day=d,grid=grid,geometry=h.geometry_id.iloc[0],
                 freshness=h.lag_ms.between(0,5000).fillna(False).tolist(),
                 source=inv.at[d,"utc_sha256"],code=digest(Path(__file__)),
                 loader=digest(ROOT/"scripts/build_adaptive_seasonality.py"))
        key=signature(cfg)
        def compute():
            return extract(h,*load_quotes(d,inv)[:2])
        f=checkpoint(base/(key+".json"),cfg,compute)
        if f.origin.tolist()!=grid:
            raise ValueError("Checkpoint schedule mismatch")
        f["run_id"],f["session"]=key,d
        parts.append(f)
        if i%10==0 or i==91:
            print(i,91,d,flush=True)
    return pd.concat(parts,ignore_index=True)


def reconcile(rows):
    x=rows.loc[rows.shared.eq(1)]
    y=rows.loc[rows.old_state.isin(["hold","loss"])]
    if x.origin.tolist()!=y.origin.tolist():
        raise ValueError("Shared starts differ")
    a=x.loc[x.result.ne("censored")]
    b=rows.loc[rows.old_state.isin(["hold","reclaim","interrupted"])]
    expected=list(zip(b.old_start,b.origin,b.old_state,b.old_signal))
    actual=list(zip(a.origin,a.finish,a.result,a.raw*a.fresh_end))
    if expected!=actual:
        raise ValueError("Shared resolutions differ")