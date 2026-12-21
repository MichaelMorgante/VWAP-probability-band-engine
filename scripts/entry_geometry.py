"""Minute states with strictly prior occupation from the native geometry classes."""
from collections import deque
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.entry_pair_archive import checkpoint
from scripts.entry_population import origins, calendar
from scripts.strategy_support import digest as signature
from src.adaptive_clock import PreviousQuoteGrid, SessionClock
from src.adaptive_geometry import StructuralState, LocalState
from src.adaptive_occupancy import occupancy_at
from src.adaptive_replay import native_quotes


def zone(p,levels):
    return int(p>levels[3])-int(p<levels[2])


def extract(c,quotes,bars,times):
    clock=SessionClock(c.session)
    grid=PreviousQuoteGrid(clock,step_s=5,age_limit_s=5)
    solid,local=StructuralState(clock),LocalState(clock)
    it=iter(quotes)
    q=next(it,None)
    candles=iter(bars)
    sh,gh=deque(maxlen=5),deque(maxlen=60)
    rows=[]
    wanted=set(times)
    while grid.next_ms<=times[-1]:
        t=grid.next_ms
        while q is not None and q.timestamp_ms<=t:
            grid.observe(q)
            q=next(it,None)
        g=local.update(grid.publish(t))
        occ=occupancy_at(g,c.occupancy)
        if t>clock.context_ms and t%60000==0:
            s=solid.update(next(candles),as_of_ms=t)
            if t in wanted:
                if len(sh)!=5 or not all(p.post_anchor for p in sh):
                    raise ValueError("Missing structural history")
                prev=sh[-1]
                valid=g.ready and len(gh)==60 and all(
                    p.ready and p.segment==g.segment for p,_ in gh)
                r=dict(origin=t,close=s.close,centre=s.reference,width=s.width,
                       price_move=s.close-prev.close,translation=s.delta_reference,
                       expansion=s.delta_width,solid_z=s.signed_displacement,
                       solid_occ=sum(zone(p.close,p.levels) for p in sh)/5,
                       ghost_centre=g.centre,ghost_mid=g.midpoint,ghost_now=g.ready,ghost_window=valid,route=occ.status,
                       ghost_z=None,ghost_occ=None,ghost_move=None,
                       ghost_translation=None,ghost_expansion=None)
                if valid:
                    old=gh[-12][0]
                    r.update(ghost_z=g.signed_displacement,
                        ghost_occ=sum(zone(p.midpoint,levels) for p,levels in gh)/60,
                        ghost_move=g.midpoint-old.midpoint,
                        ghost_translation=g.centre-old.centre,
                        ghost_expansion=g.width-old.width)
                rows.append(r)
            sh.append(s)
        gh.append((g,occ.levels))
    if [x["origin"] for x in rows]!=times:
        raise ValueError("Incomplete geometry clock")
    return rows


def panel(price):
    from scripts.run_adaptive_archive import ROOT, archive_inputs, digest, M1_HASH, admitted_inventory
    from src.adaptive_occupancy import ARCHIVE
    if not __debug__:
        raise RuntimeError("Archive checks required")
    days=calendar().query("role=='discovery'").session.tolist()
    if len(days)!=111 or set(days)!=set(price.session):
        raise ValueError("Wrong research population")
    files=["scripts/entry_geometry.py","scripts/run_adaptive_archive.py",
           "scripts/build_adaptive_seasonality.py",ARCHIVE]
    files += ["src/adaptive_"+s+".py" for s in
              ("clock","geometry","replay","occupancy","calibration")]
    hashes={f:digest(ROOT/f) for f in files}
    inv=admitted_inventory()
    root=Path.home()/"vwap-research-local"/"entry-geometry-v1"
    root.mkdir(parents=True,exist_ok=True)
    output=[]
    for i,d in enumerate(days,1):
        day=date.fromisoformat(d)
        times=origins(day)
        cfg=dict(session=d,quotes=inv.at[d,"utc_sha256"],bars=M1_HASH,
                 times=times,age=5,hashes=hashes)
        ident=signature(cfg)
        def compute():
            c,ms,b,a,bars,_=archive_inputs(day)
            if c.session!=day or getattr(c,"candidate_id",None) is not None:
                raise ValueError("Wrong calibration")
            return extract(c,native_quotes(ms,b,a),bars,times)
        f=checkpoint(root/(ident+".json"),cfg,compute)
        if f.origin.tolist()!=times:
            raise ValueError("Calendar mismatch")
        f["session"],f["geometry_id"]=d,ident
        output.append(f)
        if i%10==0 or i==111:
            print(i,d,flush=True)
    geom=pd.concat(output,ignore_index=True)
    base=price.loc[price.scenario.eq("stress") & price.age.eq(5),
                   ["session","origin","ready","ret5","ret60","ret300","log_rv",
                    "log_spread","eff60","clock","lag_ms"]]
    x=base.merge(geom,on=["session","origin"],validate="one_to_one")
    if len(x)!=29415:
        raise ValueError("Population loss")
    return x


PRICE = ["clock","ret5","ret60","ret300","eff60","log_rv","log_spread","lag_ms"]
SOLID = ["solid_z","solid_occ","translation","expansion"]
GHOST = ["ghost_z","ghost_occ","ghost_translation","ghost_expansion"]


def diagnostics(x):
    out=[]
    for d,g in x.groupby("session"):
        for arm,extra in [("P",[]),("PS",SOLID),("PG",GHOST),("PSG",SOLID+GHOST)]:
            for population in ("available","common"):
                mask=g.ready & g.lag_ms.le(5000)
                if population=="common" or arm in ("PG","PSG"):
                    mask=mask & g.ghost_window
                h=g.loc[mask]
                cols=PRICE+extra
                a=h[cols].to_numpy(float)
                if not np.isfinite(a).all():
                    raise ValueError("Unexpected missing feature")
                std=a.std(axis=0) if len(a) else np.zeros(len(cols))
                use=std>1e-10
                rank=0
                effective=ratio=None
                if use.any():
                    z=(a[:,use]-a[:,use].mean(axis=0))/std[use]
                    sv=np.linalg.svd(z,compute_uv=False)
                    rank=int((sv>sv[0]*1e-8).sum())
                    weights=sv**2/(sv**2).sum()
                    effective=float(1/(weights@weights))
                    ratio=float(sv[-1]/sv[0]) if len(sv)==use.sum() else 0.
                out.append(dict(session=d,arm=arm,population=population,n=len(h),
                    columns=len(cols),rank=rank,effective=effective,ratio=ratio,
                    constant="|".join(k for k,u in zip(cols,use) if not u),
                    interior=int(h.solid_z.abs().lt(1).sum())))
    return pd.DataFrame(out)