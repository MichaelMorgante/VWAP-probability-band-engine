"""Transition support, independent of reward and trade direction."""
import numpy as np
import pandas as pd
from scripts.entry_ghost_grid import LEVELS

KINDS=["both","fixed_only","updated_only","excursion","clear"]


def transitions(x):
    if (x.session.nunique()!=1 or not x.origin.diff().dropna().eq(5000).all()
            or x.index.tolist()!=list(range(len(x)))):
        raise ValueError("One ordered grid required")
    prev=x.shift()
    valid=(x.ready & x.ready.shift(fill_value=False) & x.segment.eq(prev.segment)
           & x.route.eq(prev.route) & x.release.eq(prev.release))
    t0=x.loc[x.in_sample,"origin"].iloc[0]
    out=[]
    for level in LEVELS:
        sign=1 if level.startswith("hi") else -1
        y=sign*(x.mid-x[level])
        z=y.shift()
        eligible=valid & z.ne(0) & x.in_sample
        side=np.sign(z)
        # Orientation toward the opposite side of the previous boundary.
        d=-sign*side
        move=d*(x.mid-prev.mid)
        translation=d*(x.centre-prev.centre)
        mult=(prev[level]-prev.centre)/prev.width
        scale=d*mult*(x.width-prev.width)
        fixed=d*(x.mid-prev[level])
        updated=d*(x.mid-x[level])
        if not np.allclose((fixed-translation-scale)[eligible],updated[eligible],
                           rtol=0,atol=1e-8):
            raise ValueError("Motion identity")
        extreme=x.high.where(d.gt(0),x.low)
        touched=x.updates.gt(0)&(d*(extreme-prev[level])).ge(0)
        f,u=fixed.gt(0),updated.gt(0)
        kind=np.select([f&u,f,u,touched],KINDS[:4],default="clear")
        if (eligible & f & ~touched).any():
            raise ValueError("Missing observed fixed passage")
        prior=(valid.shift(fill_value=False).rolling(11).sum().eq(11)&valid)
        count=y.gt(0).astype(int).shift().rolling(12).sum()
        occ=(count/12).where(prior)
        r=pd.DataFrame(dict(session=x.session,origin=x.origin,level=level,route=x.route,
            segment=x.segment,kind=kind,orientation=np.where(z.lt(0),"out","in"),
            move=move,translation=translation,scale=scale,fixed=fixed,updated=updated,
            old_touch=touched,clean=updated.gt(x.spread/2),prior_full=prior,
            persistent=prior & ((side.gt(0)&count.eq(12))|(side.lt(0)&count.eq(0))),
            occupation=occ,no_update=x.updates.eq(0),at_minute=(x.origin-t0)%60000==0,
            fixed_equal=fixed.eq(0),updated_equal=updated.eq(0)))
        out.append(r.loc[eligible])
    return pd.concat(out,ignore_index=True)


def summarise(x):
    a=transitions(x)
    a["off_minute"]=~a.at_minute
    groups=["session","level","orientation","kind"]
    table=a.groupby(groups,as_index=False).agg(
        n=("origin","size"),clean=("clean","sum"),off_minute=("off_minute","sum"),
        no_update=("no_update","sum"),prior_full=("prior_full","sum"),
        persistent=("persistent","sum"),fixed_equal=("fixed_equal","sum"),
        updated_equal=("updated_equal","sum"),old_touch=("old_touch","sum"),
        move=("move","median"),translation=("translation","median"),
        scale=("scale","median"),occupancy=("occupation","median"))
    times=x.loc[x.in_sample,"origin"]
    stats=[]
    for name,mask in [("endpoint",a.kind.isin(KINDS[:3])),
                      ("excursion",a.kind.eq("excursion")),
                      ("clean",a.clean)]:
        events=a.loc[mask]
        h=events.groupby("origin").size().reindex(times,fill_value=0)
        stats.append(dict(session=x.session.iloc[0],family=name,
            levels=int(h.sum()),times=int(h.gt(0).sum()),multiple=int(h.gt(1).sum()),
            adjacent=int((h.gt(0)&h.shift(fill_value=0).gt(0)).sum()),
            max_levels=int(h.max())))
    return table,pd.DataFrame(stats)