"""Independent accounts for structural contact and first-return proposals."""
import numpy as np
import pandas as pd
from scripts.entry_corridor_accounts import attempts
from scripts.entry_contact import LEVELS
from scripts.entry_price_policy import account

KEY=["session","origin"]
PARTS=[a+"_"+b for a,_,_ in LEVELS for b in ("hold","reclaim")]
ARMS=PARTS+["pooled","occupied","indirect","joint"]
PAIRS=[(k,"flat") for k in ARMS]+[(k,"pooled") for k in ARMS[-3:]]


def proposals(events):
    if events.duplicated(KEY+["level"]).any() or not events.signal.isin([-1,0,1]).all():
        raise ValueError("Bad source")
    e=events.loc[events.signal.ne(0)]
    if (not e.state.isin(["hold","reclaim"]).all() or not e.side.eq(e.signal).all()
            or not e.occ.between(0,1).all() or not e.eff.abs().le(1+1e-10).all()):
        raise ValueError("Invalid event")
    wide=events.pivot(index=KEY,columns="level",values="signal")
    if set(wide)!=set(a for a,_,_ in LEVELS) or wide.isna().any().any():
        raise ValueError("Incomplete source")
    x=pd.DataFrame(index=wide.index)
    for name,_,_ in LEVELS:
        g=events.loc[events.level.eq(name)].set_index(KEY).reindex(x.index)
        for kind in ("hold","reclaim"):
            x[name+"_"+kind]=g.signal.where(g.state.eq(kind),0)
        if name=="green":
            x["pooled"]=g.signal
            x["occupied"]=g.signal.where(g.occ.gt(.5),0)
            x["indirect"]=g.signal.where(g.eff.le(.5),0)
            x["joint"]=g.signal.where(g.occ.gt(.5)&g.eff.le(.5),0)
    x["flat"]=0
    return x.reset_index()


def score(actions,price):
    return score_family(actions,price,ARMS,PAIRS)


def score_family(actions,price,arms,pairs):
    cols=KEY+["scenario","status","exit","long_net","short_net"]
    labels=price.loc[price.age.eq(5),cols]
    if labels.duplicated(KEY+["scenario"]).any():
        raise ValueError("Duplicate label")
    z=actions[KEY+arms+["flat"]].merge(labels,on=KEY,validate="one_to_many")
    if len(z)!=2*len(actions) or set(z.scenario)!={"quote","stress"}:
        raise ValueError("Missing scenario")
    books=[]
    daily=[]
    for (d,c),g in z.groupby(["session","scenario"]):
        info=dict(session=d,scenario=c,mode="full")
        cash={}
        rows=g.sort_values("origin").to_dict("records")
        drag={r["origin"]:-(r["long_net"]+r["short_net"])/2 for r in rows
              if r["status"] in ("resolved","no_fill")}
        for k in arms+["flat"]:
            a=account(g,k)
            if a["attempts"]+a["blocked"]!=int(g[k].ne(0).sum()):
                raise ValueError("Missing intent")
            taken=attempts(rows,k)
            if a["unknown"]!=(taken is None):
                raise ValueError("Unknown account discrepancy")
            cost=np.nan
            if taken is not None:
                if len(taken)!=a["attempts"] or not np.isclose(
                        sum(taken.values()),a["points"],atol=1e-8,rtol=0):
                    raise ValueError("Trade set discrepancy")
                cost=sum(drag[t] for t in taken)
            values=np.array([a["points"],a["points"]+cost,cost])
            books.append(dict(**info,**a,directional=values[1],drag=cost))
            cash[k]=values
        for k,p in pairs:
            delta,directional,cost=cash[k]-cash[p]
            daily.append(dict(**info,contrast=k+"-"+p,delta=delta,
                directional=directional,drag=cost,
                changed=int(g[k].ne(g[p]).sum())))
    return pd.DataFrame(books),pd.DataFrame(daily)