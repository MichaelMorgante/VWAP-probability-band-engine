"""Fixed prior-interval proposals and opportunity cost of a veto."""
import numpy as np
import pandas as pd
from scripts.entry_corridor import RULES
from scripts.entry_price_policy import account

KEY=["session","origin"]
PAIRS=[("relative","outward"),("translated","outward"),("relative","translated"),
       ("confirmed","relative"),("outward","flat"),("relative","flat"),("confirmed","flat")]


def attempts(rows,rule):
    free=-1
    taken={}
    for x in rows:
        t=x["origin"]
        if not x[rule] or t<free:
            continue
        if x["status"]=="unresolved":
            return None
        free=int(x["exit"]) if x["status"]=="resolved" else t+5000
        taken[t]=float(x["long_net"] if x[rule]==1 else x["short_net"])
    return taken


def score(panel,price):
    labels=price.loc[price.age.eq(5),KEY+["scenario","status","exit","long_net","short_net"]]
    if labels.duplicated(KEY+["scenario"]).any() or panel.duplicated(KEY).any():
        raise ValueError("Duplicate source")
    z=labels.merge(panel[KEY+RULES],on=KEY,validate="many_to_one")
    if len(z)!=2*len(panel) or set(z.scenario)!={"quote","stress"}:
        raise ValueError("Scenario support mismatch")
    z["flat"]=0
    days=[]
    contrasts=[]
    for (d,c),g in z.groupby(["session","scenario"]):
        g=g.sort_values("origin")
        rows=g.to_dict("records")
        info=dict(session=d,scenario=c,mode="full")
        ac={}
        booked={}
        for k in [*RULES,"flat"]:
            a=account(g,k)
            take=attempts(rows,k)
            if a["unknown"]!=(take is None):
                raise ValueError("Unknown inventory mismatch")
            if take is not None and (len(take)!=a["attempts"] or
                    not np.isclose(sum(take.values()),a["points"],rtol=0,atol=1e-8)):
                raise ValueError("Cash mismatch")
            days.append(dict(**info,**a))
            ac[k],booked[k]=a,take
        for child,parent in PAIRS:
            delta=ac[child]["points"]-ac[parent]["points"]
            b,p=booked[child],booked[parent]
            row=dict(**info,contrast=child+"-"+parent,delta=delta,
                     removed=np.nan,added=np.nan,displaced=np.nan)
            if b is not None and p is not None:
                intent=set(g.loc[g[child].ne(0),"origin"])
                removed=-sum(p[t] for t in p.keys()-intent)
                displaced=-sum(p[t] for t in (p.keys()&intent)-b.keys())
                added=sum(b[t] for t in b.keys()-p.keys())
                if not np.isclose(delta,removed+displaced+added,rtol=0,atol=1e-8):
                    raise ValueError("Different directions or unbalanced attribution")
                row.update(removed=removed,displaced=displaced,added=added)
            contrasts.append(row)
    return pd.DataFrame(days),pd.DataFrame(contrasts)