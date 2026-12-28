"""Submitted-set comparison on the common turn direction."""
import numpy as np
import pandas as pd
from scripts.entry_corridor_accounts import attempts


def replacement(actions,price):
    key=["session","origin"]
    cols=key+["scenario","status","exit","long_net","short_net"]
    x=actions[key+["stepped","frozen"]].merge(price.loc[price.age.eq(5),cols],
                                             on=key,validate="one_to_many")
    if len(x)!=2*len(actions) or x.duplicated(key+["scenario"]).any():
        raise ValueError("Outcome support mismatch")
    if (x.frozen*x.stepped<0).any():
        raise ValueError("Opposing directions")
    out=[]
    for (d,c),g in x.groupby(["session","scenario"]):
        rows=g.sort_values("origin").to_dict("records")
        s,f=attempts(rows,"stepped"),attempts(rows,"frozen")
        r=dict(session=d,scenario=c,changed_attempts=np.nan,added=np.nan,
               removed=np.nan,displaced=np.nan)
        if s is not None and f is not None:
            intent=set(g.loc[g.stepped.ne(0),"origin"])
            r.update(changed_attempts=len(s.keys()^f.keys()),
                     added=sum(s[t] for t in s.keys()-f.keys()),
                     removed=-sum(f[t] for t in f.keys()-intent),
                     displaced=-sum(f[t] for t in (f.keys()&intent)-s.keys()))
        out.append(r)
    return pd.DataFrame(out)