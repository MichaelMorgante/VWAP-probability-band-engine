"""Inward ghost events with the last completed structural publication."""
import numpy as np
import pandas as pd
from scripts.entry_ghost_events import transitions

ARMS=["inNow","toward","align","reside","joint","lagA","lagR","lagJ"]
CONTROLS=[("align","lagA"),("reside","lagR"),("joint","lagJ")]
PAIRS=[("toward","inNow"),*CONTROLS,("align","inNow"),("reside","inNow"),
       ("joint","align"),("joint","reside")]+[(k,"flat") for k in ARMS[1:5]]
KEY=["session","origin"]


def attach(q,solid):
    if (q.session.nunique()!=1 or solid.session.nunique()!=1 or
            q.session.iloc[0]!=solid.session.iloc[0] or q.origin.duplicated().any()
            or solid.origin.duplicated().any()):
        raise ValueError("Expected one unambiguous session")
    s=solid[["origin","centre","width"]].rename(columns={"origin":"stamp"})
    z=pd.merge_asof(q.sort_values("origin"),s.sort_values("stamp"),
                    left_on="origin",right_on="stamp",direction="backward",
                    tolerance=59999,allow_exact_matches=True)
    if (not np.isfinite(z[["stamp","centre","width","mid"]]).all().all()
            or not z.width.gt(0).all() or not z.inNow.isin([-1,1]).all()):
        raise ValueError("Missing or invalid publication")
    z["age"]=z.origin-z.stamp
    z["gap"]=z.inNow*(z.centre-z.mid)/z.width
    return z


def source(h,solid):
    a=transitions(h)
    a=a.loc[a.level.isin(["lo1","hi1"]) & a.orientation.eq("in") &
            a.kind.isin(["both","updated_only"])].copy()
    a["inNow"]=np.where(a.level.eq("lo1"),1,-1)
    # The published parent had no conflicting inward votes.
    q=a[KEY+["inNow","kind","prior_full","occupation"]].merge(
        h[KEY+["mid","run_id"]],on=KEY,validate="one_to_one")
    if len(q)!=len(a):
        raise ValueError("Missing midpoint")
    return attach(q,solid)


def decide(events):
    z=events.sort_values(KEY).reset_index(drop=True).copy()
    if (z.duplicated(KEY).any() or not z.inNow.isin([-1,1]).all() or
            not np.isfinite(z.gap).all() or z.prior_full.isna().any() or
            not z.occupation.notna().equals(z.prior_full) or
            not z.occupation.dropna().between(0,1).all()):
        raise ValueError("Invalid event features")
    d=z.inNow
    z["flat"]=0
    z["toward"]=d.where(z.gap.ge(0),-d)
    z["align"]=d.where(z.gap.gt(0),0)
    z["reside"]=d.where(~z.prior_full|z.occupation.gt(.5),0)
    z["joint"]=z.reside.where(z["align"].ne(0),0)
    for k,lag in CONTROLS:
        bit=z[k].ne(0).groupby(d).shift(fill_value=False)
        z[lag]=d.where(bit,0)
    return z