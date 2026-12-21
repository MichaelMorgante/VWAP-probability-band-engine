"""Expanding discovery controls. Outcomes never enter the scoring interface."""
import numpy as np
import pandas as pd

FEATURES = ["session","origin","block","lag_ms","ready","eff60","log_rv"]
NAMES = ["flat","clock","motion","volatility"]


def decide(past, current):
    if (list(current.columns)!=FEATURES or current.session.nunique()!=1
            or past.session.max()>=current.session.iloc[0]
            or not past.scenario.eq("stress").all() or not past.age.eq(5).all()):
        raise ValueError("Prior primary sessions and a single feature frame required")
    p = past.loc[past.lag_ms.le(5000)].copy()
    z = current.copy()
    a = p.loc[p.ready,"log_rv"]
    if a.empty:
        raise ValueError("No prior volatility support")
    cut = a.median()
    for x in (p,z):
        x["sign"] = np.sign(x.eff60)
        x["high"] = x.log_rv.gt(cut)
    p = p.loc[p.status.isin(["resolved","no_fill"])].copy()
    mu = np.zeros(len(z))
    fee = np.zeros(len(z))
    out = z[["session","origin"]].copy()
    out["flat"] = 0
    out["rv_cut"] = cut
    fresh = z.lag_ms.le(5000).to_numpy()
    for name,cols in zip(NAMES[1:],[["block"],["block","sign"],["block","sign","high"]]):
        base = p if name=="clock" else p.loc[p.ready]
        valid = fresh if name=="clock" else fresh & z.ready.to_numpy()
        daily = base.groupby(["session",*cols],as_index=False)[["direction","drag"]].mean()
        cells = daily.groupby(cols).agg(n=("drag","size"),m=("direction","sum"),k=("drag","sum"))
        joined = z[cols].join(cells,on=cols).fillna(0)
        n = joined.n.to_numpy()
        use = valid & (n>0)
        for total,parent in ((joined.m.to_numpy(),mu),(joined.k.to_numpy(),fee)):
            shrink = 0 if name=="clock" else 10
            parent[use] = (total[use]+shrink*parent[use])/(n[use]+shrink)
        out[name] = np.where(fresh & (np.abs(mu)>fee),np.sign(mu),0).astype(int)
        out[name+"_used"] = use
    return out


def account(g,name):
    free = -1
    cash = 0.
    attempts = blocked = filled = cancelled = 0
    unknown = False
    for row in g.sort_values("origin").to_dict("records"):
        side = row[name]
        if not side:
            continue
        if unknown or row["origin"]<free:
            blocked += 1
            continue
        if row["status"]=="stale":
            raise ValueError("Stale action")
        attempts += 1
        if row["status"]=="unresolved":
            unknown = True
            filled += 1
            continue
        if row["status"]=="no_fill":
            cancelled += 1
            free = row["origin"]+5000
        elif row["status"]=="resolved":
            filled += 1
            free = int(row["exit"])
            cash += row["long_net"] if side==1 else row["short_net"]
        else:
            raise ValueError("Unexpected lifecycle")
    return dict(policy=name,attempts=attempts,blocked=blocked,filled=filled,
                cancelled=cancelled,unknown=unknown,known_cash=cash,
                points=np.nan if unknown else cash)


def forward(data):
    x = data.loc[data.age.eq(5)].sort_values(["session","origin"])
    ref = x.loc[x.scenario.eq("stress")]
    days = sorted(ref.session.unique())
    if len(days)<=20 or ref.duplicated(["session","origin"]).any():
        raise ValueError("Invalid history")
    decisions = []
    for d in days[20:]:
        today = ref.loc[ref.session.eq(d),FEATURES]
        decisions.append(decide(ref.loc[ref.session<d],today))
    a = pd.concat(decisions,ignore_index=True)
    joined = x.merge(a,on=["session","origin"],validate="many_to_one",suffixes=("_feature",""))
    if len(joined)!=2*len(a):
        raise ValueError("Missing scenario")
    daily = []
    for (d,c),g in joined.groupby(["session","scenario"]):
        if g.origin.duplicated().any():
            raise ValueError("Duplicate origin")
        for name in NAMES:
            daily.append(dict(session=d,scenario=c,**account(g,name)))
    return pd.DataFrame(daily),a


def contrast(daily):
    rows = []
    for cost,g in daily.groupby("scenario"):
        y = g.pivot(index="session",columns="policy",values="points")
        for name,parent in [("clock","flat"),("motion","clock"),
                            ("volatility","motion"),("volatility","flat")]:
            d = y[name]-y[parent]
            u = int(d.isna().sum())
            total = d.sum()
            hurdle = 0 if parent=="flat" else 1.5
            rows.append(dict(scenario=cost,policy=name,parent=parent,
                sessions=len(d),missing=u,hurdle=hurdle,complete_mean=d.mean(),
                complete_median=d.median(),positive=int((d>0).sum()),
                negative=int((d<0).sum()),ties=int((d==0).sum()),
                unknown_mean_required=(hurdle*len(d)-total)/u if u else np.nan))
    return pd.DataFrame(rows)