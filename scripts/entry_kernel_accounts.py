"""Paired account contrasts and exploratory session-block uncertainty."""
import numpy as np
import pandas as pd
from scripts.entry_price_policy import account
from scripts.entry_kernel import ARMS,KEY

CONTRASTS={"PS-P":[-1,1,0,0],"PG-P":[-1,0,1,0],"PSG-P":[-1,0,0,1],
           "Gamma":[1,-1,-1,1],"P-flat":[1,0,0,0],"PSG-flat":[0,0,0,1]}


def evaluate(actions,price):
    x=price.loc[price.age.eq(5),KEY+["scenario","status","exit","long_net","short_net"]]
    if x.duplicated(KEY+["scenario"]).any():
        raise ValueError("Duplicate outcome")
    z=x.merge(actions[KEY+ARMS+["joint"]],on=KEY,validate="many_to_one")
    if len(z)!=2*len(actions) or set(z.scenario)!={"quote","stress"}:
        raise ValueError("Scenario mismatch")
    rows=[]
    for (d,c),g in z.groupby(["session","scenario"]):
        for mode in ("full","matched"):
            h=g if mode=="full" else g.loc[g.joint]
            for arm in ARMS:
                b=account(h,arm)
                if b["attempts"]+b["blocked"]!=int(h[arm].ne(0).sum()):
                    raise ValueError("Intent mismatch")
                rows.append(dict(session=d,scenario=c,mode=mode,origins=len(h),**b))
    return pd.DataFrame(rows)


def differences(daily):
    rows=[]
    for (c,m),g in daily.groupby(["scenario","mode"]):
        y=g.pivot(index="session",columns="policy",values="points")[ARMS]
        for name,vector in CONTRASTS.items():
            v=np.asarray(vector)
            use=v!=0
            r=y.loc[:,use].to_numpy()@v[use]
            for d,value in zip(y.index,r):
                rows.append(dict(session=d,scenario=c,mode=m,contrast=name,delta=value))
    return pd.DataFrame(rows)


def inference(diffs, block=5, reps=4000, seed=817):
    x=diffs.loc[diffs.scenario.eq("stress") & diffs["mode"].eq("full")]
    a=x.pivot(index="session",columns="contrast",values="delta").sort_index()
    y=a.to_numpy(float)
    n=len(y)
    if n<4*block or np.isfinite(y).sum(axis=0).min()<4*block:
        raise ValueError("Too few represented sessions")
    rng=np.random.default_rng(seed)
    start=rng.integers(0,n,(reps,(n+block-1)//block))
    idx=((start[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    draws=np.nanmean(y[idx],axis=1)
    avg=np.nanmean(y,axis=0)
    se=draws.std(axis=0,ddof=1)
    active=se>1e-12
    bound=np.full(len(se),np.nan)
    if active.any() and np.isfinite(draws).all():
        mx=((draws[:,active]-avg[active])/se[active]).max(axis=1)
        bound[active]=avg[active]-np.quantile(mx,.95)*se[active]
    return pd.DataFrame(dict(contrast=a.columns,block=block,mean_complete=avg,
        missing=np.isnan(y).sum(axis=0),se=se,lower_complete=bound))