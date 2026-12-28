"""Account routing and daily statistics for fixed historical paths."""
import numpy as np
import pandas as pd
from scripts.entry_price_policy import account


def book120(g):
    g=g.sort_values("origin")
    assert g.origin.is_unique
    # Registered evaluator receives only one policy at a time.
    x=g[["origin","side","status","exit","net"]].copy()
    x["long_net"]=x.net.where(x.side.eq(1))
    x["short_net"]=x.net.where(x.side.eq(-1))
    result=account(x,"side")
    free=-1
    marks=[]
    for r in g.itertuples(index=False):
        if free is None:
            marks.append("blocked_unknown")
        elif r.origin<free:
            marks.append("busy")
        else:
            marks.append(r.status)
            free=(None if r.status=="unresolved" else
                  int(r.exit) if r.status=="resolved" else r.origin+5000)
    return result,marks

def ledger120(raw,arm_order,days,rules=("B29","B36")):
    r=raw.sort_values(["rule","arm","session","origin"]).reset_index(drop=True)
    labels=np.full(len(r),"",dtype=object)
    out=[]
    for (rule,a,d),g in r.groupby(["rule","arm","session"],sort=False):
        z,marks=book120(g)
        labels[g.index]=marks
        out.append([rule,a,d,z["attempts"],z["blocked"],z["filled"],z["cancelled"],
                    int(z["unknown"]),z["known_cash"]])
    assert (labels!="").all()
    r["taken"]=labels
    keys=["rule","arm","session"]
    ix=pd.MultiIndex.from_product([rules,arm_order,days],names=keys)
    ac=pd.DataFrame(out,columns=keys+["attempts","blocked","filled","cancelled",
        "unknown","known_cash"]).set_index(keys).reindex(ix,fill_value=0)
    if not out:
        r=r.astype({"net":"float64","entry":"float64","exit":"float64"})
        ac=ac.astype({k:("float64" if k=="known_cash" else "int64") for k in ac.columns})
    r["settled"]=r.taken.eq("resolved")
    r["win"]=r.settled&r.net.gt(0)
    r["gain"]=r.net.where(r.win,0.)
    r["loss"]=-r.net.where(r.settled&r.net.lt(0),0.)
    r["seconds"]=((r.exit-r.entry)/1000).where(r.settled,0.)
    r["busy"]=r.taken.eq("busy")
    r["after"]=r.taken.eq("blocked_unknown")
    for c in ("target","stop","time"):
        r[c]=r.settled&r.cause.eq(c)
        r[c+"_points"]=r.net.where(r[c],0.)
    extra=["settled","win","gain","loss","seconds","busy","after","target","stop","time",
           "target_points","stop_points","time_points"]
    by=r.groupby(keys)
    ac=ac.join(by[extra].sum().reindex(ix,fill_value=0))
    ac["proposals"]=by.size().reindex(ix,fill_value=0)
    assert ac.proposals.eq(ac.attempts+ac.blocked).all()
    assert ac.blocked.eq(ac.busy+ac.after).all()
    assert ac.filled.eq(ac.settled+ac.unknown).all()
    assert ac.attempts.eq(ac.filled+ac.cancelled).all()
    assert ac.settled.eq(ac.target+ac.stop+ac.time).all()
    np.testing.assert_allclose(ac.gain-ac.loss,ac.known_cash,atol=1e-8,rtol=0)
    np.testing.assert_allclose(ac.target_points+ac.stop_points+ac.time_points,
                               ac.known_cash,atol=1e-8,rtol=0)
    ac["points"]=ac.known_cash.where(ac.unknown.eq(0))
    ac["stress"]=ac.points-.5*ac.settled
    return r,ac.reset_index()


def statistics120(g):
    g=g.sort_values("session")
    known=g[g.unknown.eq(0)]
    n=known.settled.sum()
    def ratio(x,y):
        return x/y if y>0 else np.nan
    peak=equity=dd=0.
    for value in g.points:
        if pd.isna(value):
            peak=equity=0.
            continue
        equity+=value
        peak=max(peak,equity)
        dd=max(dd,peak-equity)
    return dict(dates=len(g),complete=len(known),unknown=int(g.unknown.sum()),
        proposals_all=g.proposals.sum(),blocked_all=g.blocked.sum(),no_fill_all=g.cancelled.sum(),
        unknown_blocks=g.after.sum(),flat_complete=known.filled.eq(0).sum(),
        trades=n,wins=known.win.sum(),win_rate=ratio(known.win.sum(),n),
        profit_factor=ratio(known.gain.sum(),known.loss.sum()),
        expectancy=ratio(known.points.sum(),n),mean_day=known.points.mean(),
        stress_day=known.stress.mean(),daily_sharpe=ratio(known.points.mean(),known.points.std()),
        drawdown_segment=dd if len(known) else np.nan,held_seconds=known.seconds.mean(),
        **{c+"_n":known[c].sum() for c in ("target","stop","time")},
        **{c+"_day":known[c+"_points"].mean() for c in ("target","stop","time")})

def opportunity_summary(rows):
    """One arm and one rule. Use isolated status even when account entry was blocked."""
    assert rows.arm.nunique()<=1 and rows.rule.nunique()<=1
    assert not rows.duplicated(["session","origin"]).any()
    states=["resolved","no_fill","unresolved"]
    assert rows.taken.isin(states+["busy","blocked_unknown","declined"]).all()
    x=rows.loc[rows.taken.ne("declined")]
    assert x.status.isin(states).all()
    assert x.net.isna().equals(x.status.eq("unresolved"))
    assert x.loc[x.status.eq("no_fill"),"net"].eq(0).all()
    sent=x.taken.isin(states)
    assert x.loc[sent,"taken"].eq(x.loc[sent,"status"]).all()
    masks={"eligible":x.taken.ne("declined"),"submitted":sent,
           "busy":x.taken.eq("busy"),"after_unknown":x.taken.eq("blocked_unknown")}
    out=[]
    for name,mask in masks.items():
        g=x.loc[mask]
        y=g.loc[g.status.eq("resolved")]
        p=y.net.to_numpy(float)
        assert np.isfinite(p).all() and y.cause.isin(["stop","target","time"]).all()
        loss=-p[p<0].sum()
        out.append(dict(scope=name,signals=len(g),dates=g.session.nunique(),
            resolved=len(p),no_fill=int(g.status.eq("no_fill").sum()),
            unknown=int(g.status.eq("unresolved").sum()),wins=int((p>0).sum()),
            win_rate=(p>0).mean() if len(p) else np.nan,
            mean_net=p.mean() if len(p) else np.nan,
            profit_factor=p[p>0].sum()/loss if loss>0 else np.nan,
            known_sum=p.sum() if len(p) else np.nan,
            **{k:int(y.cause.eq(k).sum()) for k in ["stop","target","time"]}))
    a=pd.DataFrame(out)
    assert a.signals.eq(a.resolved+a.no_fill+a.unknown).all()
    assert a.resolved.eq(a.stop+a.target+a.time).all()
    for k in ["signals","resolved","no_fill","unknown","wins","stop","target","time"]:
        assert a.at[0,k]==a[k].iloc[1:].sum()
    np.testing.assert_allclose(a.known_sum.fillna(0).iloc[0],a.known_sum.iloc[1:].sum(),
                               rtol=1e-10,atol=1e-7)
    return a