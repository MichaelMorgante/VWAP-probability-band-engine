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