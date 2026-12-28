"""Post-decision movement and friction attribution with inventory constraints."""
import numpy as np
import pandas as pd
from scripts.entry_price_policy import NAMES, forward


def trace(g, name):
    free = -1
    unknown = False
    rows = []
    for r in g.sort_values("origin").to_dict("records"):
        t,d = r["origin"],r[name]
        if not d or unknown or t<free:
            continue
        if r["status"]=="unresolved":
            unknown = True
            continue
        if r["status"]=="no_fill":
            free = t+5000
            continue
        if r["status"]!="resolved":
            raise ValueError("Ineligible action")
        free = int(r["exit"])
        rows.append((t,d,d*r["direction"],r["drag"]))
    move = sum(a[2] for a in rows)
    drag = sum(a[3] for a in rows)
    return dict(policy=name,unknown=unknown,done=len(rows),move=move,drag=drag,
                paid=len(rows)*(1.5 if g.scenario.iloc[0]=="stress" else 0.),
                net=move-drag if not unknown else np.nan)


def attribute(data, published):
    daily,a = forward(data)
    keys = ["session","scenario","policy"]
    pd.testing.assert_frame_equal(daily.set_index(keys).sort_index(),
        published.set_index(keys).sort_index(),check_dtype=False,check_exact=False,
        atol=1e-8,rtol=0)
    x = data.drop(columns=["clock"]).merge(a[["session","origin",*NAMES]],
        on=["session","origin"],validate="many_to_one")
    result = []
    for (s,c),g in x.groupby(keys[:2]):
        for name in NAMES:
            result.append(dict(session=s,scenario=c,**trace(g,name)))
    z = pd.DataFrame(result).merge(daily,on=keys,validate="one_to_one",
                                    suffixes=("","_book"))
    if (len(z)!=len(daily) or not z.unknown.eq(z.unknown_book).all()
            or not z.done.eq(z.filled-z.unknown.astype(int)).all()
            or not np.allclose(z.move-z.drag,z.known_cash,atol=1e-8,rtol=0)):
        raise ValueError("Account reconciliation failed")
    z["implicit"] = z.drag-z.paid
    if z.implicit.min() < -1e-8:
        raise ValueError("Implicit friction negative")
    paired = []
    for c,h in z.groupby("scenario"):
        metrics = ["move","paid","implicit","net","done"]
        def frame(name):
            f = h.loc[h.policy.eq(name)].set_index("session")
            return f.loc[~f.unknown,metrics]
        for child,parent in [("motion","clock"),("volatility","motion"),("volatility","flat")]:
            b,p = frame(child),frame(parent)
            common = b.index.intersection(p.index)
            delta = b.loc[common]-p.loc[common]
            if not np.allclose(delta.net,delta.move-delta.paid-delta.implicit,atol=1e-8,rtol=0):
                raise ValueError("Attribution mismatch")
            paired.append(dict(scenario=c,policy=child,parent=parent,n=len(delta),
                missing=h.session.nunique()-len(delta),**delta.mean().to_dict()))
    return z.drop(columns="unknown_book"),pd.DataFrame(paired)