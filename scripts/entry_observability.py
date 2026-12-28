"""Prequential diagnosis of unknown exit exposure on a fixed origin grid."""
import numpy as np
import pandas as pd


def evaluate(x):
    keys = ["session","origin"]
    z = x.loc[x.scenario.eq("stress") & x.age.eq(5)].copy()
    if z.duplicated(keys).any() or not z.session.is_monotonic_increasing:
        raise ValueError("Expected unique chronological source rows")
    z = z.loc[z.status.ne("stale")].copy()
    z["unknown"] = z.status.eq("unresolved").astype(int)
    from scripts.entry_population import origins
    from datetime import date
    starts = {d:origins(date.fromisoformat(d))[0] for d in z.session.unique()}
    z["block"] = (z.origin-z.session.map(starts))//3600000
    if not np.isfinite(z[["spread","lag_ms"]].to_numpy()).all():
        raise ValueError("Observable features missing")
    days = sorted(x.session.unique())
    if len(days)<=20:
        raise ValueError("Need history and later discovery sessions")
    rows = []
    for i,d in enumerate(days[20:],20):
        past = z.loc[z.session<d].copy()
        now = z.loc[z.session==d].copy()
        if past.empty:
            raise ValueError("Empty reference history")
        if now.empty:
            rows.append(dict(session=d,eligible=0,unknown=0))
            continue
        for k in ("spread","lag_ms"):
            cuts = np.unique(past[k].quantile([.25,.5,.75]).to_numpy())
            for frame in (past,now):
                frame[k+"_bin"] = np.searchsorted(cuts,frame[k],side="left")
        base = past.groupby("block").unknown.agg(["sum","size"])
        overall = (past.unknown.sum()+.5)/(len(past)+1)
        p = now.block.map((base["sum"]+.5)/(base["size"]+1)).fillna(overall).to_numpy()
        bins = ["block","spread_bin","lag_ms_bin"]
        cells = past.groupby(bins).unknown.agg(["sum","size"])
        a = cells.reindex(pd.MultiIndex.from_frame(now[bins])).fillna(0)
        q = (a["sum"].to_numpy()+20*p)/(a["size"].to_numpy()+20)
        y = now.unknown.to_numpy()
        rows.append(dict(session=d,eligible=len(y),unknown=int(y.sum()),
            parent_loss=float(np.mean((y-p)**2)),child_loss=float(np.mean((y-q)**2)),
            gain=float(np.mean((y-p)**2-(y-q)**2)),empty_cells=int((a["size"]==0).sum()),
            distinct_cells=len(cells)))
    return pd.DataFrame(rows)