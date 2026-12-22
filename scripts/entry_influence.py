"""Influence of each realised session with the fitted sequence held fixed."""
import numpy as np
import pandas as pd


def influence(diffs):
    keys=["scenario","mode","contrast"]
    if diffs.duplicated(keys+["session"]).any():
        raise ValueError("Duplicate contrast date")
    rows=[]
    for key,g in diffs.groupby(keys,sort=True):
        x=g.set_index("session").delta.dropna().sort_index()
        n=len(x)
        if n<2:
            raise ValueError("Insufficient observed sessions")
        drop=(x.sum()-x)/(n-1)
        driver=(drop-x.mean()).abs().idxmax()
        rows.append(dict(zip(keys,key),complete=n,missing=len(g)-n,
            mean_complete=x.mean(),median=x.median(),min_delete=drop.min(),
            max_delete=drop.max(),driver=driver,driver_value=x.loc[driver],
            without_driver=drop.loc[driver],
            sign_changes=int((x.mean()*drop<0).sum()),
            max_abs_share=x.abs().max()/x.abs().sum() if x.abs().sum() else np.nan))
    return pd.DataFrame(rows)