"""Read-only event outcomes and paired diagnostics across shared accounts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.strategy_support import digest
from scripts.entry_corridor_accounts import attempts


def read_day(path,day,grid_id,expected):
    path=Path(path)
    obj=json.loads(path.read_text(encoding="utf-8"))
    body=obj["body"]
    cfg=body["config"]
    if (digest(body)!=obj["checksum"] or digest(cfg)!=path.stem or
            cfg["day"]!=day or cfg["grid"]!=grid_id or
            cfg["hold"]!=60000 or cfg["age"]!=5):
        raise ValueError("Unexpected checkpoint "+str(path))
    x=pd.DataFrame(body["rows"])
    idx=pd.MultiIndex.from_product([cfg["times"],["quote","stress"]])
    if (not x.set_index(["origin","scenario"]).index.equals(idx)
            or not x.age.eq(5).all()):
        raise ValueError("Wrong event support")
    actual=x.groupby(["scenario","status"]).size().to_dict()
    if actual!=expected:
        raise ValueError("Published counts differ")
    return x.assign(session=day)


def read_subset(actions,published):
    folder=Path.home()/"vwap-research-local"/"entry-event-ledger-v1"
    if set(actions.session)!=set(published.session):
        raise ValueError("Dates differ")
    out=[]
    for d,g in actions.groupby("session"):
        p=published.loc[published.session.eq(d)]
        key=p.ledger_id.unique().item()
        if len(key)!=64 or set(key)-set("0123456789abcdef"):
            raise ValueError("Ledger key")
        counts=p.set_index(["scenario","status"])["size"].to_dict()
        z=read_day(folder/(key+".json"),d,g.run_id.unique().item(),counts)
        z=z.loc[z.origin.isin(g.origin)]
        if len(z)!=2*len(g):
            raise ValueError("Origin outside archived union")
        out.append(z)
    return pd.concat(out,ignore_index=True)


def review(actions,price,arms):
    key=["session","origin"]
    z=actions[key+arms].merge(price,on=key,validate="one_to_many")
    out=[]
    for (d,c),g in z.groupby(["session","scenario"]):
        rows=g.sort_values("origin").to_dict("records")
        for k in arms:
            take=attempts(rows,k)
            held=changed=np.nan
            if take is not None:
                held=sum((r["exit"]-r["entry"])/1000 for r in rows
                         if r["origin"] in take and r["status"]=="resolved")
                changed=sum(r["origin"] in take and r[k]!=r["inNow"] for r in rows)
            out.append(dict(session=d,scenario=c,policy=k,held_s=held,
                            flipped_attempts=changed,intents=int(g[k].ne(0).sum())))
    return pd.DataFrame(out)


def interaction(books,actions):
    keys=["session","scenario","mode"]
    metrics=["points","directional","drag"]
    v=books.set_index(keys+["policy"])[metrics].unstack("policy")
    def get(k):
        return v.xs(k,axis=1,level="policy")
    x=get("joint")-get("align")-get("reside")+get("inNow")
    x=x.rename(columns={"points":"delta"}).reset_index()
    neither=actions["align"].eq(0)&actions.reside.eq(0)
    x["neither"]=x.session.map(neither.groupby(actions.session).sum())
    x["contrast"]="interaction"
    x["changed"]=np.nan
    return x