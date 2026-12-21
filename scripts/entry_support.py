"""Readiness and shape checks. No signals or realised returns."""
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import json
import numpy as np
import pandas as pd

from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature
from src.adaptive_clock import SessionClock
from src.adaptive_replay import native_quotes
from src.strategy_execution import Action, Rules
from src.strategy_replay import simulate


def observe(c, quotes, bars, age, count=265):
    grid = origins(c.session)[:count]
    if age not in (2,5) or not 1 <= count <= 265:
        raise ValueError("Invalid audit grid")
    rows = []
    def inspect(v, state):
        issues = () if v.issues is None else v.issues.executable
        status = {x.scenario.name:x.status for x in issues}
        if len(status)!=len(issues):
            raise ValueError("Duplicate scenario")
        q = v.quote
        lag = None if q is None else v.t-q.timestamp_ms
        if lag is not None and lag<0:
            raise ValueError("Future quote")
        z = v.solid.signed_displacement if v.solid.width>0 else None
        occ = v.occupancy.levels
        rows.append(dict(t=v.t, fresh=lag is not None and lag<=age*1000,
            structural=z is not None, interior=z is not None and abs(z)<1,
            ghost=v.local.ready and occ is not None,
            quote_ready=status.get("quote")=="ready",
            stress_ready=status.get("stress")=="ready"))
        return Action.FLAT

    r = Rules(grid[0],grid[-1]+60000,cap=age*1000)
    _, geo, laws, _ = simulate(c,quotes,bars,r,{"observe":inspect},batch=17123)
    if [x["t"] for x in rows]!=grid or len(geo)!=13*count:
        raise ValueError("Publication or decision gap")
    x = pd.DataFrame(rows)
    x["joint"] = x.fresh & x.structural & x.ghost & x.stress_ready
    x["interior_joint"] = x.interior & x.joint
    x["hour"] = (np.arange(count)+570)//60
    x["scheduled"] = 1
    counts = x.drop(columns="t").groupby("hour").sum().reset_index()
    return dict(counts=counts.to_dict("records"), shapes=shapes(laws),
                joint=x.joint.astype(int).tolist())


def shapes(laws):
    if not laws:
        return []
    f = pd.DataFrame(laws)
    out = []
    for key,g in f.groupby(["forecast","route","release","status"],dropna=False):
        q = g.reindex(columns=["q05","q50","q95"]).astype(float)
        width = q.q95-q.q05
        if ((q.q50<q.q05)|(q.q95<q.q50)).any():
            raise ValueError("Quantiles out of order")
        ok = np.isfinite(q).all(axis=1) & (width>0)
        a = ((q.q95-q.q50)-(q.q50-q.q05))[ok]/width[ok]
        span = float(a.max()-a.min()) if len(a)>1 else None
        out.append(dict(zip(["forecast","route","release","status"],map(str,key)),
            issued=len(g), usable=len(a), span=span,
            diagnostic="insufficient" if span is None else
                       "flat" if span<=1e-8 else "inspect"))
    return out


def audit():
    from scripts.run_adaptive_archive import archive_inputs, ROOT, model_id, digest
    days = calendar().query("probe").session.tolist()
    if len(days)!=3:
        raise ValueError("Unexpected support sample")
    folder = Path.home()/"vwap-research-local"/"entry-support-v1"
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(model=model_id(),code={n:digest(ROOT/"scripts"/(n+".py"))
        for n in ("entry_population","entry_support","run_adaptive_archive",
                  "build_adaptive_seasonality","strategy_support")})
    counts, shape, runs = [], [], []
    for d in days:
        day = date.fromisoformat(d)
        c,ms,bid,ask,bars,source = archive_inputs(day)
        if c.session!=day:
            raise ValueError("Calendar mismatch")
        quotes = tuple(native_quotes(ms,bid,ask))
        masks = {}
        for age in (5,2):
            cfg = dict(**identity,session=d,source=source,age=age,grid=origins(day))
            key = signature(cfg)
            path = folder/(key+".json")
            if not path.exists():
                start = perf_counter()
                data = observe(c,quotes,bars,age)
                body = dict(config=cfg,data=data,seconds=perf_counter()-start)
                with NamedTemporaryFile("w",dir=folder,delete=False,encoding="utf8") as f:
                    json.dump(dict(body=body,checksum=signature(body)),f,allow_nan=False)
                    tmp = Path(f.name)
                tmp.replace(path)
            saved = json.loads(path.read_text(encoding="utf8"))
            body = saved["body"]
            data = body["data"]
            if (signature(body)!=saved["checksum"] or body["config"]!=cfg or
                    [x["scheduled"] for x in data["counts"]]!=[30,60,60,60,55]):
                raise ValueError("Invalid checkpoint "+key)
            mask = np.asarray(data["joint"])
            if mask.shape!=(265,) or not np.isin(mask,[0,1]).all():
                raise ValueError("Invalid joint mask")
            masks[age] = mask.astype(bool)
            tag = dict(session=d,age=age)
            counts.extend(dict(**tag,**x) for x in data["counts"])
            shape.extend(dict(**tag,**x) for x in data["shapes"])
            runs.append(dict(**tag,run_id=key,seconds=body["seconds"]))
            print(d,age,round(body["seconds"],2),flush=True)
        hours = (np.arange(265)+570)//60
        for row in counts[-10:]:
            row["matched"] = int(((hours==row["hour"]) & masks[5] & masks[2]).sum())
    return pd.DataFrame(counts),pd.DataFrame(shape,columns=[
        "session","age","forecast","route","release","status","issued",
        "usable","span","diagnostic"]),pd.DataFrame(runs)