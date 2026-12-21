"""Discovery-only local ledger. No fitted model or release-dependent action."""
from datetime import date
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import pandas as pd

from scripts.entry_pairs import ledger
from scripts.entry_population import calendar, origins
from scripts.strategy_support import digest as signature
from src.adaptive_replay import native_quotes


def checkpoint(path,cfg,compute):
    if not path.exists():
        body = dict(config=cfg,rows=compute())
        with NamedTemporaryFile("w",dir=path.parent,delete=False,encoding="utf8") as f:
            json.dump(dict(body=body,checksum=signature(body)),f,allow_nan=False)
            tmp = Path(f.name)
        tmp.replace(path)
    obj = json.loads(path.read_text(encoding="utf8"))
    b = obj["body"]
    if b["config"]!=cfg or signature(b)!=obj["checksum"]:
        raise ValueError("Checkpoint mismatch "+str(path))
    return pd.DataFrame(b["rows"])


def check(x,grid):
    keys = ["origin","age","scenario"]
    expected = pd.MultiIndex.from_product([grid,[2,5],["quote","stress"]],names=keys)
    if not x.set_index(keys).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Pair grid mismatch")
    if not x.status.isin(["resolved","stale","no_fill","unresolved"]).all():
        raise ValueError("Invalid status")
    valid = x.status.isin(["resolved","no_fill"])
    for k in ("long_net","short_net","direction","drag"):
        if not x[k].notna().eq(valid).all():
            raise ValueError("Missingness mismatch")
    if not x.status.eq("stale").eq(x.lag_ms.isna() | (x.lag_ms>x.age*1000)).all():
        raise ValueError("Origin age mismatch")


def build(probes_only=True):
    from scripts.build_adaptive_seasonality import ROOT, admitted_inventory, load_quotes, digest
    if not __debug__ or type(probes_only) is not bool:
        raise ValueError("Explicit discovery mode required")
    roles = calendar()
    path = ROOT/"artifacts/research_tables/strategy_research/entry_calendar.csv"
    pd.testing.assert_frame_equal(roles,pd.read_csv(path),check_dtype=False)
    work = roles.loc[roles.role.eq("discovery")]
    if len(work)!=111 or work.probe.sum()!=3:
        raise ValueError("Discovery set changed")
    if probes_only:
        work = work.loc[work.probe]
    inv = admitted_inventory()
    files = ["scripts/"+k+".py" for k in ("entry_pairs","entry_pair_archive",
        "entry_population","strategy_support","build_adaptive_seasonality")]
    files += ["src/"+k+".py" for k in ("strategy_execution","adaptive_execution_labels",
        "adaptive_executable_risk","adaptive_clock","adaptive_features","adaptive_replay")]
    identity = {k:digest(ROOT/k) for k in files}
    folder = Path.home()/"vwap-research-local"/"entry-pairs-v1"
    folder.mkdir(parents=True,exist_ok=True)
    frames = []
    for i,d in enumerate(work.session,1):
        grid = origins(date.fromisoformat(d))
        data = load_quotes(d,inv)
        cfg = dict(code=identity,calendar=digest(path),session=d,grid=grid,
                   source=inv.at[d,"utc_sha256"],version=1)
        key = signature(cfg)
        x = checkpoint(folder/(key+".json"),cfg,lambda:list(ledger(native_quotes(*data),grid)))
        check(x,grid)
        x["session"],x["record"] = d,key
        frames.append(x)
        if i%10==0 or i==len(work):
            print(i,len(work),d,flush=True)
    return pd.concat(frames,ignore_index=True)


def summary(x):
    out = []
    for (d,age,cost),g in x.groupby(["session","age","scenario"]):
        done = g.loc[g.status.eq("resolved")]
        st = g.status.value_counts()
        out.append(dict(session=d,age=age,scenario=cost,record=g.record.iloc[0],
            scheduled=len(g),**{k:int(st.get(k,0)) for k in
            ("resolved","no_fill","unresolved","stale")},
            mean_drag_resolved=done.drag.mean(),mean_abs_direction=done.direction.abs().mean(),
            positive_one_side=int((done.direction.abs()>done.drag+1e-9).sum())))
    return pd.DataFrame(out)