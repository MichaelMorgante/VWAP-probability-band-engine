"""Restore compact common-path atoms from accepted ordered-path checkpoints."""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.build_adaptive_seasonality import ROOT, DATA, admitted_inventory, load_m1, digest
from src.adaptive_clock import SessionClock
from src.adaptive_path_release import (
    ATOM_ARCHIVE, PARAMETERS, SOURCE_ARCHIVE, SOURCE_STAGE, FIT_ID, RELEASES,
    DISTANCES, PREFIXES, HORIZONS, COLUMNS, METADATA, read_parameters, load_path_releases,
)

PATH_META="artifacts/research_tables/stochastic_boundary/ordered_paths/path_identity.json"
LAW_META="artifacts/research_tables/stochastic_boundary/ordered_paths/law_identity.json"
PATH_SHA="438a7a927d133153513d6798e8ff5a19222dcae1ef4b4378bb9d7e63b1f68fbc"
LAW_SHA="7157ee48aec695d6e8f68cc2b5b7a78e39d2b6680c67416c8bcb667bc38f558c"
ORIGINS=np.arange(7200000,22440001,60000,dtype=np.int64)
FIELDS=["session_date","origin_ms","limit","horizon","distance","origin_close","scale",
        "ready","raw_cause","raw_delay","terminal","terminal_zone","lower_reach",
        "upper_reach","ohlc_equal","complete","mature"]


def checked_json(path,sha):
    raw=path.read_bytes()
    assert hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()==sha
    return json.loads(raw)


def accepted_folder(dates):
    meta=checked_json(ROOT/PATH_META,PATH_SHA)
    law=checked_json(ROOT/LAW_META,LAW_SHA)
    assert meta["path_stage"]==law["path_identity"]==SOURCE_STAGE
    assert meta["archive_identity"]==law["archive_identity"]==SOURCE_ARCHIVE
    assert law["fit_identity"]==FIT_ID and law["releases"]==list(RELEASES)
    assert meta["stage_inputs"]["dates"]==list(dates) and meta["admitted_dates"]==244
    folder=DATA.parent/"research_checkpoints"/"ordered_bid_paths"/"stages-v1"/SOURCE_STAGE/"paths"
    if not folder.is_dir():
        raise FileNotFoundError(f"Accepted ordered-path checkpoint folder missing: {folder}")
    # The original archive identity binds all 244 completion markers; no cache rebuild.
    markers=[(d,digest(folder/d/"complete.json")) for d in dates]
    archive=hashlib.sha256(json.dumps((markers,),ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    assert archive==SOURCE_ARCHIVE,"Accepted checkpoint archive identity differs"
    return folder


def day_atoms(d,q,close):
    assert len(q)==len(ORIGINS)*2*2*4 and q.session_date.eq(d).all()
    q=q.loc[q.limit.eq(5)]
    ref=None; out=None
    for dist,prefix in zip(DISTANCES,PREFIXES):
        small,large=(q.loc[q.distance.eq(dist)&q.horizon.eq(h)].sort_values("origin_ms").reset_index(drop=True)
                     for h in (60,900))
        np.testing.assert_array_equal(small.origin_ms,ORIGINS)
        np.testing.assert_array_equal(large.origin_ms,ORIGINS)
        pd.testing.assert_frame_equal(small[["origin_close","scale","ready"]],large[["origin_close","scale","ready"]],check_exact=True)
        common=(small.raw_cause.ge(0)&large.raw_cause.ge(0)).to_numpy()
        rows=large.loc[common]
        assert (rows.ready&rows.mature&rows.complete&rows.ohlc_equal).all()
        assert (small.loc[common,"mature"]&small.loc[common,"complete"]&small.loc[common,"ohlc_equal"]).all()
        if ref is None:
            ref=common.copy()
            idx=ORIGINS[common]//60000-1
            s=rows.origin_close.to_numpy(float); a=rows.scale.to_numpy(float)
            assert np.isfinite(a).all() and (a>0).all()
            np.testing.assert_array_equal(s,close[idx])
            out=pd.DataFrame({"session_date":d,"origin_ms":ORIGINS[common]})
            for h in HORIZONS:
                out[f"x{h}"]=(close[idx+h//60]-s)/a
        else:
            np.testing.assert_array_equal(common,ref)
            np.testing.assert_array_equal(rows.origin_close.to_numpy(float),s)
            np.testing.assert_array_equal(rows.scale.to_numpy(float),a)
        np.testing.assert_allclose(out.x60,small.loc[common,"terminal"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(out.x900,large.loc[common,"terminal"],atol=1e-12,rtol=0)
        lo=small.loc[common]; hi=large.loc[common]
        cause=hi.raw_cause.to_numpy(int); delay=hi.raw_delay.to_numpy(float)
        earlier=(cause>0)&(delay<60)
        np.testing.assert_array_equal(lo.raw_cause.to_numpy(int),np.where(earlier,cause,0))
        np.testing.assert_array_equal(lo.raw_delay.to_numpy(float)[earlier],delay[earlier])
        for name,v in (("zone60",lo.terminal_zone),("zone900",hi.terminal_zone),
                       ("cause900",hi.raw_cause),("delay900",hi.raw_delay),
                       ("lower60",lo.lower_reach),("upper60",lo.upper_reach),
                       ("lower900",hi.lower_reach),("upper900",hi.upper_reach)):
            out[f"{prefix}_{name}"]=v.to_numpy(dtype=float if name=="delay900" else np.int8)
    assert tuple(out.columns)==COLUMNS
    return out


def main():
    inv=admitted_inventory(); dates=tuple(inv.index)
    folder=accepted_folder(dates)
    read_parameters(ROOT/PARAMETERS)
    m1=load_m1(); frames=[]
    for d in dates:
        if d>=RELEASES[-1]: break  # no atoms from or after final effective date
        p=folder/d
        meta=json.loads((p/"complete.json").read_text(encoding="utf-8"))
        payload=p/"rows.parquet"
        assert meta["rows"]==len(ORIGINS)*2*2*4 and digest(payload)==meta["sha256"],d
        q=pd.read_parquet(payload,columns=FIELDS)
        clock=SessionClock(date.fromisoformat(d))
        ix=pd.date_range(pd.Timestamp(clock.context_ms,unit="ms",tz="UTC"),periods=390,freq="min")
        frames.append(day_atoms(d,q,m1.loc[ix,"close"].to_numpy(float)))
    f=pd.concat(frames,ignore_index=True)
    assert len(f)==51628
    output=ROOT/ATOM_ARCHIVE; output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    table=pa.Table.from_pandas(f,preserve_index=False).replace_schema_metadata(METADATA)
    pq.write_table(table,tmp,compression="zstd")
    releases=load_path_releases(tmp,ROOT/PARAMETERS)
    assert len(releases)==9 and releases[-1].training_paths==51628
    tmp.replace(output)
    print("PASS: 9 frozen releases; 51628 shared earlier-only atoms")
    print(ATOM_ARCHIVE)


if __name__=="__main__":
    main()