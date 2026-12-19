"""One admitted session, only new causal label/replay integration parity."""
from collections import Counter,defaultdict
from datetime import date
import json
import numpy as np
import pandas as pd
from scripts.build_adaptive_seasonality import ROOT,DATA,admitted_inventory,load_m1,load_quotes,digest
from src.adaptive_calibration import load_calibrations
from src.adaptive_clock import SessionClock
from src.adaptive_replay import AdaptiveReplay,native_quotes,native_bars
from src.adaptive_path_release import SOURCE_STAGE,DISTANCES
from src.adaptive_empirical_releases import ARCHIVE,reach_key
from src.adaptive_boundary_reach import HORIZONS
from scripts.validate_completed_contacts import STAGE as CONTACT_STAGE

DAY="2025-07-09"  # fixed, already admitted fixture; no full-year replay
CODE={"none":0,"upper":1,"lower":2,"ambiguous":3}

def checkpoint(folder):
    p=folder/"rows.parquet"
    meta=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    if digest(p)!=meta["sha256"]:
        raise ValueError("Accepted session checkpoint differs")
    f=pd.read_parquet(p)
    if len(f)!=meta["rows"] or not f.session_date.eq(DAY).all():
        raise ValueError("Accepted session checkpoint identity differs")
    return f

def time_equal(actual,origin,expected):
    if pd.isna(expected):
        assert actual is None
    else:
        assert actual is not None
        np.testing.assert_allclose((actual-origin)/1000,expected,atol=1e-10,rtol=0)

def main():
    d=date.fromisoformat(DAY); c=SessionClock(d); start=c.context_ms
    inv=admitted_inventory()
    ms,bid,ask=load_quotes(DAY,inv)
    candle=load_m1().loc[pd.date_range(pd.Timestamp(start,unit="ms",tz="UTC"),
                                     periods=390,freq="min")]
    catalogue=load_calibrations(ROOT)
    folder=DATA.parent/"research_checkpoints"
    path=checkpoint(folder/"ordered_bid_paths"/"stages-v1"/SOURCE_STAGE/"paths"/DAY)
    path=path.loc[path.limit.eq(5)].set_index(["origin_ms","horizon","distance"])
    contact=checkpoint(folder/"completed_contact_bridge"/"stages-v1"/CONTACT_STAGE/"contact_responses"/DAY)
    contact=contact.loc[contact.limit.eq(5)].set_index(["system","boundary","contact_ms","horizon"])
    if not path.index.is_unique or not contact.index.is_unique:
        raise ValueError("Duplicate original label identities")
    replay=AdaptiveReplay(catalogue.for_session(d),native_quotes(ms,bid,ask),native_bars(candle))
    counts=Counter(); reach=defaultdict(list); started=finished=0
    for update in replay.run():
        started+=len(update.held_origins)*4
        finished+=len(update.held_outcomes)
        for f in update.held_forecasts:
            if f.status=="ready":
                p=np.asarray(f.probabilities)
                assert np.isfinite(p).all() and (p>=0).all()
                np.testing.assert_allclose(p.sum(),1.,atol=1e-12,rtol=0)
                counts["held_ready"]+=1
        for r in update.resolved:
            kind=r.key[0]; counts[kind]+=1
            assert r.maturity_ms==update.timestamp_ms
            if kind=="reach" and r.matched:
                f=r.forecasts[0]
                reach[f.origin.system,f.horizon_s].append((f.origin.origin_ms,r.label.normalized_extrema))
            elif kind=="bid_path":
                o=r.forecasts[0].origin.origin_ms
                for y in r.label:
                    if y.horizon_s==300: continue
                    old=path.loc[(o-start,y.horizon_s)]
                    assert (old.raw_cause.ge(0).all())==(y.status=="RESOLVED")
                    if y.status!="RESOLVED": continue
                    for b in y.barriers:
                        z=old.loc[b.distance]
                        assert CODE[b.cause]==z.raw_cause
                        time_equal(b.event_ms,o,z.raw_delay)
                        assert (b.lower_reach,b.upper_reach,b.zone)==(bool(z.lower_reach),bool(z.upper_reach),z.terminal_zone)
                        np.testing.assert_allclose(y.normalized_terminal,z.terminal,atol=1e-8,rtol=0)
                        counts["path_atoms_compared"]+=1
            elif kind=="completed":
                f=r.forecasts[0]; a=f.contact; y=r.label
                assert a.origin_ms==a.contact_ms+60000
                old=contact.loc[(a.system,a.boundary,a.contact_ms-start,y.horizon_s)]
                assert bool(old.matched)==(y.status=="RESOLVED")
                if y.status!="RESOLVED": continue
                if a.initial:
                    time_equal(y.ordered_recross_ms,a.origin_ms,old.raw_cross_s)
                    time_equal(y.coarse_recross_ms,a.origin_ms,old.close_cross_s)
                if a.pair_eligible:
                    assert (y.ordered_competition,y.coarse_competition)==(old.raw_cause,old.coarse_cause)
                    time_equal(y.ordered_competition_ms,a.origin_ms,old.raw_time_s)
                    time_equal(y.coarse_competition_ms,a.origin_ms,old.coarse_time_s)
                counts["completed_labels_compared"]+=1
    with np.load(ROOT/ARCHIVE,allow_pickle=False) as archive:
        for system,hs in HORIZONS.items():
            for h in hs:
                key=reach_key(system,h,d)
                got=np.asarray([a for _,a in sorted(reach[system,h])],float).reshape(-1,3)
                expected=archive[key] if key in archive else np.empty((0,3))
                np.testing.assert_allclose(got,expected,rtol=0,atol=1e-8,err_msg=str((system,h)))
                counts["reach_atoms_compared"]+=len(got)
    assert started==finished and finished>0 and counts["held_ready"]>0
    assert counts["path_atoms_compared"]>0 and counts["completed_labels_compared"]>0
    assert counts["reach_atoms_compared"]>0 and not replay.engine.outcomes.pending and not replay.engine.held.cases
    print("PASS: one admitted session; integrated maturity and original label parity")
    print(dict(counts),f"held cases started/finalized: {started}/{finished}")

if __name__=="__main__":
    main()