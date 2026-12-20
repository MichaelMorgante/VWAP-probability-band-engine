"""Targeted feature parity against the accepted completed-contact cache."""
from datetime import date
import json
import numpy as np
import pandas as pd
from scripts.build_adaptive_seasonality import ROOT,DATA,digest,load_m1
from src.adaptive_clock import SessionClock,BidBar
from src.adaptive_geometry import StructuralState
from src.adaptive_terminal_state import MinutePredictiveState
from src.adaptive_seasonality import PROFILE_ARCHIVE,load_seasonal_profiles
from src.adaptive_completed_contacts import (SCALE_ARCHIVE,load_contact_scales,
                                              CompletedContactState)

STAGE="dc10c81848065d892fcf1d78"
KEYS=["session_date","system","boundary","contact_ms"]
FIELDS=KEYS+["origin_ms","direction","initial","price","level","lower","upper","scale","pair_eligible"]


def replay(clock,candles,profile,correction):
    solid=StructuralState(clock)
    minute=MinutePredictiveState(clock,profile)
    state=CompletedContactState(clock,solid,minute,correction)
    rows=[]
    for stamp,r in candles.iterrows():
        o=stamp.value//1000000
        bar=BidBar(o,float(r.open),float(r.high),float(r.low),float(r.close),float(r.tick_volume))
        t=bar.completion_ms
        for a in state.observe(bar,as_of_ms=t):
            rows.append((a.session.isoformat(),a.system,a.boundary,a.contact_ms-clock.context_ms,
                         a.origin_ms-clock.context_ms,a.direction,a.initial,a.price,a.level,
                         a.lower,a.upper,a.scale,a.pair_eligible))
        solid.update(bar,as_of_ms=t)
        minute.update(bar,as_of_ms=t)
    return pd.DataFrame(rows,columns=FIELDS).sort_values(KEYS).reset_index(drop=True)


def main():
    m1=load_m1()
    profiles=load_seasonal_profiles(ROOT/PROFILE_ARCHIVE)
    corrections=load_contact_scales(ROOT/SCALE_ARCHIVE)
    for d in ("2025-07-09","2025-10-31"):
        clock=SessionClock(date.fromisoformat(d))
        ix=pd.date_range(pd.Timestamp(clock.context_ms,unit="ms",tz="UTC"),periods=390,freq="min")
        candles=m1.loc[ix]
        folder=DATA.parent/"research_checkpoints"/"completed_contact_bridge"/"stages-v1"/STAGE/"contact_responses"/d
        file=folder/"rows.parquet"
        meta=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
        assert digest(file)==meta["sha256"]
        old=pd.read_parquet(file)
        assert len(old)==meta["rows"] and old.session_date.eq(d).all()
        expected=old.loc[old.horizon.eq(900)&old.limit.eq(5),FIELDS].sort_values(KEYS).reset_index(drop=True)
        assert not expected.empty and not expected.duplicated(KEYS).any()
        args=(profiles[clock.session],corrections[clock.session])
        actual=replay(clock,candles,*args)
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=False,atol=1e-8,rtol=0)
        prefix=replay(clock,candles.iloc[:210],*args)
        pd.testing.assert_frame_equal(prefix,actual.loc[actual.origin_ms<=12600000].reset_index(drop=True),
                                      check_dtype=False,check_exact=False,atol=1e-8,rtol=0)
        print(f"PASS {d}: {len(actual)} completed contacts, frozen feature and prefix parity")


if __name__=="__main__":
    main()