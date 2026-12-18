"""Independent released categorical and fixed terminal-grid parity; no fit."""
import hashlib
from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd

from scripts.build_adaptive_seasonality import ROOT,admitted_inventory,load_m1,load_quotes
from src.adaptive_clock import SessionClock,Quote,BidBar,PreviousQuoteGrid
from src.adaptive_features import NativeReturns
from src.adaptive_seasonality import PROFILE_ARCHIVE,load_seasonal_profiles
from src.adaptive_terminal_state import FINE_ARCHIVE,MinutePredictiveState,bid_origin_features,load_fine_releases
from src.adaptive_path_release import ATOM_ARCHIVE,PARAMETERS,DISTANCES,load_path_releases
from src.adaptive_path_query import PathQueries
from src.adaptive_terminal import issue_terminal

ORDERED="artifacts/research_tables/stochastic_boundary/ordered_paths/"
PROSPECTIVE="artifacts/research_tables/prospective_probability/"
TOL=1e-12


def frozen_csv(path,git_sha):
    raw=(ROOT/path).read_bytes().replace(b"\r\n",b"\n")
    blob=b"blob "+str(len(raw)).encode()+b"\0"+raw
    assert hashlib.sha1(blob).hexdigest()==git_sha,path
    return pd.read_csv(BytesIO(raw),float_precision="round_trip")


def compare(a,b):
    np.testing.assert_allclose(a,b,atol=TOL,rtol=0,equal_nan=True)


def categorical(releases):
    p=frozen_csv(ORDERED+"law_releases.csv","48d3ac032c1930dde0abd5126e75520f4feec963")
    j=frozen_csv(ORDERED+"multihorizon_law_releases.csv","5dc6bac1cdb8fb1c6ff57c607aa8a60a791a532c")
    count=0
    for r in releases:
        q=PathQueries(r)
        for d in DISTANCES:
            g=j.loc[j.release.eq(r.effective.isoformat())&j.distance.eq(d)&j.method.eq("raw")]
            assert not g.empty and g.training_paths.eq(r.training_paths).all()
            assert g.training_sessions.eq(r.training_sessions).all()
            assert g.fit_identity.eq(r.fit_identity).all() and g.archive_identity.eq(r.source_archive).all()
            assert not g.duplicated(["terminal_zone_60","terminal_zone_900","event_index_900"]).any()
            t=np.zeros((3,3,19))
            t[g.terminal_zone_60,g.terminal_zone_900,g.event_index_900]=g.probability
            compare(q.joint_tensor(d),t); count+=1
            for h in (60,900):
                m=p.loc[p.release.eq(r.effective.isoformat())&p.distance.eq(d)&p.horizon.eq(h)&p.method.eq("raw")]
                assert len(m)==57 and m.training_paths.eq(r.training_paths).all()
                assert m.training_sessions.eq(r.training_sessions).all() and m.latest_session.eq(r.latest_training_session.isoformat()).all()
                assert m.fit_identity.eq(r.fit_identity).all() and m.archive_identity.eq(r.source_archive).all()
                assert not m.duplicated(["terminal_zone","event_index"]).any()
                a=np.zeros((3,19)); a[m.terminal_zone,m.event_index]=m.probability
                compare(q.terminal_event(d,h),a)
                compare(q.reach(d,h)[:2],[m.lower_reach.iloc[0],m.upper_reach.iloc[0]])
                count+=1
    assert count==108
    print("PASS: 36 joint tensors and 72 terminal/event projections with reach")


def fixed_origins(releases):
    common=frozen_csv(PROSPECTIVE+"common_path_examples.csv","98c45e5907f5753925d9d9005c633dee9df66aef")
    routed=frozen_csv(PROSPECTIVE+"m15_route_examples.csv","8010ba24124afc081cd572717dab1b779aae3b75")
    inv,m1=admitted_inventory(),load_m1()
    profiles=load_seasonal_profiles(ROOT/PROFILE_ARCHIVE)
    fine=load_fine_releases(ROOT/FINE_ARCHIVE)
    count=0
    for d in ("2025-07-09","2025-10-31"):
        clock=SessionClock(date.fromisoformat(d)); start=clock.context_ms
        m=MinutePredictiveState(clock,profiles[clock.session])
        history=NativeReturns(clock,step_s=5,age_limit_s=5,native_price="bid",strict_before=True)
        grid=PreviousQuoteGrid(clock,step_s=5,age_limit_s=5,strict_before=True)
        ms,bid,ask=load_quotes(d,inv)
        ix=pd.date_range(pd.Timestamp(start,unit="ms",tz="UTC"),periods=390,freq="min")
        c=m1.loc[ix]; ptr=0
        def quote(i):
            return Quote(int(ms[i]),i,float(bid[i]),float(ask[i]))
        for elapsed in range(0,18001,5):
            o=start+elapsed*1000
            end=int(np.searchsorted(ms,o,side="left"))
            for i in range(ptr,end): grid.observe(quote(i))
            ptr=end
            history.update(grid.publish(o))
            if elapsed and elapsed%60==0:
                row=c.iloc[elapsed//60-1]
                m.update(BidBar(o-60000,float(row.open),float(row.high),float(row.low),
                                float(row.close),float(row.tick_volume)),as_of_ms=o)
            if elapsed not in (7200,18000): continue
            hi=int(np.searchsorted(ms,o,side="right"))
            feature=bid_origin_features(m,history,o,closed_origin_group=tuple(quote(i) for i in range(end,hi)))
            issue=issue_terminal(feature,releases,fine)
            for h,f in ((60,issue.m1),(300,issue.m5),(900,issue.path_m15)):
                g=common.loc[common.session_date.eq(d)&common.origin_ms.eq(elapsed*1000)&
                             common.horizon_seconds.eq(h)].sort_values("bin")
                assert len(g)==42 and g.ready.eq(f.ready).all()
                assert g.release.eq(f.release.effective.isoformat()).all()
                np.testing.assert_equal(feature.native_bid,g.origin_price.iloc[0])
                np.testing.assert_allclose(feature.base_m1,g.origin_scale.iloc[0],atol=1e-8,rtol=0)
                assert g.training_paths.eq(f.release.training_paths).all()
                compare(f.diagnostic_grid()[1] if f.ready else np.full(42,np.nan),g.probability)
                count+=42
            f=issue.standalone_m15
            g=routed.loc[routed.session_date.eq(d)&routed.origin_ms.eq(elapsed*1000)].sort_values("bin")
            assert len(g)==42 and g.route.eq(f.route).all()
            if f.ready: assert g.release.eq(f.release.effective.isoformat()).all()
            compare(f.diagnostic_grid()[1] if f.ready else np.full(42,np.nan),g.probability)
            count+=42
    assert count==672
    print("PASS: 672 historical terminal-bin masses over four fixed origins")


def main():
    releases=load_path_releases(ROOT/ATOM_ARCHIVE,ROOT/PARAMETERS)
    categorical(releases)
    fixed_origins(releases)


if __name__=="__main__":
    main()