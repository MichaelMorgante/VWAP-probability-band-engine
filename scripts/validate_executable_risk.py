"""Two fixed admitted sessions: new common-origin, executable-label and risk parity."""
from bisect import bisect_right
from collections import defaultdict
from datetime import date
from hashlib import sha1
from io import BytesIO
import json
from math import fsum

import numpy as np
import pandas as pd

from scripts.build_adaptive_seasonality import ROOT,DATA,M1_HASH,digest,admitted_inventory,load_m1,load_quotes
from src.adaptive_clock import SessionClock,Quote,BidBar,PreviousQuoteGrid
from src.adaptive_features import NativeReturns
from src.adaptive_geometry import StructuralState,LocalState
from src.adaptive_seasonality import PROFILE_ARCHIVE,load_seasonal_profiles
from src.adaptive_terminal_state import MinutePredictiveState,bid_origin_features
from src.adaptive_path_release import ATOM_ARCHIVE,PARAMETERS,load_path_releases
from src.adaptive_path_query import issue_path
from src.adaptive_economic_context import (CE_SHAPE_ARCHIVE,CE_START_MS,CE_LAST_MS,
    CommonOriginGeometry,load_economic_shapes)
from src.adaptive_executable_risk import issue_executable_risk,SCENARIOS,SIDES,EMPIRICAL,NORMAL
from src.adaptive_execution_labels import TimestampGroup,ExecutionAttempt
from src.adaptive_opportunity import score_resolved,summarize_opportunities

STAGE="cb2d414b0b6e51e15c23e419"
PROSPECTIVE="artifacts/research_tables/prospective_probability/"
CE_FLAGS=("bid_price_ready","mid_price_ready","ordinary_ready","solid_geometry_ready",
          "ghost_state_ready","ghost_geometry_ready","structural_ready","ghost_ready","common_ready")
FIXTURES=("2025-07-09","2025-10-31")
METRICS=("CRPS","lower 5% pinball","loss Brier","downside moment SE")


def frozen_csv(name,blob_sha):
    raw=(ROOT/(PROSPECTIVE+name)).read_bytes().replace(b"\r\n",b"\n")
    assert sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob_sha,name
    return pd.read_csv(BytesIO(raw),float_precision="round_trip")


def accepted_session(d,inventory):
    # Restore only these two original CE payloads. Never regenerate checkpoints.
    folder=DATA.parent/"common_origin_economic_cache_2025"/"stages-v1"/STAGE/"sessions"/d
    marker=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    assert marker["run"]==STAGE and set(marker["files"])=={"features","labels","shape_samples","provenance"}
    frames={}
    for name in ("features","labels","provenance"):
        path=folder/(name+".parquet")
        assert digest(path)==marker["files"][name],(d,name)
        frames[name]=pd.read_parquet(path)
    p=frames["provenance"].iloc[0]
    assert p.date==d and p.stage==STAGE and p.m1_sha256==M1_HASH
    assert p.quote_sha256==inventory.at[d,"utc_sha256"]
    assert p.manifest_sha256==digest(DATA/"us100_cash_ticks_utc_2025"/(d+".json"))
    x,y=frames["features"],frames["labels"]
    assert len(x)==528 and x.session_date.eq(d).all() and y.session_date.eq(d).all()
    assert not x.duplicated(["age_limit_s","origin_ms"]).any()
    assert not y.duplicated(["age_limit_s","origin_ms","horizon_s","scenario"]).any()
    return x,y.loc[y.horizon_s.eq(300)]


def groups(ms,bid,ask):
    times,ix=np.unique(ms,return_index=True)
    arrays=(np.minimum.reduceat(bid,ix),np.maximum.reduceat(bid,ix),
            np.minimum.reduceat(ask,ix),np.maximum.reduceat(ask,ix))
    return tuple(TimestampGroup(int(t),*(float(x) for x in vals))
                 for t,*vals in zip(times,*arrays)),times.tolist()


def compare_outcome(issue,observed,ref,start):
    def offset(t):
        return -1 if t is None else t-start
    assert observed.status==ref.status,(issue.key,observed.status,ref.status)
    assert observed.maturity_ms-start==ref.maturity_ms
    assert offset(observed.entry_ms)==ref.entry_ms
    assert offset(observed.exit_ms)==ref.exit_ms
    def present(v):
        return np.nan if v is None else v
    np.testing.assert_allclose(
        [present(observed.long_net),present(observed.short_net),
         present(observed.long_recovery),present(observed.short_recovery)],
        [ref.long_net,ref.short_net,ref.long_recovery,ref.short_recovery],
        atol=1e-10,rtol=0,equal_nan=True)


def main():
    inv,m1=admitted_inventory(),load_m1()
    profiles=load_seasonal_profiles(ROOT/PROFILE_ARCHIVE)
    shapes=load_economic_shapes(ROOT/CE_SHAPE_ARCHIVE)
    releases=load_path_releases(ROOT/ATOM_ARCHIVE,ROOT/PARAMETERS)
    support=frozen_csv("m5_executable_risk_support.csv","a5781fefbcda05759619abac4d092f32ae0570a1")
    scores=frozen_csv("m5_executable_risk_session_scores.csv","1fd51e3f8fc139b08d0f5fd012123d40bd30fa85")
    ncontext=nlabels=nscores=0
    for d in FIXTURES:
        x,y=accepted_session(d,inv)
        clock=SessionClock(date.fromisoformat(d)); start=clock.context_ms
        ms,bid,ask=load_quotes(d,inv)
        group_rows,times=groups(ms,bid,ask)
        ix=pd.date_range(pd.Timestamp(start,unit="ms",tz="UTC"),periods=390,freq="min")
        c=m1.loc[ix]
        def quote(i):
            return Quote(int(ms[i]),i,float(bid[i]),float(ask[i]))
        for lim in (5,2):
            minute=MinutePredictiveState(clock,profiles[clock.session])
            solid=StructuralState(clock); local=LocalState(clock)
            geo=CommonOriginGeometry(clock,lim,shapes)
            bh=NativeReturns(clock,step_s=1,age_limit_s=lim,native_price="bid")
            mh=NativeReturns(clock,step_s=1,age_limit_s=lim,native_price="midpoint")
            strict=NativeReturns(clock,step_s=5,age_limit_s=lim,native_price="bid",strict_before=True)
            grids={k:PreviousQuoteGrid(clock,step_s=step,age_limit_s=lim,strict_before=(k=="strict"))
                   for k,step in (("one",1),("five",5),("strict",5))}
            ptr={k:0 for k in grids}
            def advance(k,o):
                g=grids[k]; end=int(np.searchsorted(ms,o,side="left" if k=="strict" else "right"))
                for i in range(ptr[k],end):
                    g.observe(quote(i))
                ptr[k]=end
                return g.publish(o)
            ce=x.loc[x.age_limit_s.eq(lim)].set_index("origin_ms")
            obs=y.loc[y.age_limit_s.eq(lim)].set_index(["origin_ms","scenario"])
            issued=defaultdict(list); outcomes=defaultdict(list); results=defaultdict(list)
            # Last common-origin publication is 22980 s; do not replay later contexts.
            for elapsed in range(0,CE_LAST_MS//1000+1):
                o=start+elapsed*1000
                a=advance("one",o); bh.update(a); mh.update(a)
                if elapsed%5==0:
                    geo.update_ghost(local.update(advance("five",o)))
                    strict.update(advance("strict",o))
                if elapsed and elapsed%60==0:
                    row=c.iloc[elapsed//60-1]
                    bar=BidBar(o-60000,float(row.open),float(row.high),float(row.low),
                               float(row.close),float(row.tick_volume))
                    minute.update(bar,as_of_ms=o)
                    geo.update_solid(solid.update(bar,as_of_ms=o))
                if elapsed*1000<CE_START_MS or elapsed%60:
                    continue
                common=geo.issue(bh,mh,o)
                ref=ce.loc[elapsed*1000]
                for flag in CE_FLAGS:
                    assert getattr(common,flag)==bool(ref[flag]),(d,lim,elapsed,flag)
                np.testing.assert_allclose(common.spread if common.spread is not None else np.nan,
                    np.expm1(ref.log_spread),atol=1e-12,rtol=0,equal_nan=True)
                ncontext+=1
                # Intersect readiness on the actual retained path calendar.
                if elapsed>22440:
                    continue
                lo,hi=np.searchsorted(ms,o,side="left"),np.searchsorted(ms,o,side="right")
                f=bid_origin_features(minute,strict,o,closed_origin_group=tuple(quote(i) for i in range(lo,hi)))
                path=issue_path(f,releases)
                for scenario in SCENARIOS:
                    risk=issue_executable_risk(path,common,scenario)
                    if not risk.ready:
                        continue
                    attempt=ExecutionAttempt(risk)
                    for g in group_rows[bisect_right(times,o):bisect_right(times,risk.maturity_ms)]:
                        attempt.observe(g)
                    label=attempt.advance(risk.maturity_ms)
                    compare_outcome(risk,label,obs.loc[(elapsed*1000,scenario.name)],start)
                    issued[scenario.name].append(risk); outcomes[scenario.name].append(label)
                    nlabels+=1
                    if label.status!="RESOLVED":
                        continue
                    spaced=(elapsed*1000-CE_START_MS)%300000==0
                    for side in SIDES:
                        for model in (EMPIRICAL,NORMAL):
                            val=score_resolved(risk,label,side,model)
                            for metric in METRICS:
                                results[scenario.name,side,model,metric].append((val[metric],spaced))
            for scenario in SCENARIOS:
                name=scenario.name
                summary=summarize_opportunities(issued[name],outcomes[name],"long")
                s=support.loc[support.session_date.eq(d)&support.limit.eq(lim)&support.scenario.eq(name)].iloc[0]
                assert (summary.issued,summary.resolved,summary.no_fill,summary.filled_unresolved)==(
                    s.issued,s.resolved,s.no_fill,s.filled_unresolved)
                for side in SIDES:
                    for model in (EMPIRICAL,NORMAL):
                        for metric in METRICS:
                            r=scores.loc[scores.session_date.eq(d)&scores.limit.eq(lim)&
                                         scores.scenario.eq(name)&scores.side.eq(side)&
                                         scores.model.eq(model)&scores.metric.eq(metric)]
                            assert len(r)==1
                            r=r.iloc[0]; v=results[name,side,model,metric]
                            assert len(v)==r.observations and sum(t for _,t in v)==r.nonoverlap_n
                            np.testing.assert_allclose([fsum(a for a,_ in v),fsum(a for a,t in v if t)],
                                [r.loss_sum,r.nonoverlap_loss_sum],atol=1e-7,rtol=1e-10,
                                err_msg=str((d,lim,name,side,model,metric)))
                            nscores+=1
            print(f"PASS {d} age={lim}s: common-origin, labels, downside scores")
    assert ncontext==1056 and nlabels==1704 and nscores==128
    print("PASS: 1056 common-origin rows; 1704 executable labels; 128 matched score rows")


if __name__=="__main__":
    main()