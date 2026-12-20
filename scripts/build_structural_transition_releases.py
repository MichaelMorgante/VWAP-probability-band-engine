"""Restore original daily canonical M1 ridge parameters, not a new experiment."""
from datetime import date
from hashlib import sha256
import json
import numpy as np
import pandas as pd

from scripts.build_native_empirical_atoms import archive_candles
from scripts.build_adaptive_seasonality import ROOT
from src.adaptive_clock import SessionClock,BidBar
from src.adaptive_geometry import StructuralState
from src.adaptive_structural_transition import (
    ARCHIVE,CALENDAR_SHA,M1_SHA,COMMON,MODELS,HORIZONS,TransitionProfile,
    transition_panel,load_transition_releases)


def post_frame(candles,clock):
    """Use canonical geometry, not legacy ATH or revised parameters."""
    state=StructuralState(clock)
    rows=[]
    for b in candles.itertuples():
        t=b.Index.value//1000000
        bar=BidBar(t,b.open,b.high,b.low,b.close,b.tick_volume)
        p=state.update(bar,as_of_ms=bar.completion_ms)
        if p.post_anchor:
            rows.append((bar.close,p.width,max(bar.tick_volume,1.)/state.cum_v,bar.tick_volume))
    ix=pd.date_range(pd.Timestamp(clock.anchor_ms+60000,unit="ms",tz="UTC"),periods=300,freq="min")
    return pd.DataFrame(rows,index=ix,columns=("close","width","reference_weight","tick_volume"))


def target(frame,h):
    r=frame.close.diff()
    rv=r.pow(2).rolling(h).sum().shift(-h)
    past=np.sqrt(r.pow(2).rolling(20).mean()).pow(2)
    return np.log((rv/h)/past.where(past>0)).where(rv>0).replace([np.inf,-np.inf],np.nan)


def main():
    from src.market_state_prospective import RidgeMoments
    from src.market_state_scale import ridge_parameters
    from threadpoolctl import threadpool_limits
    spec=json.loads((ROOT/"artifacts/research_tables/phase3_frozen_specification.json").read_text())
    days=spec["data"]["initial_training_sessions_by_date"]
    if len(days)!=246 or sha256("\n".join(days).encode()).hexdigest()!=CALENDAR_SHA:
        raise ValueError("Frozen canonical calendar differs")
    m1=archive_candles()  # original parser and exact 2025 validated M1 content hash
    windows={}
    variance={}; activity={}
    for d in days:
        c=SessionClock(date.fromisoformat(d))
        ix=pd.date_range(pd.Timestamp(c.context_ms,unit="ms",tz="UTC"),periods=390,freq="min")
        part=m1.loc[ix]
        if not part.index.equals(ix):
            raise ValueError("Incomplete original M1 context")
        windows[d]=part
        post=part.iloc[90:]
        bucket=np.arange(len(post))//15
        variance[d]=post.close.diff().pow(2).groupby(bucket).mean()
        activity[d]=post.tick_volume.groupby(bucket).mean()
    def earlier(records):
        return pd.DataFrame.from_dict(records,orient="index").sort_index().sort_index(axis=1).expanding(min_periods=20).mean().shift(1)
    vp,ap=earlier(variance),earlier(activity)
    old=pd.read_csv(ROOT/"artifacts/research_tables/market_regime/volatility_transition_session_scores.csv")
    old=old.loc[old.track.eq("canonical")&old.task.eq("log_variance_change")
                &old.model.isin(MODELS)&old.horizon.isin(HORIZONS)].set_index(["session_date","horizon","model"])
    if len(old)!=186*len(HORIZONS)*len(MODELS) or not old.index.is_unique:
        raise ValueError("Original session-score reference differs")
    moments={(h,m):RidgeMoments(len(cols),1) for h in HORIZONS for m,cols in MODELS.items()}
    count={h:0 for h in HORIZONS}; latest={h:None for h in HORIZONS}
    seen=set(); max_error=0.; rows=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for i,d in enumerate(days[20:],20):
            c=SessionClock(date.fromisoformat(d))
            frame=post_frame(windows[d],c)
            p=TransitionProfile(c.session,date.fromisoformat(days[i-1]),i,
                                tuple(vp.loc[d]),tuple(ap.loc[d]))
            z=transition_panel(frame,p)
            ready=np.isfinite(z[list(COMMON)]).all(axis=1)&(z.index>=pd.Timestamp(c.at(9,30),unit="ms",tz="UTC"))
            row=dict(session=d,latest_profile_session=days[i-1],profile_sessions=i,
                     variance=list(p.variance),activity=list(p.activity),fits=[])
            for h in HORIZONS:
                scheduled=z.index+h*pd.Timedelta(minutes=1)<=z.index[-1]
                y=target(frame,h)
                sample=z.loc[ready&scheduled&y.notna()]
                yy=y.loc[sample.index].to_numpy(float)[:,None]
                for m,cols in MODELS.items():
                    a=moments[h,m]
                    x=sample[list(cols)].to_numpy(float)
                    if count[h]>=40:
                        # Exact inherited ridge extraction; no hyperparameter search.
                        centre,spread,beta,intercept=ridge_parameters(a)
                        row["fits"].append(dict(horizon_minutes=h,model=m,
                            latest_training_session=latest[h],training_sessions=count[h],
                            training_observations=a.n,centre=centre.tolist(),spread=spread.tolist(),
                            beta=beta.tolist(),intercept=intercept))
                        pred=intercept+((x-centre)/spread)@beta
                        np.testing.assert_allclose(pred,a.predict(x).ravel(),rtol=1e-12,atol=1e-12)
                        loss=(pred-yy.ravel())**2
                        phase=(sample.index.hour*60+sample.index.minute)%h==0
                        key=(d,h,m); ref=old.loc[key]; seen.add(key)
                        if (len(loss)!=ref.observations or phase.sum()!=ref.nonoverlap_n):
                            raise ValueError(f"Original target support differs: {key}")
                        np.testing.assert_allclose([loss.sum(),loss[phase].sum()],
                            [ref.loss_sum,ref.nonoverlap_loss_sum],rtol=1e-9,atol=1e-8,
                            err_msg=str(key))
                        max_error=max(max_error,abs(loss.sum()-ref.loss_sum))
                    if len(sample):
                        a.update(x,yy)
                if len(sample):
                    count[h]+=1; latest[h]=d
            rows.append(row)
    if seen!=set(old.index):
        raise ValueError("Not all original score rows reproduced")
    out=ROOT/ARCHIVE
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(dict(schema="structural-transition-v1",source_sha256=M1_SHA,
                        calendar=days,sessions=rows),allow_nan=False,separators=(",",":")),encoding="utf-8")
        releases=load_transition_releases(tmp)
        if len(releases)!=226 or sum(len(r.fits) for r in releases.values())!=744:
            raise ValueError("Incomplete structural transition archive")
        tmp.replace(out)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"PASS: 226 canonical profiles; 744 original fit rows; max session loss error {max_error:.3g}")
    print(ARCHIVE)


if __name__=="__main__":
    main()