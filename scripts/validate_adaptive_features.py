"""Focused frozen-definition parity for features and target-specific variation."""
import ast
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtri

from scripts.build_adaptive_seasonality import admitted_inventory,load_m1,load_quotes
from src.adaptive_clock import BidBar, PreviousQuoteGrid, Quote, SessionClock
from src.adaptive_distribution import build_session_state
from src.market_state_response import local_variances,variance_forecasts
from src.adaptive_features import CONTEXT, OWN, GeometryContext, NativeReturns, scheduled_price_context
from src.adaptive_geometry import LocalState
from src.adaptive_seasonality import PROFILE_ARCHIVE,load_seasonal_profiles
from src.adaptive_terminal_state import FINE_ARCHIVE,MinutePredictiveState,bid_origin_features,load_fine_releases,fine_variances
from src.adaptive_variation import HAR_ARCHIVE,MidpointVariation,load_har_releases

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"artifacts/validation/adaptive_feature_variation_parity.csv"
FIXTURES=("2025-07-09","2025-10-31")
END=23340
BASE="m60_H60_5s"
ATOL=1e-8


def functions(name, names, **env):
    """Only selected frozen function definitions; no notebook execution."""
    n=json.loads((ROOT/"notebooks"/name).read_text(encoding="utf-8"))
    found=[]
    for cell in n["cells"]:
        if cell["cell_type"]!="code": continue
        code="".join(cell["source"])
        if any(f"def {k}(" in code for k in names):
            found.extend(x for x in ast.parse(code).body if isinstance(x,ast.FunctionDef) and x.name in names)
    assert len(found)==len(names) and {x.name for x in found}==set(names)
    env.update(np=np,pd=pd,lfilter=lfilter)
    exec(compile(ast.Module(body=found,type_ignores=[]),name,"exec"),env)
    return env


def as_float(values):
    return np.asarray(values,dtype=float)


def main():
    inv,m1=admitted_inventory(),load_m1()
    profiles=load_seasonal_profiles(ROOT/PROFILE_ARCHIVE)
    har=load_har_releases(ROOT/HAR_ARCHIVE)
    fine=load_fine_releases(ROOT/FINE_ARCHIVE)
    arch=functions("research/reference_geometry/adaptive_architecture_research.ipynb",
        {"sample_at","native_context","grid_clock","ghost_batch","continuous_runs","visible_index","scheduled"},
        END=END,SCORE_START=7200,ORIGINS=np.arange(7200,END+1,15),
        CONTEXT=CONTEXT,OWN=OWN,MULT=ndtri([.005,.05,.15,.85,.95,.995]),
        CANDIDATES={BASE:(60,60,5)},MODELS=(BASE,))
    vol=functions("research/volatility_and_dynamics/conditional_volatility_research.ipynb",
        {"sample_at","sampled_returns","bucket_index","forward_sum","variance_level","local_frame","har_features","predict_loglink"},
        BUCKET=900,END=END,SCORE_START=7200,N_BUCKETS=26,HORIZONS=(30,60,300),
        HAR_WINDOWS=(60,300,900),MODELS=("Seasonal","Trailing 5s W300","EWMA 5s H60","EWMA 5s H300","EWMA 1s H60"))
    bridge=functions("research/distributions/dynamic_distribution_research.ipynb",{"bridge_window"})
    checks=[]
    def compare(d,lim,name,actual,expected,discrete=False):
        a,b=np.asarray(actual),np.asarray(expected)
        assert a.shape==b.shape,(d,lim,name,a.shape,b.shape)
        if discrete:
            np.testing.assert_array_equal(a,b)
            mask=np.ones(a.shape,dtype=bool)
        else:
            a,b=as_float(a),as_float(b)
            mask=np.isfinite(b)
            np.testing.assert_array_equal(np.isfinite(a),mask,err_msg=name)
            np.testing.assert_allclose(a,b,atol=ATOL,rtol=0,equal_nan=True,err_msg=name)
        assert mask.any(),(name,"empty comparison")
        err=0. if discrete else float(np.abs(a[mask]-b[mask]).max())
        checks.append(dict(session=d,age_limit_s=lim,check=name,finite_values=int(mask.sum()),max_abs_difference=err,passed=True))

    for d in FIXTURES:
        clock=SessionClock(date.fromisoformat(d)); start=clock.context_ms
        profile=profiles[clock.session]
        ms,bid,ask=load_quotes(d,inv); t=ms-start; mid=(bid+ask)/2
        ix=pd.date_range(pd.Timestamp(start,unit="ms",tz="UTC"),periods=390,freq="min")
        c=m1.loc[ix]
        pub=ix.as_unit("ms").asi8-start+60000; close=c.close.to_numpy(float)
        base=build_session_state(c.close.iloc[90:],profile.bid_profile(clock),horizons=(1,15),lookback=20)
        for lim in (5,2):
            # Independent batch oracles from frozen source.
            s1=vol["sampled_returns"](ms,mid,start,start+END*1000,1,lim)
            s5=vol["sampled_returns"](ms,mid,start,start+END*1000,5,lim)
            season={1:np.array(profile.mid1),5:np.array(profile.mid5)}
            frames,u5,_=vol["local_frame"](s1,s5,season)
            har_x=vol["har_features"](u5)
            local_grid=arch["grid_clock"](t,mid,lim,5)
            local_state=arch["ghost_batch"](local_grid,60,60,5)
            local_expected=arch["scheduled"](t,mid,ask-bid,lim,{5:local_grid},{BASE:local_state})
            bid_origins=np.arange(7200000,(END-300)*1000+1,60000)
            bid_expected,_=arch["native_context"](t,bid,ask-bid,bid_origins,lim,25.,300)
            minute=MinutePredictiveState(clock,profile)
            v=MidpointVariation(clock,profile,lim,har)
            bh=NativeReturns(clock,step_s=1,age_limit_s=lim,native_price="bid")
            strict=NativeReturns(clock,step_s=5,age_limit_s=lim,native_price="bid",strict_before=True)
            local=LocalState(clock); geo=GeometryContext(BASE)
            grids={k:PreviousQuoteGrid(clock,step_s=step,age_limit_s=lim,strict_before=(k=="strict"))
                   for k,step in (("one",1),("five",5),("strict",5))}
            ptr={k:0 for k in grids}
            def advance(k,o):
                g=grids[k]; j=ptr[k]
                end=int(np.searchsorted(ms,o,side="left" if k=="strict" else "right"))
                for i in range(j,end):
                    g.observe(Quote(int(ms[i]),i,float(bid[i]),float(ask[i])))
                ptr[k]=end
                return g.publish(o)
            price_mid=[]; price_bid=[]; geometry=[]; history={h:[] for h in (30,60,300)}
            origins=[]; vals=[]; minute_rv=[]
            for elapsed in range(END+1):
                o=start+elapsed*1000
                a=advance("one",o); v.update(1,a); bh.update(a)
                if elapsed%5==0:
                    a=advance("five",o); v.update(5,a); geo.update(local.update(a))
                    strict.update(advance("strict",o))
                if elapsed and elapsed%60==0:
                    j=elapsed//60-1; row=c.iloc[j]
                    bar=BidBar(o-60000,float(row.open),float(row.high),float(row.low),float(row.close),float(row.tick_volume))
                    minute.update(bar,as_of_ms=o)
                if elapsed>=7200 and elapsed%15==0 and elapsed<=END-30:
                    for h in history:
                        if elapsed<=END-h:
                            history[h].append({x.model:x.expected_rv for x in v.issue(o,h)})
                    if elapsed<=END-60:
                        ct=scheduled_price_context(v.one,o); price_mid.append(ct)
                        geometry.append(geo.features(ct))
                if elapsed>=7200 and elapsed%60==0:
                    if elapsed<=END-300:
                        price_bid.append(scheduled_price_context(bh,o))
                    if elapsed<=END-900:
                        lo,hi=np.searchsorted(ms,o,side="left"),np.searchsorted(ms,o,side="right")
                        group=tuple(Quote(int(ms[i]),i,float(bid[i]),float(ask[i])) for i in range(lo,hi))
                        f=bid_origin_features(minute,strict,o,closed_origin_group=group)
                        if elapsed%900==0:
                            minute_rv.append({z.model:z.expected_rv for z in minute.variation(o)})
                        origins.append(f)
                        vals.append({r.model:r.variance for r in fine_variances(f,fine)})
            for label,actual,expected in (("midpoint",price_mid,local_expected),("bid",price_bid,bid_expected)):
                ready=np.asarray([f.ready for f in actual]); ref=expected.context_ready.to_numpy(bool)
                compare(d,lim,label+"_price_context_ready",ready,ref,True)
                compare(d,lim,label+"_price_context",as_float([f.values for f in actual])[ready],expected.loc[ref,list(CONTEXT)].to_numpy())
            ready=np.asarray([x is not None for x in geometry]); ref=local_expected[BASE+"_ready"].to_numpy(bool)
            compare(d,lim,"ghost_context_ready",ready,ref,True)
            compare(d,lim,"ghost_context",as_float([x for x in geometry if x is not None]),
                    local_expected.loc[ref,[BASE+"__"+k for k in OWN]].to_numpy())
            for h,rows in history.items():
                frame=frames[h]
                for model in ("Seasonal","EWMA 1s H60","EWMA 5s H300"):
                    compare(d,lim,f"{h}s_{model}",[x[model] for x in rows],frame[model].to_numpy())
                elapsed=frame.origin_s.to_numpy(int)
                past_a=vol["forward_sum"](season[1][vol["bucket_index"](END+1,1)],elapsed-300,300)
                p=frame.past_RV300.to_numpy()
                compare(d,lim,f"{h}s_persistence",[x["Past-level persistence"] for x in rows],
                    np.where(p>0,p/past_a*frame.seasonal_sum.to_numpy(),np.nan))
                if h in (60,300):
                    r=max((r for r in har if r.horizon_s==h and r.effective<=clock.session),key=lambda r:r.effective)
                    x=har_x[elapsed//5]; ready=np.isfinite(x).all(axis=1)
                    expected=np.full(len(x),np.nan)
                    expected[ready]=vol["predict_loglink"](x[ready],(np.array(r.mean),np.array(r.sd),np.r_[r.intercept,r.beta]))*frame.seasonal_sum.to_numpy()[ready]
                    compare(d,lim,f"{h}s_HAR",[z["HAR-RV 5s"] for z in rows],expected)
            wanted=base.loc[pd.to_datetime([x.origin_ms for x in origins],unit="ms",utc=True)]
            for attr,col in (("base_m1","base_scale_1"),("base_m15","base_scale_15"),("naive_m15","naive_scale_15")):
                compare(d,lim,attr,[getattr(x,attr) for x in origins],wanted[col].to_numpy())
            x=base.copy()
            prof=profile.bid_profile(clock)
            x["seasonal_variance"]=prof.to_numpy()
            x["seasonal_level"]=np.repeat(profile.bid60,15)[1:].mean()
            y=variance_forecasts(x,local_variances(x),15)
            offsets=np.array([f.origin_ms-start for f in origins])
            take=np.flatnonzero(offsets%900000==0)
            selected=wanted.index[take]
            p=x.close.diff().pow(2).rolling(15).sum()
            past_A=x.seasonal_variance.rolling(15).sum()
            future_A=sum(x.seasonal_variance.shift(-j) for j in range(1,16))
            y["Past-level persistence"]=(p.where(p.gt(0))/past_A)*future_A
            for model in minute_rv[0]:
                compare(d,lim,"minute_RV_"+model,[z[model] for z in minute_rv],y.loc[selected,model].to_numpy())
            past60=[]; past5=[]; fr=[]; pr=[]
            for f in origins:
                o=f.origin_ms-start; window=np.arange(o-900000,o+1,5000)
                g,m,p5,p2=bridge["bridge_window"](t,bid,pub,close,window)
                jj=np.searchsorted(pub,window[::12])
                r60=float(np.square(np.diff(close[jj])).sum())
                r5=float(np.square(g).sum()) if p5 else np.nan
                # The frozen bridge stores primary past5 even when strict is unsupported;
                # production exposes this only on the chosen support convention.
                supported=p5 if lim==5 else p2
                past60.append(r60); past5.append(r5 if supported else np.nan)
                fr.append(bool(supported and r60>0 and r5>0 and f.base_m15>0 and f.naive_m15>0))
                lo=np.searchsorted(t,o,side="left"); hi=np.searchsorted(t,o,side="right")
                a=f.base_m1; s=f.native_bid
                pr.append(bool(lo and o-t[lo-1]<=lim*1000 and bid[lo-1]==s and a>0
                               and not ((bid[lo:hi]<=s-.5*a)|(bid[lo:hi]>=s+.5*a)).any()))
            compare(d,lim,"bridge_past60",[f.past60 for f in origins],past60)
            compare(d,lim,"bridge_past5",[f.past5 for f in origins],past5)
            compare(d,lim,"Fine origin readiness",[f.fine_ready for f in origins],fr,True)
            compare(d,lim,"Path origin readiness",[f.path_ready for f in origins],pr,True)
            r=max(x.effective for x in fine if x.effective<=clock.session)
            tab=pd.read_csv(ROOT/FINE_ARCHIVE,float_precision="round_trip")
            tab=tab.loc[tab.release.eq(r.isoformat())].set_index("model")
            valid=np.array(fr)
            source=np.column_stack(([f.naive_m15 for f in origins],[f.base_m15 for f in origins],past60,past5))[valid]
            naive,b,p60,p5=source.T
            raw=np.column_stack((np.log(naive),np.log(p60/b**2),np.log(p5/p60)))
            for name in vals[0]:
                row=tab.loc["RV fine" if name=="Fine RV transfer" else name]
                dims=("naive","minute","fine")
                x=np.clip(raw-np.array([row[k+"_center"] for k in dims]),
                          [row[k+"_lo"] for k in dims],[row[k+"_hi"] for k in dims])
                beta=row[["beta_"+k for k in dims]].dropna().to_numpy(float)
                expect=np.full(len(valid),np.nan)
                expect[valid]=b*b*np.exp(float(row.alpha)+x[:,:len(beta)]@beta)
                if name=="Fine RV transfer": expect[valid]*=row.rv_transfer
                compare(d,lim,name+"_variance",[z[name] for z in vals],expect)
    frame=pd.DataFrame(checks)
    assert len(frame)==148 and frame.passed.all()
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(OUTPUT,index=False)
    print(frame.to_string(index=False))
    print(f"PASS: {len(frame)} feature/variation comparisons; max absolute error {frame.max_abs_difference.max():.3g}")
    print(OUTPUT.relative_to(ROOT))


if __name__=="__main__":
    main()