"""One-time restoration of the missing native empirical calibration objects.

Exact necessary batch primitives from adaptive_boundary_research and
sequential_boundary_research; no scoring, refitting, notebook execution
or raw data output. Runtime never imports this script.
"""
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtri

from scripts.build_adaptive_seasonality import ROOT, DATA, NY, M1_HASH, digest, admitted_inventory, load_quotes
from src.adaptive_boundary_reach import PARAMETERS as REACH_PARAMETERS, HORIZONS as LAW_HORIZONS, load_reach_releases
from src.adaptive_midpoint_terminal import PARAMETERS as MID_PARAMETERS, load_midpoint_releases
from src.adaptive_empirical_releases import ARCHIVE as OUTPUT, load_empirical_calibrations, reach_key, midpoint_key
from src.adaptive_occupancy import ARCHIVE as SHAPES
from src.adaptive_seasonality import PROFILE_ARCHIVE, load_seasonal_profiles
from src.adaptive_variation import HAR_ARCHIVE, load_har_releases

END=23340
SCORE_START=7200
BUCKET=900
LEVELS=np.array([.005,.05,.15,.85,.95,.995])
QCOLS=[f"empirical_q_{p:g}" for p in LEVELS]
SOLID_COLS=["reference","sigma","solid_3-","solid_2-","solid_1-","solid_1+","solid_2+","solid_3+"]
MINUTE=pd.Timedelta(minutes=1)
ORIGINS=np.arange(SCORE_START,END+1,15,dtype=int)
LAW_STEP={"Structural":60,"Local Gaussian":15,"Local empirical":15}
HAR_WINDOWS=(60,300,900)


def utc(date, clock):
    return pd.Timestamp(f'{date} {clock}', tz=NY).tz_convert('UTC')


def epoch_ms(stamp):
    return stamp.value // 1_000_000


def sample_at(ms, values, cutoffs):
    ix = np.searchsorted(ms, cutoffs, side='right') - 1
    known = ix >= 0
    safe = np.maximum(ix, 0)
    return ix, np.where(known, values[safe], np.nan), np.where(known, cutoffs-ms[safe], np.inf)


def continuous_runs(valid,seg):
    # Split at unavailable points and at changes of raw segment.
    edges=np.flatnonzero(np.r_[True,~valid[1:]|~valid[:-1]|(seg[1:]!=seg[:-1]),True])
    return ((a,b) for a,b in zip(edges[:-1],edges[1:]) if valid[a])


def local_centre(g,mu):
    t,_,p,seg,valid=g
    k=5/(mu+5)
    out=np.full(len(p),np.nan)
    for a,b in continuous_runs(valid,seg):
        elapsed=(t[a:b]-t[a])/1000
        if elapsed[-1]<5*mu:
            continue
        x=p[a]+lfilter([k],[1.,-(1-k)],p[a:b]-p[a])
        out[a:b]=np.where(elapsed>=5*mu,x,np.nan)
    return out


def residual_scale(e,seg,half_life):
    # Initialise with 60 valid squared prior-reference residuals; then recurse.
    q=np.full(len(e),np.nan)
    rho=2.**(-5/half_life)
    for a,b in continuous_runs(np.isfinite(e),seg):
        if b-a<60:
            continue
        seed=np.mean(e[a:a+60]**2)
        q[a+59]=seed
        if b>a+60:
            q[a+60:b]=lfilter([1-rho],[1.,-rho],e[a+60:b]**2,zi=[rho*seed])[0]
    return np.sqrt(np.where(q>0,q,np.nan))


def grid5(t,mid,limit,cutoff=END*1000):
    # Relative integer milliseconds; a prefix uses precisely the same clock.
    clock=np.arange(0,cutoff+1,5000,dtype=np.int64)
    if len(t)==0:
        return clock,np.full(len(clock),-1),np.full(len(clock),np.nan),np.zeros(len(clock),int),np.zeros(len(clock),bool)
    ix,p,age=sample_at(t,mid,clock)
    rawseg=np.cumsum(np.r_[True,np.diff(t)>limit*1000])
    seg=np.where(ix>=0,rawseg[np.maximum(ix,0)],0)
    return clock,ix,p,seg,(ix>=0)&(age<=limit*1000)


def local_batch(g):
    c=local_centre(g,60)
    _,_,p,seg,valid=g
    prior=np.r_[np.nan,c[:-1]]
    same=np.r_[False,seg[1:]==seg[:-1]]
    e=np.where(valid&same,p-prior,np.nan)
    return np.column_stack([c,residual_scale(e,seg,60)])


def local_publications(g,state,multipliers):
    c,d=state.T
    return g[0],np.column_stack([c,d,c[:,None]+d[:,None]*multipliers]),g[3]


def timeline(t,price,pub,values,limit,pub_segment=None,cutoff=END*1000):
    # The raw indices remain in recorded sequence; publication events occur after every tied quote.
    nq=np.searchsorted(t,cutoff,side='right'); npub=np.searchsorted(pub,cutoff,side='right')
    qt=t[:nq]; pt=pub[:npub]
    time0=np.r_[qt,pt]; kind0=np.r_[np.zeros(nq,np.int8),np.ones(npub,np.int8)]
    order=np.lexsort((np.arange(len(time0)),kind0,time0)); clock=time0[order]; kind=kind0[order]
    qi=np.maximum.accumulate(np.where(kind==0,order,-1)); pi=np.maximum.accumulate(np.where(kind==1,order-nq,-1))
    if nq==0 or npub==0:
        p=np.full(len(clock),np.nan); v=np.full((len(clock),8),np.nan)
        segment=np.zeros(len(clock),int); ambiguous=np.zeros(len(clock),bool)
        if nq:
            good=qi>=0; p[good]=price[qi[good]]
            rawseg=np.cumsum(np.r_[True,np.diff(qt)>limit*1000]); segment[good]=rawseg[qi[good]]
            tied=np.r_[False,np.diff(qt)==0]|np.r_[np.diff(qt)==0,False]; ambiguous[good]=tied[qi[good]]
        if npub:
            good=pi>=0; v[good]=values[pi[good]]
        return dict(time=clock,kind=kind,quote_ix=qi,pub_ix=pi,price=p,state=v,
                    ready=np.zeros(len(clock),bool),segment=segment,ambiguous=ambiguous)
    qsafe=np.maximum(qi,0); psafe=np.maximum(pi,0)
    rawseg=np.cumsum(np.r_[True,np.diff(qt)>limit*1000]); segment=np.where(qi>=0,rawseg[qsafe],0)
    p=np.where(qi>=0,price[qsafe],np.nan); v=values[psafe].copy()
    v[pi<0]=np.nan
    ready=(qi>=0)&(pi>=0)&(clock-qt[qsafe]<=limit*1000)&np.isfinite(v).all(axis=1)&(v[:,1]>0)&(v[:,2]<v[:,-1])
    if pub_segment is not None: ready &= pub_segment[psafe]==segment
    tied=np.r_[False,np.diff(qt)==0]|np.r_[np.diff(qt)==0,False]
    ambiguous=(qi>=0)&tied[qsafe]
    return dict(time=clock,kind=kind,quote_ix=qi,pub_ix=pi,price=p,state=v,ready=ready,segment=segment,ambiguous=ambiguous)


def law_origin(t,price,tl,system,limit,cutoff=END*1000):
    # Scheduled forecast follows all quote and publication transitions at this cutoff.
    step=LAW_STEP[system]; h0=LAW_HORIZONS[system][0]
    o=np.arange(SCORE_START*1000,cutoff+1,step*1000,dtype=np.int64)
    j=np.searchsorted(tl['time'],o,side='right')-1; safe=np.maximum(j,0)
    qi=tl['quote_ix'][safe]; pi=tl['pub_ix'][safe]; b=tl['state'][safe,2:]; p=tl['price'][safe]
    qsafe=np.maximum(qi,0)
    # Past-only persistence variance clock, native bid for structural, midpoint for local.
    g=np.arange(0,cutoff+1,1000,dtype=np.int64); ix,x,age=sample_at(t,price,g)
    rawseg=np.cumsum(np.r_[True,np.diff(t)>limit*1000]); sg=rawseg[np.maximum(ix,0)]
    valid=(ix>=0)&(age<=limit*1000)
    r=np.r_[np.nan,np.where(valid[1:]&valid[:-1]&(sg[1:]==sg[:-1]),np.diff(x),np.nan)]
    r2=r*r; c=np.r_[0.,np.cumsum(np.where(np.isfinite(r2),r2,0.))]; n=np.r_[0,np.cumsum(np.isfinite(r2))]
    k=o//1000; past=np.where(n[k+1]-n[k-299]==300,c[k+1]-c[k-299],np.nan)
    scale=np.sqrt(np.maximum(past,0)*h0/300)
    lower=np.sum(b<p[:,None],axis=1)-1; upper=6-np.sum(b>p[:,None],axis=1)
    ready=(j>=0)&(qi>=0)&(pi>=0)&tl['ready'][safe]&(o-t[qsafe]<=limit*1000)&np.isfinite(scale)&(scale>0)&(lower>=0)&(upper<6)
    # Exact equality to an intermediate line is not a future reach of that line: select strict neighbours.
    lo=np.clip(lower,0,5); hi=np.clip(upper,0,5); row=np.arange(len(o));
    ready &= (b[row,lo]<p)&(b[row,hi]>p)
    f=pd.DataFrame(dict(origin_ms=o,timeline_ix=j,quote_ix=qi,pub_ix=pi,price=p,scale=scale,lower=lo,upper=hi,ready=ready))
    for i in range(6): f[f'b{i}']=b[:,i]
    return f


def grid_inputs(ms,mid,start,step,limit):
    t=start+np.arange(0,END+1,step,dtype=np.int64)*1000
    ix,p,age=sample_at(ms,mid,t)
    # Same uninterrupted raw-quote segment convention as the reference research.
    segments=np.cumsum(np.r_[True,np.diff(ms)>limit*1000])
    seg=segments[np.maximum(ix,0)]
    valid=(ix>=0)&(age<=limit*1000)
    return t,ix,p,seg,valid


def grid_returns(g):
    _,_,p,seg,valid=g
    ok=valid[1:]&valid[:-1]&(seg[1:]==seg[:-1])
    return np.r_[np.nan,np.where(ok,np.diff(p),np.nan)]


def bucket_index(n,step):
    return np.maximum(0,(np.arange(n)*step-1)//BUCKET)


def forward_sum(x,origin,width):
    x=np.asarray(x,float); origin=np.asarray(origin,int)
    assert (origin>=0).all() and (origin+width<len(x)).all()
    valid=np.isfinite(x)
    sums=np.r_[0.,np.cumsum(np.where(valid,x,0.))]; count=np.r_[0,np.cumsum(valid)]
    a,b=origin+1,origin+width+1
    return np.where(count[b]-count[a]==width,sums[b]-sums[a],np.nan)


def variance_level(u2,step,half_life,warm_seconds=300):
    valid=np.isfinite(u2); edges=np.flatnonzero(np.diff(np.r_[False,valid,False].astype(np.int8)))
    rho=2.**(-step/half_life); out=np.full(len(u2),np.nan)
    for a,b in zip(edges[::2],edges[1::2]):
        if (b-a)*step<warm_seconds: continue
        z=lfilter([1-rho],[1.,-rho],u2[a:b],zi=[rho])[0]
        out[a:b]=np.where(np.arange(1,b-a+1)*step>=warm_seconds,z,np.nan)
    return out


def har_features(u):
    sq=pd.Series(u*u)
    return np.column_stack([np.log((sq.rolling(w//5,min_periods=w//5).sum()+1.)/(w//5+1.)).to_numpy() for w in HAR_WINDOWS])


def archive_candles():
    # The reach hash is byte-exact; retain the original research parser,
    # including its default floating conversion. Pack 2 uses round_trip
    # for other targets; do not change this archival reconstruction.
    path=DATA/"us100_cash_m1_utc_2025/us100_cash_m1_utc_2025.csv"
    if path.resolve()!=path.absolute() or digest(path)!=M1_HASH:
        raise ValueError("Original admitted M1 archive differs")
    m1=pd.read_csv(path,usecols=["datetime","open","high","low","close","tick_volume"])
    m1["datetime"]=pd.to_datetime(m1.datetime,utc=True)
    m1.index=pd.DatetimeIndex(m1.datetime)
    if (len(m1)!=348815 or not m1.index.is_unique or not m1.index.is_monotonic_increasing
            or not (m1.index.tz_convert(NY).year==2025).all()):
        raise ValueError("Unexpected 2025 M1 archive")
    return m1


def structural_publications(m1,d):
    # Reuse the original research runner: exact original structural float
    # path, only for archival restoration, not a second operational engine.
    from src.config import CONFIG
    from src.research_runner import run_historical_session
    start,anchor,end=(utc(d,t) for t in ("07:30","09:00","14:00"))
    ix=pd.date_range(start,end-MINUTE,freq="min")
    candles=m1.loc[ix].copy()
    if len(candles)!=390 or not candles.index.equals(ix):
        raise ValueError("Incomplete admitted candle context")
    if CONFIG["reference_type"]!="VWAP" or CONFIG["ewma_halflife"]!=15:
        raise ValueError("Original structural research configuration changed")
    r=run_historical_session(candles,CONFIG,anchor_utc=anchor)
    pub=pd.DatetimeIndex(r.available_at_utc).as_unit("ms").asi8-epoch_ms(start)
    np.testing.assert_array_equal(pub,(pd.DatetimeIndex(candles.datetime).as_unit("ms").asi8
                                       -epoch_ms(start))+60000)
    return pub,r[SOLID_COLS].to_numpy(float)


def prior_shape(d,archive):
    rows=archive.loc[archive.refit_date.le(d)]
    if rows.empty:
        return None
    a=rows.iloc[-1]
    if not a.latest_training_session<a.refit_date<=d:
        raise ValueError("Future occupancy shape")
    return float(a.rms_correction)*a[QCOLS].to_numpy(float)


def reach_atoms(t,price,tl,f,system):
    """Only the original normalized extrema and endpoints, on the same longest support."""
    hs=LAW_HORIZONS[system]
    end_ms=f.origin_ms.to_numpy()+hs[-1]*1000
    je=np.maximum(np.searchsorted(tl["time"],end_ms,side="right")-1,0)
    qe=tl["quote_ix"][je]
    esafe=np.maximum(qe,0)
    jsafe=np.maximum(f.timeline_ix.to_numpy(int),0)
    bad=np.r_[0,np.cumsum(~tl["ready"])]
    ok=(f.ready.to_numpy()&(end_ms<=END*1000)&(qe>=0)
        &(end_ms-t[esafe]<=5000)&(tl["segment"][jsafe]==tl["segment"][je])
        &(bad[je+1]-bad[jsafe]==0))
    rows={h:[] for h in hs}
    for a in f.loc[ok].itertuples(index=False):
        for h in hs:
            z=np.searchsorted(tl["time"],a.origin_ms+h*1000,side="right")-1
            raw=price[a.quote_ix:tl["quote_ix"][z]+1]
            x=(raw-a.price)/float(a.scale)
            rows[h].append((x.min(),x.max(),x[-1]))
    return {h:np.asarray(rows[h],dtype="<f8").reshape(-1,3) for h in hs}


def midpoint_ratios(d,profile,g1,g5,state,har):
    """Reproduce the terminal study's common support; only primary 30/60 atoms."""
    r1,r5=grid_returns(g1),grid_returns(g5)
    s1=np.asarray(profile.mid1)[bucket_index(len(r1),1)]
    s5=np.asarray(profile.mid5)[bucket_index(len(r5),5)]
    q1=variance_level(r1*r1/s1,1,60)
    xhar=har_features(r5/np.sqrt(s5))
    centre,width=state.T
    out={}
    for h in (30,60):
        o=ORIGINS[ORIGINS+h<=END]; j=o//5
        A=forward_sum(s1,o,h)
        past=forward_sum(r1*r1,o-300,300)/forward_sum(s1,o-300,300)
        scales=[np.sqrt(past*A),width[j],np.sqrt(q1[o]*A)]
        if h==60:
            key=(d[:7],h)
            if key not in har.index:
                continue  # original pre-April training exclusion
            row=har.loc[key]
            if not row.latest_training_session<row.refit_date:
                raise ValueError("Invalid HAR release chronology")
            if d<row.refit_date:
                continue
            m=np.array([row[f"mean{w}"] for w in HAR_WINDOWS],float)
            s=np.array([row[f"sd{w}"] for w in HAR_WINDOWS],float)
            b=np.array([row[f"beta{w}"] for w in HAR_WINDOWS],float)
            scales.append(np.sqrt(A*np.exp(row.intercept+((xhar[j]-m)/s)@b)))
        y=forward_sum(r1,o,h)
        z=np.column_stack(scales)
        good=(g5[4][j]&np.isfinite(g5[2][j])&np.isfinite(centre[j])
              &np.isfinite(z).all(axis=1)&(z>0).all(axis=1)&np.isfinite(y))
        out[h]=np.asarray(y[good]/scales[2][good],dtype="<f8")
    return out


def main():
    inv=admitted_inventory()
    m1=archive_candles()
    reach=load_reach_releases(ROOT/REACH_PARAMETERS)
    mid=load_midpoint_releases(ROOT/MID_PARAMETERS)
    profiles=load_seasonal_profiles(ROOT/PROFILE_ARCHIVE)
    # Original default-parser occupancy/HAR multiplication is significant
    # for byte-exact reach reconstruction. Verify frozen source first.
    raw=(ROOT/SHAPES).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!="5b593e758de2a3db5173a84c909d34774487a4f3aa2cd9b81fa224c8cdfaa5fa":
        raise ValueError("Frozen occupancy parameters differ")
    shape=pd.read_csv(ROOT/SHAPES,dtype={"refit_date":str,"latest_training_session":str})
    load_har_releases(ROOT/HAR_ARCHIVE)
    har=pd.read_csv(ROOT/HAR_ARCHIVE,dtype={"refit_date":str,"latest_training_session":str})
    har=har.loc[har.model.eq("HAR-RV 5s")&har.horizon.isin([60,300])].copy()
    har["month"]=har.refit_date.str[:7]
    har=har.set_index(["month","horizon"])
    last=max(r.latest_training_session for r in (*reach,*mid))
    rows={}
    days=[d for d in inv.index if date.fromisoformat(d)<=last]
    for k,d in enumerate(days,1):
        dt=date.fromisoformat(d)
        ms,bid,ask=load_quotes(d,inv)
        start=epoch_ms(utc(d,"07:30")); t=ms-start; midpoint=(bid+ask)/2
        pub,solid=structural_publications(m1,d)
        g=grid5(t,midpoint,5); state=local_batch(g)
        geometries={"Structural":(pub,solid,None,bid),
                    "Local Gaussian":(*local_publications(g,state,ndtri(LEVELS)),midpoint)}
        emp=prior_shape(d,shape)
        if emp is not None:
            geometries["Local empirical"]=(*local_publications(g,state,emp),midpoint)
        for system,(pt,v,seg,price) in geometries.items():
            tl=timeline(t,price,pt,v,5,seg)
            f=law_origin(t,price,tl,system,5)
            for h,a in reach_atoms(t,price,tl,f,system).items():
                if len(a):
                    rows[reach_key(system,h,dt)]=a
            del tl,f
        if dt in profiles:
            g1=grid_inputs(ms,midpoint,start,1,5)
            g5=grid_inputs(ms,midpoint,start,5,5)
            for h,a in midpoint_ratios(d,profiles[dt],g1,g5,state,har).items():
                rows[midpoint_key(h,dt)]=a  # even empty scheduled training sessions count
        if k%20==0 or k==len(days):
            print(f"Native calibration extraction: {k}/{len(days)}",flush=True)
    output=ROOT/OUTPUT
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(tmp,**rows)
        recovered=load_empirical_calibrations(tmp,reach,mid)
        if len(recovered.reach)!=52 or len(recovered.midpoint)!=17:
            raise ValueError("Incomplete empirical restoration")
        tmp.replace(output)
    finally:
        if tmp.exists():
            tmp.unlink()
    print("PASS: 52 exact reach hashes; 17 midpoint released sample counts, RMS, means and quantiles.")
    print(f"{OUTPUT} | SHA256 {recovered.archive_sha256}")


if __name__=="__main__":
    main()