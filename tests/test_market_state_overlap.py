import numpy as np
import pandas as pd
from src.market_state_overlap import (independent_variance_target, minute_phase,
    capture_transition, losses_from_capture, phase_pairs, phase_bootstrap_input,
    standardize_phase_context)


def clock(date='2025-01-02', n=100):
    return pd.date_range(f'{date} 14:01', periods=n, freq='min', tz='UTC')


def test_independent_target_and_zero_variance():
    ix=clock()
    r=np.r_[np.arange(1.,41),np.zeros(20),np.arange(1.,40)]
    c=pd.Series(np.r_[100.,100.+np.cumsum(r)],index=ix)
    q=independent_variance_target(c,15)
    for i in (20,35,40,60,80):
        past=np.mean(r[i-20:i]**2); future=np.mean(r[i:i+15]**2)
        assert np.isclose(q.past_variance.iloc[i],past)
        assert np.isclose(q.future_variance.iloc[i],future)
        if past>0 and future>0:
            assert np.isclose(q.target.iloc[i],np.log(future/past))
        else: assert pd.isna(q.target.iloc[i])
    assert q.target.iloc[:20].isna().all() and q.target.iloc[-15:].isna().all()


def test_capture_chronology_and_phase_partition():
    rng=np.random.default_rng(42); sessions={}
    for day in pd.date_range('2025-01-02',periods=6):
        date=day.strftime('%Y-%m-%d'); ix=clock(date)
        x=rng.normal(size=len(ix)); y=rng.normal(size=len(ix))
        z=pd.DataFrame({'x':x,'z':rng.normal(size=len(ix)), 'target':y,'eligible':True},index=ix)
        z.iloc[-15:,z.columns.get_loc('target')]=np.nan
        z.iloc[30,z.columns.get_loc('target')]=np.nan
        sessions[date]=z
    models={'base':['x'],'full':['x','z']}
    p,s,r=capture_transition(sessions,15,models,min_sessions=2)
    assert (p.last_training_target<p.index).all()
    assert (~p.target_defined).any()
    last=next(reversed(sessions)); changed={k:v.copy() for k,v in sessions.items()}
    changed[last]['target']+=100
    other,_,_=capture_transition(changed,15,models,min_sessions=2)
    pd.testing.assert_frame_equal(p.filter(like='pred::'),other.filter(like='pred::'))
    l=losses_from_capture(p); g=phase_pairs(p,[('full','base')],['phase'])
    assert g.observations.sum()==len(l)
    np.testing.assert_allclose(g.delta_sum.sum(),(l.full-l.base).sum())
    direct=l.loc[p.loc[l.index,'phase'].eq(0),'full'].sum()
    np.testing.assert_allclose(direct,s.loc[s.model.eq('full'),'nonoverlap_loss_sum'].sum())
    bs,pairs=phase_bootstrap_input(p,15,'full','base')
    assert len(pairs)==15 and len(bs)>0
    np.testing.assert_array_equal(minute_phase(p.index,15),minute_phase(p.index.tz_convert('America/New_York'),15))


def test_composition_decomposition():
    q=pd.DataFrame({'phase':[0,0,1,1],'time_bucket':[0,1,0,1],
                    'observations':[90,10,10,90],'delta_loss':[-1.,1.,-1.,1.]})
    result=standardize_phase_context(q)
    np.testing.assert_allclose(result.standardized_delta,0.)
    np.testing.assert_allclose(result.observed_common_delta,[-.8,.8])
    np.testing.assert_allclose(result.composition_component,[-.8,.8])


def test_nonoverlapping_measurements_and_gaps():
    from src.market_state_overlap import emission_probes, exact_lag_correlation, contiguous_support
    ix=clock(n=100)
    rng=np.random.default_rng(7)
    r=rng.normal(size=len(ix)-1)
    x=pd.DataFrame({'close':np.r_[100,100+np.cumsum(r)],'seasonal_variance':1.,
                    'seasonal_level':1.,'eligible_origin':True},index=ix)
    f=pd.DataFrame({c:np.ones(len(ix)) for c in ('volatility_log_level','volatility_log_ratio',
        'structural_change_20','structural_scale_ratio','reference_weight','activity_log_ratio','surprise_1')},index=ix)
    for L in (5,15,30):
        p=emission_probes(x,f,L)
        assert (p.index[1:]-p.index[:-1]==pd.Timedelta(minutes=L)).all()
        for t,v in p.block_level.dropna().items():
            i=ix.get_loc(t)
            np.testing.assert_allclose(v,np.log(np.mean(r[i-L:i]**2)))
        n=len(x)//2
        pp=emission_probes(x.iloc[:n],f.iloc[:n],L)
        pd.testing.assert_frame_equal(pp,p.loc[pp.index],check_freq=False)
    a=pd.Series([1.,2.,np.nan,4.,5.],index=pd.date_range('2025-01-02',periods=5,freq='5min',tz='UTC'))
    assert contiguous_support(a,5)==(2,2,2)
    assert exact_lag_correlation(a,5)[0]==2