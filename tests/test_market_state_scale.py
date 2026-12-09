import numpy as np
import pandas as pd
from src.market_state import state_features, forward_targets
from src.market_state_scale import (CONTINUOUS_MODELS, continuous_panel, outcome_grid,
    local_variances, capture_ratio_parameters, ratio_from_parameters, select_scale_candidates)
from src.market_state_latent import walk_outcomes


def session(date='2025-01-02',seed=3):
    rng=np.random.default_rng(seed)
    start=pd.Timestamp(date+' 14:00',tz='UTC')
    ix=pd.date_range(start+pd.Timedelta(minutes=1),periods=300,freq='min')
    n=len(ix); c=pd.Series(1000+np.cumsum(rng.normal(0,2,n)),index=ix)
    ref=c.expanding().mean(); sig=(c-ref).pow(2).ewm(halflife=15,adjust=False).mean().pow(.5).clip(lower=1e-10)
    r2=c.diff().pow(2).ewm(span=20,adjust=True,min_periods=20).mean()
    x=pd.DataFrame({'close':c,'open':c.shift().fillna(c.iloc[0]),'high':pd.concat([c,c.shift().fillna(c.iloc[0])],axis=1).max(axis=1)+.2,
        'low':pd.concat([c,c.shift().fillna(c.iloc[0])],axis=1).min(axis=1)-.2,'reference':ref,'sigma':sig,
        'base_scale_1':r2.pow(.5),'base_scale_15':(15*r2).pow(.5),'seasonal_variance':1.,'seasonal_level':4.,
        'tick_volume':rng.integers(60,150,n),'activity_expectation':50.,'ath_direction':'NONE','up_lane':False,
        'down_lane':False,'reference_weight':1/np.arange(1,n+1),'occupancy_position':.5,
        'eligible_origin':(ix>=start+pd.Timedelta(minutes=30))&(ix<ix[-1])},index=ix)
    x.loc[x.index[-1],'base_scale_1']=np.nan
    x.loc[x.index[-15:],'base_scale_15']=np.nan
    return x



def test_causal_block_hold():
    x=session(); f=state_features(x); z=continuous_panel(x,f)
    assert z.block_age.between(0,14).all()
    for i,t in enumerate(z.index):
        block=t-pd.Timedelta(minutes=z.loc[t,'block_age'])
        assert block<=t
        assert z.loc[t,'block_level']==z.loc[block,'block_level'] or (pd.isna(z.loc[t,'block_level']) and pd.isna(z.loc[block,'block_level']))
    prefix=continuous_panel(x.iloc[:151],f.iloc[:151])
    pd.testing.assert_frame_equal(prefix,z.loc[prefix.index],check_freq=False)
    # Missing block at a scheduled observation cannot inherit an older valid value.
    xx=x.copy(); t=z.index[60]; assert z.loc[t,'block_age']==0
    xx.loc[t,'seasonal_variance']=np.nan
    zz=continuous_panel(xx,state_features(xx))
    assert zz.loc[t:t+pd.Timedelta(minutes=14),'block_level'].isna().all()


def test_ratio_archive_matches_inherited_ridge():
    work={}
    for i,d in enumerate(pd.date_range('2025-01-02',periods=44)):
        date=d.strftime('%Y-%m-%d'); x=session(date,i); f=state_features(x)
        work[date]=outcome_grid(x,continuous_panel(x,f),forward_targets(x,f),15,local_variances(x))
    scores,_,_=walk_outcomes(work,15,CONTINUOUS_MODELS)
    p,a=capture_ratio_parameters(work)
    assert len(p)==4*4
    b=scores.loc[scores.task.eq('RV QLIKE')&scores.model.isin(CONTINUOUS_MODELS)].set_index(['session_date','model']).sort_index()
    a=a.set_index(['session_date','model']).sort_index()
    np.testing.assert_allclose(b.loss_sum,a.qlike_sum,rtol=1e-12)
    assert b.index.equals(a.index)
    last=p.iloc[-1]; z=work[last.session_date].dropna(subset=CONTINUOUS_MODELS[last.model])
    raw=ratio_from_parameters(z,last)
    assert raw.index.equals(z.index) and np.isfinite(raw).all()



def test_scale_screen():
    rows=[]
    for m in CONTINUOUS_MODELS:
        for track in ('canonical','extended'):
            conclusion='candidate' if track=='extended' else 'inconclusive interval'
            if m=='Continuous dynamics' and track=='canonical': conclusion='benchmark'
            rows.append(dict(track=track,task='RV QLIKE',horizon=15,block=10,candidate=m,benchmark='Local H15',conclusion=conclusion))
    for track in ('canonical','extended'):
        rows.append(dict(track=track,task='RV QLIKE',horizon=15,block=10,candidate='Continuous + structure',benchmark='Continuous measurements',conclusion='candidate' if track=='extended' else 'inconclusive interval'))
    screen=select_scale_candidates(pd.DataFrame(rows)).set_index('model').screen_pass
    assert screen.to_dict()=={'Continuous level':True,'Continuous dynamics':False,'Continuous measurements':True,'Continuous + structure':True}

from scipy import stats, integrate
from src.market_state_scale import (future_observations, student_terminal_scores,
    boundary_scores, inherited_reference_scale)


def test_future_windows():
    x=session()
    for h in (1,15):
        ob=future_observations(x,h)
        for i in (0,80,180):
            w=x.iloc[i+1:i+h+1]
            np.testing.assert_allclose(ob.iloc[i],[w.close.iloc[-1],w.high.max(),w.low.min()])
        assert ob.tail(h).isna().all().all()



def test_student_crps_and_boundary_conventions():
    nu=6.; y=np.array([-1.3,0.,2.]); rms=np.array([2.,1.,4.]); sc=student_terminal_scores(y,rms,nu)
    for v,s,a in zip(y,rms*np.sqrt((nu-2)/nu),sc['crps']):
        cdf=lambda t:stats.t.cdf(t/s,nu)
        numerical=integrate.quad(lambda t:cdf(t)**2,-np.inf,v)[0]+integrate.quad(lambda t:(1-cdf(t))**2,v,np.inf)[0]
        np.testing.assert_allclose(a,numerical,rtol=1e-9)
    c=np.array([100.,100.]); b=np.array([[97.,98.,99.,100.,101.,102.],[97.,98.,99.,100.,101.,102.]])
    ob={'terminal':np.array([101.,99.]),'upper':np.array([102.,101.]),'lower':np.array([98.,98.])}
    k=np.array([0.,1.,1.,2.,3.]); a=boundary_scores(c,ob,b,np.ones(2),nu,k,k)
    assert not a['active'][:,3].any()
    assert a['p_reach'][0,4]==.8 and a['p_reach'][0,5]==.4
    assert a['y_term'][0,4] and a['y_reach'][0,5]
    assert np.isfinite(a['rps']).all() and np.isfinite(a['zone_brier']).all()



def test_reference_scale():
    x=session(); par={'scale_correction':1.2,'conditional_alpha':.2,'conditional_beta':0.,'conditional_median_scale':1.,'conditional_clip_lower':-1.,'conditional_clip_upper':1.}
    np.testing.assert_allclose(inherited_reference_scale(x,1,par),1.2*x.base_scale_1,equal_nan=True)
    np.testing.assert_allclose(inherited_reference_scale(x,15,par),np.exp(.1)*x.base_scale_15,equal_nan=True)



def test_joint_path_law_and_empirical_crps():
    from src.market_state_scale import (joint_path_statistics, prepare_empirical_terminal,
        empirical_terminal_scores, joint_boundary_scores, joint_coherence)
    x=session(); ix,paths=joint_path_statistics(x)
    assert len(ix)>0 and len(paths[1])==len(paths[15])==len(ix)
    assert (paths[15][:,1]>=paths[1][:,1]).all() and (paths[15][:,2]>=paths[1][:,2]).all()
    for h in (1,15):
        a=np.sort(paths[h][:,0]); y=np.array([-1.,0.,2.]); s=np.array([1.,2.,3.]); sc=empirical_terminal_scores(y,s,prepare_empirical_terminal(a))
        for i in range(len(y)):
            p=a*s[i]
            brute=np.abs(p-y[i]).mean()-.5*np.abs(p[:,None]-p[None,:]).mean()
            np.testing.assert_allclose(sc['crps'][i],brute,atol=1e-12)
        c=x.close.loc[ix]; b=c.to_numpy()[:,None]+np.array([-3,-2,-1,1,2,3]); scale=x.base_scale_1.loc[ix]*1.4
        result=joint_boundary_scores(c,future_observations(x,h).loc[ix],b,scale,np.sort(paths[h],axis=0))
        coh=joint_coherence(result,c,b,prior if h==15 else None)
        assert all(v==0 for k,v in coh.items() if k.endswith('_violations'))
        prior=result['p_reach']



def test_vectorized_session_bootstrap_parity():
    from src.market_state_scale import paired_scale_intervals
    from src.market_state_prospective import paired_intervals
    rng=np.random.default_rng(19); dates=pd.date_range('2025-01-01',periods=80).strftime('%Y-%m-%d').tolist()
    rows=[]
    for d in dates[5:-5]:
        n=int(rng.integers(1,30)); k=n//2
        for m in ('baseline','candidate','alternative'):
            x=rng.uniform(size=n)
            rows.append(dict(track='canonical',task='synthetic',horizon=15,model=m,session_date=d,
                observations=n,loss_sum=x.sum(),nonoverlap_n=k,nonoverlap_loss_sum=x[:k].sum()))
    scores=pd.DataFrame(rows); calendar={'canonical':dates}; contrasts=[('candidate','baseline'),('alternative','baseline')]
    a=paired_intervals(scores,calendar,contrasts); b=paired_scale_intervals(scores,calendar,contrasts)
    pd.testing.assert_frame_equal(a,b,rtol=1e-10,atol=1e-12)



def test_compact_clock_partition():
    from src.market_state_scale import compact_session_scores, expand_session_scores
    rows=[]
    for h in (1,15):
        key=dict(track='canonical',session_date='2025-01-02',horizon=h,law='Uniform joint empirical',boundary_system='Structural VWAP',task='Directional reach',model='Inherited scale')
        rows.extend([{**key,'view':'All minutes','observations':12,'loss_sum':3.1},
                     {**key,'view':'M15 grid','observations':2,'loss_sum':.2}])
    t=expand_session_scores(compact_session_scores(pd.DataFrame(rows)))
    b=t.loc[t.view.eq('Between grid')].set_index('horizon')
    assert b.observations.eq(10).all()
    np.testing.assert_allclose(b.loss_sum,2.9)
    assert b.loc[1,'nonoverlap_n']==10 and b.loc[15,'nonoverlap_n']==0