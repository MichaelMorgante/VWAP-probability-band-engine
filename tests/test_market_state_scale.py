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