import numpy as np
import pandas as pd
import pytest
from src.market_state_evaluation import (PriorLaws,forecast,principal_scores,Calibration,exact_logs,SeasonalState,CLOCKS,TZ,MINUTE)
from src.market_state import state_features
from src.market_state_evaluation_diagnostics import event_prob,response_prob,RegressionState
from src.market_state_evaluation_protocol import CANDIDATES


def synthetic_candles(date,seed):
    rng=np.random.default_rng(seed)
    w={'session_date':date,**{k:pd.Timestamp(f'{date} {v}',tz=TZ).tz_convert('UTC') for k,v in CLOCKS.items()}}
    ix=pd.date_range(w['start'],w['end']-MINUTE,freq='min'); c=18000+np.cumsum(rng.normal(0,3,len(ix)))
    o=np.r_[c[0],c[:-1]]; h=np.maximum(c,o)+rng.uniform(.1,2,len(ix)); l=np.minimum(c,o)-rng.uniform(.1,2,len(ix))
    return pd.DataFrame(dict(datetime=ix,open=o,high=h,low=l,close=c,tick_volume=rng.integers(100,500,len(ix))),index=ix),w


def test_fixed_probability_plan_future_perturbation_and_matched_scores():
    # Purely generated development-era clock and data; no file/MT5 access.
    dates=pd.bdate_range('2025-01-02',periods=65).strftime('%Y-%m-%d').tolist()
    seasonal=SeasonalState(); prior=PriorLaws()
    for i,date in enumerate(dates[:-1]):
        c,w=synthetic_candles(date,i)
        if i<20: seasonal.append(c,w); continue
        x=seasonal.frame(c,w); f=state_features(x)
        # Synthetic fixed parameters isolate scoring and pool chronology. Actual
        # optimizer parity is checked separately on permitted historical inputs.
        last=pd.Timestamp(dates[i-1]+' 14:00',tz=TZ).tz_convert('UTC')
        refs={h:dict(training_sessions=40,training_last_target=last,model='C' if h==1 else 'C-SC',degrees_of_freedom=8.,scale_correction=1.,
            conditional_alpha=0.,conditional_beta=0.,conditional_median_scale=1.,conditional_clip_lower=-2.,conditional_clip_upper=2.) for h in (1,15)}
        prior.append(x,f,date,refs); seasonal.append(c,w)
    c,w=synthetic_candles(dates[-1],1000); x=seasonal.frame(c,w); f=state_features(x)
    refs={h:{**p,'training_last_target':pd.Timestamp(dates[-2]+' 14:00',tz=TZ).tz_convert('UTC')} for h,p in refs.items()}
    plan,ready=forecast(x,f,prior,refs); assert plan is not None and ready['forecast_ready']>0
    changed=x.copy(); cutoff=x.index[len(x)//2]; changed.loc[cutoff:,['open','high','low','close']]+=50.
    alt,_=forecast(changed,state_features(changed),prior,refs)
    a=plan['ix']<cutoff; b=alt['ix']<cutoff; assert a.any() and plan['ix'][a].equals(alt['ix'][b])
    for k in ('base','g','alpha','fb','vol'): np.testing.assert_allclose(plan[k][a],alt[k][b],atol=1e-12,rtol=1e-12)
    for h in (1,15): np.testing.assert_allclose(plan['reference'][h][a],alt['reference'][h][b],atol=1e-12,rtol=1e-12)
    rows=[]; logs=[]; cal=Calibration()
    last=prior.last; matched=principal_scores(x,plan,dict(track='canonical',session_date=dates[-1]),rows,logs,cal)
    assert prior.last==last and matched==ready['forecast_ready']
    q=pd.DataFrame(rows); assert set(q.model)==set(CANDIDATES)
    assert q.groupby(['task','horizon','boundary_system','view']).observations.nunique().eq(1).all()
    assert q.loc[q.task.eq('Terminal CRPS')&q.view.eq('All minutes'),'observations'].eq(matched).all()
    prior.append(x,f,dates[-1],refs)
    with pytest.raises(ValueError,match='out-of-order'): prior.append(x,f,dates[-1],refs)
    with pytest.raises(ValueError,match='Current/future'): prior.parameters(dates[-1],{})


def test_exact_atoms_and_unweighted_contact_censoring():
    a=exact_logs(np.array([0.,1.,0.,1.,.25]),np.array([0,1,1,0,1]))
    assert a['exact_zero']==a['exact_one']==2 and a['impossible']==2 and np.isinf(a['log_loss'])
    dates=pd.bdate_range('2025-01-02',periods=40).strftime('%Y-%m-%d')
    h=pd.DataFrame(dict(session_date=dates,followup_minutes=1,event_step=0,event_cause='none',terminal_state=0))
    p=response_prob(h,2); np.testing.assert_array_equal(p,np.tile([0,1,0],(2,1)))
    law,mass=event_prob(h,2); np.testing.assert_array_equal(law[:,0,0],1)
    assert np.isnan(law[:,1:]).all() and np.isnan(mass[:,1:]).all()
    h['event_step']=1; h['event_cause']='recross'
    law,mass=event_prob(h,2); assert np.isfinite(law).all() and (law[:,:,0]==0).all() and (law[:,:,1]==1).all()


@pytest.mark.parametrize('classification',[True,False])
def test_diagnostic_adapter_matches_historical_ridge_operations(monkeypatch,classification):
    from src import market_state_evaluation_diagnostics as d
    from src.market_state_prospective import walk_state
    rng=np.random.default_rng(81); state=RegressionState(classification)
    monkeypatch.setattr(d,'direction_panel',lambda x,f:f)
    sessions={}; rows=[]; ready=[]; cal=Calibration()
    for date in pd.bdate_range('2025-01-02',periods=43).strftime('%Y-%m-%d'):
        ix=pd.date_range(pd.Timestamp(date+' 09:30',tz=TZ).tz_convert('UTC'),periods=46,freq='min')
        f=pd.DataFrame(rng.normal(size=(len(ix),len(state.cols))),index=ix,columns=state.cols)
        if classification: f['direction']=rng.choice([-1.,0.,1.],len(ix))
        x=pd.DataFrame({'eligible_origin':True},index=ix)
        target=rng.choice([-1.,0.,1.],len(ix)) if classification else rng.normal(size=len(ix)); target[-15:]=np.nan
        y=pd.DataFrame({'directional_response_15' if classification else 'log_variance_change_15':target},index=ix)
        sessions[date]=f.assign(eligible=True,target=target)
        n=state.n; update=state.process(x,f,y,dict(track='canonical',session_date=date),True,rows,ready,cal)
        assert state.n==n; update()
    old,*_=walk_state(sessions,task='response' if classification else 'log_variance_change',horizon=15,models=state.models)
    new=pd.DataFrame(rows).loc[lambda q:q.view.eq('All minutes')].set_index(['session_date','model']).sort_index()
    old=old.set_index(['session_date','model']).sort_index()
    assert old.index.equals(new.index)
    np.testing.assert_array_equal(old.observations,new.observations)
    np.testing.assert_allclose(old.loss_sum,new.loss_sum,atol=1e-11,rtol=1e-11)