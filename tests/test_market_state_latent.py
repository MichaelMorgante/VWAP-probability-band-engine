import itertools
import numpy as np
import pandas as pd
from scipy.stats import norm
from src.market_state_latent import (GaussianStates,forward_backward,fit_pair,filter_segment,
                                     segments,walk_emissions)


def test_filter_and_sufficient_statistics_against_enumeration():
    p=GaussianStates(np.array([-1.,1.]),np.array([.7,1.2]),np.array([.4,.6]),np.array([[.8,.2],[.1,.9]]))
    x=np.array([-.8,.3,1.4,-.1]); post,log=forward_backward(x[None,:],p)
    for n in range(1,len(x)+1):
        w=[]; paths=list(itertools.product((0,1),repeat=n))
        for states in paths:
            a=p.initial[states[0]]
            for j,k in enumerate(states):
                a*=norm.pdf(x[j],p.mean[k],np.sqrt(p.variance[k]))
                if j: a*=p.transition[states[j-1],k]
            w.append(a)
        np.testing.assert_allclose(np.exp(log[0,:n].sum()),sum(w))
        np.testing.assert_allclose(post[0,n-1,1],sum(a for a,s in zip(w,paths) if s[-1]==1)/sum(w))
    smooth,logs,xi=forward_backward(x[None,:],p,training=True)
    np.testing.assert_allclose(smooth.sum(axis=2),1)
    np.testing.assert_allclose(xi.sum(),len(x)-1)
    weights=np.asarray(w)/sum(w)
    expect_gamma=np.zeros((len(x),2)); expect_xi=np.zeros((2,2))
    for wt,s in zip(weights,paths):
        for j,k in enumerate(s):
            expect_gamma[j,k]+=wt
            if j: expect_xi[s[j-1],k]+=wt
    np.testing.assert_allclose(smooth[0],expect_gamma)
    np.testing.assert_allclose(xi,expect_xi)


def test_iid_filter_prefix_and_reset():
    w=np.array([.3,.7]); p=GaussianStates(np.array([-1.,1.]),np.array([1.,2.]),w,np.tile(w,(2,1)))
    x=np.array([-.2,1.5,1.2,-4.])
    fit=dict(mix=p,hmm=p,center=2.,scale=3.)
    a=filter_segment(x,fit)
    np.testing.assert_allclose(a[:,0],a[:,1]); np.testing.assert_allclose(a[:,2],a[:,3])
    np.testing.assert_allclose(filter_segment(x[:2],fit),a[:2])
    np.testing.assert_allclose(filter_segment(x[2:],fit),a[2:])
    density=sum(w[j]*norm.pdf(x,2+3*p.mean[j],3*np.sqrt(p.variance[j])) for j in range(2))
    np.testing.assert_allclose(np.exp(a[:,2]),density)
    ix=pd.date_range('2025-03-01',periods=5,freq='15min',tz='UTC')
    s=pd.Series([1.,2.,np.nan,4.,5.],index=ix)
    assert [len(x) for x in segments(s)]==[2,2]


def test_em_and_causal_monthly_walk():
    rng=np.random.default_rng(6)
    dates=['2025-01-01','2025-01-02','2025-02-01','2025-02-02','2025-03-01']
    sessions={}
    for d in dates:
        # Clear, genuinely separated clusters ensure the focused convergence test.
        s=np.repeat([-2.,2.,-2.,2.],6)+rng.normal(0,.2,24)
        ix=pd.date_range(d+' 09:30',periods=24,freq='15min',tz='UTC')
        sessions[d]=pd.DataFrame({'block_level':s,'recursive_level':s+.1*rng.normal(size=24)},index=ix)
    fit=fit_pair([v.block_level.to_numpy() for v in list(sessions.values())[:2]])
    assert fit['ready'] and fit['mix'].mean[0]<fit['mix'].mean[1] and fit['hmm'].mean[0]<fit['hmm'].mean[1]
    p,r,ready=walk_emissions(sessions,min_sessions=2)
    assert ready.filtered.iloc[:2].eq(0).all() and ready.filtered.iloc[2:].eq(24).all()
    assert (r.latest_training_date<r.fit_date).all()
    changed={k:v.copy() for k,v in sessions.items()}; changed[dates[-1]].iloc[12:]+=10
    q,_,_=walk_emissions(changed,min_sessions=2)
    for d in dates[:-1]: pd.testing.assert_frame_equal(p[d],q[d])
    pd.testing.assert_frame_equal(p[dates[-1]].iloc[:12],q[dates[-1]].iloc[:12])

def test_outcomes_common_support_prior_updates_and_positive_rv():
    from src.market_state_latent import walk_outcomes
    sessions={}
    for i,d in enumerate(pd.date_range('2025-02-01',periods=5)):
        date=d.strftime('%Y-%m-%d'); ix=pd.date_range(date+' 09:30',periods=4,freq='15min',tz='UTC')
        z=pd.DataFrame({'x':[0.,1.,2.,3.],'p':[.1,.5,.9,.2],'scheduled':[True,True,True,False],
                        'emission_ready':True,'log_variance_change':[0.,1.,-1.,np.nan],
                        'RV':[0.,1.,5.,np.nan],'scale':2.,'inherited_scale':3.},index=ix)
        if i==3: z.loc[ix[1],'RV']=np.nan
        sessions[date]=z
    models={'Base':['x'],'Augmented':['x','p']}
    s,r,p=walk_outcomes(sessions,15,models,min_sessions=2)
    assert r.loc[r.training_sessions.lt(2),'matched'].eq(0).all()
    assert s.groupby(['session_date','task']).observations.nunique().eq(1).all()
    assert np.isfinite(s.loss_sum).all()
    assert (s.clipped_n<=s.observations).all()
    assert p.groupby(['session_date','task','model']).observations.sum().eq(s.set_index(['session_date','task','model']).observations.sort_index()).all()
    d=list(sessions)[-1]; changed={k:v.copy() for k,v in sessions.items()}; changed[d].loc[changed[d].index[0],'RV']=30
    a,b,c=walk_outcomes(changed,15,models,min_sessions=2)
    pd.testing.assert_frame_equal(s.loc[s.session_date.ne(d)],a.loc[a.session_date.ne(d)])