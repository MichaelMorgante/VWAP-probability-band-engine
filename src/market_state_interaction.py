"""Research-only completed-contact continuous-state probability laws."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.market_state_weighting import RankLaw
from src.stochastic_boundary import discrete_competing_risk_law

H = 15
STATES = ('rejection', 'equality', 'continuation')
EVENT_STATES = ('none', 'recross', 'equality', 'contacted', 'neighbour', 'ambiguous')
FAMILIES = ('Persistence exit', 'Strict close recross', 'Neighbour competition')
MIN_SESSIONS = 40
GROUP = ['track', 'contact_horizon', 'boundary_system']
FEATURE = 'volatility_log_level'


def first_step(indicator):
    return np.where(indicator.any(axis=1), indicator.argmax(axis=1)+1, 0)


def rank_weights(history, current):
    """Exact previously screened level kernel, on historical episode identities."""
    h = np.column_stack([history[FEATURE].to_numpy(float), np.zeros(len(history))])
    q = np.column_stack([current[FEATURE].to_numpy(float), np.zeros(len(current))])
    law = RankLaw(h, history.session_date.to_numpy(), 'Level')
    a, fb, reason = law.coefficients(q)
    diag = law.diagnostics(a)
    return law.components, a, fb, reason, diag


def weighted_response(history, current):
    """Historical complete ternary outcomes; condition on the given population."""
    n = len(current)
    if history.session_date.nunique() < MIN_SESSIONS:
        return np.full((n,3),np.nan), np.full((n,3),np.nan), np.zeros(n,bool), None
    y = history.terminal_state.to_numpy(int)+1
    assert np.isin(y,[0,1,2]).all()
    one = np.eye(3)[y]
    base = np.broadcast_to(one.mean(axis=0),(n,3)).copy()
    w,a,fb,reason,diag = rank_weights(history,current)
    p = a @ (w.T @ one)
    p[fb] = base[fb]
    assert np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(axis=1),1,rtol=0,atol=2e-12)
    return base,p,fb,(reason,diag)


def risk_components(history, w):
    """Weighted mutually exclusive event/no-event counts within each risk set.

    w has one column per component on the same ordered episode support.
    A censoring observation contributes only through its observed follow-up.
    """
    w = np.asarray(w,float)
    follow = history.followup_minutes.to_numpy(int)
    step = history.event_step.to_numpy(int)
    cause = history.event_cause.to_numpy()
    assert len(w)==len(history) and w.ndim==2 and (w>=0).all()
    assert ((0<=step)&(step<=follow)&(follow<=H)).all()
    assert np.isin(cause[step>0],EVENT_STATES[1:]).all()
    assert (cause[step==0]=='none').all()
    # Aggregate by last at-risk minute; observed events stop exposure there.
    end=np.where(step>0,step,follow)
    # A non-event at minute k is at risk but not an event at k.
    noend=end-(step>0)
    out=np.zeros((w.shape[1],H,len(EVENT_STATES)))
    for j in range(w.shape[1]):
        bins=np.bincount(noend,weights=w[:,j],minlength=H+1)
        out[j,:,0]=np.cumsum(bins[:0:-1])[::-1]
        for k,s in enumerate(EVENT_STATES[1:],1):
            m=(step>0)&(cause==s)
            out[j,:,k]=np.bincount(step[m],weights=w[m,j],minlength=H+1)[1:]
    assert (out>=0).all()
    return out


def hazard_from_components(a, counts):
    """Mix weighted exposure/cause counts BEFORE computing hazards.

    One event law per origin, not independent event probabilities. Zero risk
    with positive survival leaves the suffix unknown; exhausted survival stays zero.
    """
    c=np.einsum('ij,jkl->ikl',a,counts)
    n=len(c); law=np.full((n,H,len(EVENT_STATES)),np.nan)
    mass=np.full((n,H,len(EVENT_STATES)-1),np.nan)
    surv=np.ones(n); cum=np.zeros((n,len(EVENT_STATES)-1)); known=np.ones(n,bool)
    for k in range(H):
        row=c[:,k]; risk=row.sum(axis=1)
        known &= (risk>0)|(surv==0)
        hazard=np.divide(row[:,1:],risk[:,None],out=np.zeros_like(cum),where=risk[:,None]>0)
        m=surv[:,None]*hazard
        stay=np.divide(row[:,0],risk,out=np.zeros(n),where=risk>0)
        surv=surv*stay; cum+=m
        law[known,k]=np.column_stack([surv,cum])[known]
        mass[known,k]=m[known]
    verify_hazard(law,mass)
    return law,mass


def verify_hazard(law,mass):
    valid=np.isfinite(law).all(axis=2)
    assert not (valid[:,1:] & ~valid[:,:-1]).any()
    assert np.array_equal(valid,np.isfinite(mass).all(axis=2))
    assert (law[valid]>=-1e-12).all() and (mass[valid]>=0).all()
    np.testing.assert_allclose(law[valid].sum(axis=1),1,rtol=0,atol=2e-12)
    adjacent=valid[:,1:]&valid[:,:-1]
    assert (np.diff(law[:,:,0],axis=1)[adjacent]<=1e-12).all()
    assert (np.diff(law[:,:,1:],axis=1)[adjacent]>=-1e-12).all()
    # At every available horizon the event-time categories partition the law.
    cum=np.cumsum(np.where(np.isfinite(mass),mass,0),axis=1)
    np.testing.assert_allclose(cum[valid],law[:,:,1:][valid],atol=2e-12,rtol=0)
    return int(valid.sum())


def weighted_event(history,current):
    n=len(current); shape=(n,H,len(EVENT_STATES)); mshape=(n,H,len(EVENT_STATES)-1)
    # An episode with zero observed follow-up has no at-risk contribution.
    history=history.loc[history.followup_minutes.gt(0)]
    if history.session_date.nunique()<MIN_SESSIONS:
        return (np.full(shape,np.nan),np.full(mshape,np.nan),np.full(shape,np.nan),
                np.full(mshape,np.nan),np.zeros(n,bool),None)
    counts=risk_components(history,np.ones((len(history),1)))[0]
    base,m=discrete_competing_risk_law(counts.sum(axis=1),counts[:,1:])
    base=np.broadcast_to(base,shape).copy(); m=np.broadcast_to(m,mshape).copy()
    w,a,fb,reason,diag=rank_weights(history,current)
    law,mass=hazard_from_components(a,risk_components(history,w))
    law[fb]=base[fb]; mass[fb]=m[fb]
    verify_hazard(base,m); verify_hazard(law,mass)
    return base,m,law,mass,fb,(reason,diag)