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

# Historical reconstruction and scoring on the inherited contact clock.
from scipy import stats
from numpy.lib.stride_tricks import sliding_window_view
from src.market_state import STRUCTURAL, OCCUPANCY
from src.market_state_scale import inherited_reference_scale
from src.boundary_probability import (causal_episode_starts, observed_candle_prefix,
    frozen_boundary_events, competing_boundary_events)

MINUTE=pd.Timedelta(minutes=1)
SYSTEMS={'Structural VWAP':STRUCTURAL, 'Descriptive occupancy':OCCUPANCY}
BOUNDARIES=('Lower red','Lower orange','Lower green','Upper green','Upper orange','Upper red')
KEYS=GROUP+['event_family','task','forecast_horizon','session_date','model']


def reconstruct_session(track,date,x,f,refs):
    """Completed clock: x at t contains candle ending at t; path starts at t+1."""
    assert x.index.equals(f.index) and x.index.is_unique
    assert (x.index[1:]-x.index[:-1]==MINUTE).all()
    n=len(x); a=x[['open','high','low','close']].to_numpy(float)
    pad=np.vstack([a,np.full((H,4),np.nan)])
    paths=sliding_window_view(pad,H,axis=0).swapaxes(1,2)[1:n+1]
    prefix=observed_candle_prefix(paths); follow=prefix.sum(axis=1)
    assert np.array_equal(follow,np.minimum(H,n-1-np.arange(n)))
    c=x.close.to_numpy(float)
    all_bands=x[list(STRUCTURAL)+list(OCCUPANCY)].to_numpy(float)
    geometry=np.isfinite(all_bands).all(axis=1)
    scales={}; dfs={}
    for h in (1,H):
        key=(track,date,h)
        if key not in refs.index: continue
        par=refs.loc[key]; assert par.model==('C' if h==1 else 'C-SC')
        s=inherited_reference_scale(x,h,par)
        ready=x.eligible_origin & (x.index+h*MINUTE<=x.index[-1]) & s.notna()
        assert not ready.any() or pd.Timestamp(par.training_last_target)<x.index[ready].min()
        assert int(par.training_sessions)>=MIN_SESSIONS
        scales[h]=s.where(ready).to_numpy(); dfs[h]=float(par.degrees_of_freedom)
    pieces=[]; selection=[]
    for ch,s in scales.items():
        ready=geometry & np.isfinite(c)&np.isfinite(s)&(s>0)
        for system,cols in SYSTEMS.items():
            bands=x[list(cols)].to_numpy(float)
            for j,name in enumerate(BOUNDARIES):
                b=bands[:,j]
                ev=frozen_boundary_events(paths[:,:1],prefix[:,:1],c,b)
                d=ev['direction']; eligible=ready&prefix[:,0]&(d!=0)
                contact=eligible&(ev['reach']==1)
                extreme=np.where(d>0,paths[:,0,1],paths[:,0,2])
                separated=eligible&~contact&(d*(b-extreme)>=.25*s)
                ix=np.flatnonzero(causal_episode_starts(d,eligible,contact,separated))
                selection.append(dict(track=track,session_date=date,contact_horizon=ch,
                    boundary_system=system,boundary=name,eligible_minutes=int(eligible.sum()),
                    one_minute_contacts=int(contact.sum()),separated_minutes=int(separated.sum()),episodes=len(ix)))
                if not len(ix): continue
                k=ix+1; bb=b[ix]; dd=d[ix]; cc=c[k]
                initial=np.sign(dd*(cc-bb)).astype(int)
                lower=np.where(bands[ix]<bb[:,None],bands[ix],-np.inf).max(axis=1)
                upper=np.where(bands[ix]>bb[:,None],bands[ix],np.inf).min(axis=1)
                r=pd.DataFrame(dict(track=track,session_date=date,contact_horizon=ch,boundary_system=system,
                    boundary=name,contact_origin=x.index[ix],forecast_origin=x.index[k],direction=dd.astype(int),
                    event_close=cc,frozen_boundary=bb,initial_state=initial,followup_minutes=follow[k],
                    **{FEATURE:f[FEATURE].to_numpy(float)[k]}))
                assert (r.forecast_origin==r.contact_origin+MINUTE).all()
                for h in (1,H):
                    r[f'terminal_state_{h}']=np.where(prefix[k,h-1],np.sign(dd*(paths[k,h-1,3]-bb)),np.nan)
                    p=np.full(len(k),np.nan)
                    if h in scales:
                        scale=scales[h][k]; ok=np.isfinite(scale)&(scale>0)
                        z=dd[ok]*(cc[ok]-bb[ok])/scale[ok]
                        nu=dfs[h]; p[ok]=stats.t.cdf(-z/np.sqrt((nu-2)/nu),nu)
                    r[f'terminal_rejection_{h}']=p
                    # Evaluate the survival function independently, as in inherited Terminal.
                    q=np.full(len(k),np.nan)
                    if h in scales: q[ok]=stats.t.sf(-z/np.sqrt((nu-2)/nu),nu)
                    r[f'terminal_continuation_{h}']=q
                path=paths[k]; pre=prefix[k]; sides=np.sign(dd[:,None]*(path[:,:,3]-bb[:,None]))
                strict=initial!=0
                ex=first_step(pre&strict[:,None]&(sides!=initial[:,None]))
                cross=first_step(pre&strict[:,None]&(sides==-initial[:,None]))
                ex_side=sides[np.arange(len(k)),np.maximum(ex-1,0)]
                ex_cause=np.where(ex==0,'none',np.where(ex_side==0,'equality','recross'))
                assert not ((cross>0)&((ex==0)|(ex>cross))).any()
                lo=np.where(cc>bb,bb,lower); hi=np.where(cc<bb,bb,upper)
                enclosed=np.isfinite(lo)&np.isfinite(hi)&(lo<cc)&(cc<hi)
                lo=np.where(enclosed,lo,np.nan); hi=np.where(enclosed,hi,np.nan)
                competition=competing_boundary_events(path,pre,cc,lo,hi)
                l=frozen_boundary_events(path,pre,cc,lo)['first_step']
                u=frozen_boundary_events(path,pre,cc,hi)['first_step']
                step=np.minimum(np.where(l>0,l,H+1),np.where(u>0,u,H+1))
                step=np.where(enclosed&(step<=H),step,0)
                contacted=((competition=='lower_first')&(cc>bb))|((competition=='upper_first')&(cc<bb))
                neighbour=((competition=='upper_first')&(cc>bb))|((competition=='lower_first')&(cc<bb))
                cause=np.select([contacted,neighbour,competition=='ambiguous'],['contacted','neighbour','ambiguous'],default='none')
                assert np.array_equal(step>0,cause!='none')
                assert np.array_equal(enclosed,competition!='not_enclosed')
                for i,(ok,st,ca) in enumerate([(strict,ex,ex_cause),(strict,cross,np.where(cross>0,'recross','none')),(enclosed,step,cause)]):
                    r[f'eligible_{i}']=ok; r[f'step_{i}']=np.where(ok,st,0); r[f'cause_{i}']=np.where(ok,ca,'ineligible')
                    assert (r[f'step_{i}']<=r.followup_minutes).all()
                pieces.append(r)
    return pieces,selection


def record_score(rows,cal,label,model,p,obs,fb,states,current,cut):
    assert len(p)==len(obs)==len(current)==len(fb)>0
    assert np.isfinite(p).all() and (p>=-1e-12).all()
    np.testing.assert_allclose(p.sum(axis=1),1,atol=2e-12,rtol=0)
    assert (obs.sum(axis=1)==1).all()
    assigned=p[obs.astype(bool)]; impossible=assigned<=0
    row={**label,'model':model,'observations':len(p),'brier_sum':float(.5*np.square(p-obs).sum()),
        'fallback_n':int(fb.sum()),'impossible':int(impossible.sum()),
        'finite_log_loss_sum':float(-np.log(assigned[~impossible]).sum())}
    if states is None:
        row['first_event_events']=int((obs[:,0]==0).sum())
    else:
        for j,s in enumerate(states):
            row[s+'_events']=int(obs[:,j].sum()); row[s+'_probability_sum']=float(p[:,j].sum())
        # Marginal reliability for each state, overall and prior-only volatility thirds.
        level=current[FEATURE].to_numpy(float)
        stratum=np.where(np.isfinite(level),np.searchsorted(cut,level,side='right'),3)
        for j,s in enumerate(states):
            bins=np.minimum((np.maximum(p[:,j],0)*10).astype(int),9)
            for view,groups in [('Overall',np.zeros(len(p),int)),('Volatility',stratum)]:
                idx=groups*10+bins; size=10 if view=='Overall' else 40
                acc=np.column_stack([np.bincount(idx,weights=v,minlength=size) for v in
                    (np.ones(len(p)),p[:,j],obs[:,j],np.square(p[:,j]-obs[:,j]))])
                acc=np.column_stack([acc,acc[:,0]>0])
                key=tuple(label[k] for k in KEYS[:-2])+(model,s,view)
                cal.setdefault(key,np.zeros_like(acc))[:] += acc
    rows.append(row)


def prior_cuts(history):
    v=history[FEATURE].to_numpy(float); v=v[np.isfinite(v)]
    return np.quantile(v,[1/3,2/3]) if len(v) else np.array([np.inf,np.inf])


def record_support(rows,label,model,fb,details):
    if details is None or not len(fb): return
    reason,diag=details
    row={**label,'model':model,'origins':len(fb),'fallback_n':int(fb.sum())}
    for k,v in diag.items():
        row[k+'_min']=float(np.min(v)); row[k+'_max']=float(np.max(v)); row[k+'_sum']=float(np.sum(v))
    for name in ('prior sessions','historical missingness','current missingness','effective support'):
        row['fallback_'+name.replace(' ','_')]=int((reason==name).sum())
    rows.append(row)


def chronological(pop):
    pop=pop.sort_values(['session_date','forecast_origin'],kind='stable').reset_index(drop=True)
    end=0
    for date,cur in pop.groupby('session_date',sort=True):
        hist=pop.iloc[:end]; end+=len(cur)
        assert hist.empty or hist.session_date.max()<date
        # The entire history has completed before this forecast session.
        assert hist.empty or hist.forecast_origin.max()+H*MINUTE<cur.forecast_origin.min()
        yield date,hist,cur


def run_interactions(track,sessions,features,refs):
    assert track in ('canonical','extended')
    assert len(sessions)==(246 if track=='canonical' else 742)
    assert sorted(sessions)==sorted(features)
    assert all(d[:4] in (('2025',) if track=='canonical' else ('2022','2023','2024')) for d in sessions)
    pieces=[]; sel=[]
    for date,x in sorted(sessions.items()):
        p,s=reconstruct_session(track,date,x,features[date],refs); pieces.extend(p); sel.extend(s)
    episodes=pd.concat(pieces,ignore_index=True); selection=pd.DataFrame(sel)
    assert not episodes.duplicated(GROUP+['boundary','contact_origin']).any()
    assert selection.episodes.sum()==len(episodes)
    rows=[]; support=[]; readiness=[]; cal={}; coherence=[]; episode_support=[]
    for keys,pop in episodes.groupby(GROUP,sort=True):
        group=dict(zip(GROUP,keys)); print('Interaction population:',keys,flush=True)
        for h in (1,H):
            population=pop.assign(terminal_state=pop[f'terminal_state_{h}'])
            for j,z in population.groupby('initial_state'):
                y=z.terminal_state
                episode_support.append(dict(**group,initial_state=j,forecast_horizon=h,sessions=z.session_date.nunique(),
                    episodes=len(z),complete=int(y.notna().sum()),incomplete=int(y.isna().sum()),
                    rejection=int(y.eq(-1).sum()),continuation=int(y.eq(1).sum()),equality=int(y.eq(0).sum())))
            for date,hist,cur in chronological(population):
                label={**group,'event_family':'Terminal response','task':'Terminal response','forecast_horizon':h,'session_date':date}
                hist=hist.loc[hist.terminal_state.notna()]; n=len(cur); ini=cur.initial_state.to_numpy()
                r0=np.full((n,3),np.nan); r1=r0.copy(); w1=r0.copy(); fb=np.zeros(n,bool)
                if hist.session_date.nunique()>=MIN_SESSIONS:
                    r0[:]=np.bincount(hist.terminal_state.to_numpy(int)+1,minlength=3)/len(hist)
                for j in (-1,0,1):
                    mask=ini==j
                    if not mask.any(): continue
                    base,p,f,d=weighted_response(hist.loc[hist.initial_state.eq(j)],cur.loc[mask])
                    r1[mask]=base; w1[mask]=p; fb[mask]=f
                    record_support(support,{**label,'initial_state':j},'R1 + level',f,d)
                t=np.column_stack([cur[f'terminal_rejection_{h}'],np.zeros(n),cur[f'terminal_continuation_{h}']])
                probs={'R0':r0,'R1':r1,'Terminal':t,'R1 + level':w1}
                ready={m:np.isfinite(p).all(axis=1) for m,p in probs.items()}
                assert np.array_equal(ready['R1'],ready['R1 + level'])
                common=ready['R0']&ready['R1']&ready['Terminal']; complete=cur.terminal_state.notna().to_numpy(); matched=common&complete
                readiness.append(dict(**label,episodes=n,complete=int(complete.sum()),R0_ready=int(ready['R0'].sum()),
                    R1_ready=int(ready['R1'].sum()),terminal_ready=int(ready['Terminal'].sum()),common_readiness=int(common.sum()),matched=int(matched.sum())))
                if matched.any():
                    obs=np.eye(3)[cur.terminal_state.to_numpy()[matched].astype(int)+1]
                    cut=prior_cuts(hist)
                    for m,p in probs.items():
                        record_score(rows,cal,label,m,p[matched],obs,fb[matched] if m=='R1 + level' else np.zeros(matched.sum(),bool),STATES,cur.loc[matched],cut)
        for i,family in enumerate(FAMILIES):
            population=pop.loc[pop[f'eligible_{i}']].assign(event_step=lambda z:z[f'step_{i}'],event_cause=lambda z:z[f'cause_{i}'])
            for date,hist,cur in chronological(population):
                label={**group,'event_family':family,'session_date':date}
                n=len(cur); ini=cur.initial_state.to_numpy(); zeros=np.zeros(n,bool)
                b0,m0,w0,wm0,fb0,d0=weighted_event(hist,cur)
                b1=np.full_like(b0,np.nan); m1=np.full_like(m0,np.nan); w1=b1.copy(); wm1=m1.copy(); fb1=zeros.copy()
                record_support(support,{**label,'task':'Event law','forecast_horizon':H,'initial_state':'All'},'E0 + level',fb0,d0)
                for j in (-1,0,1):
                    mask=ini==j
                    if not mask.any(): continue
                    a,b,c,d,e,diag=weighted_event(hist.loc[hist.initial_state.eq(j)],cur.loc[mask])
                    b1[mask]=a; m1[mask]=b; w1[mask]=c; wm1[mask]=d; fb1[mask]=e
                    record_support(support,{**label,'task':'Event law','forecast_horizon':H,'initial_state':j},'E1 + level',e,diag)
                laws={'E0':b0,'E1':b1,'E0 + level':w0,'E1 + level':w1}
                masses={'E0':m0,'E1':m1,'E0 + level':wm0,'E1 + level':wm1}
                fbs={'E0':zeros,'E1':zeros,'E0 + level':fb0,'E1 + level':fb1}
                for model in laws:
                    coherence.append(dict(**label,model=model,available_origin_minutes=verify_hazard(laws[model],masses[model]),violations=0))
                follow=cur.followup_minutes.to_numpy(); step=cur.event_step.to_numpy(); cause=cur.event_cause.to_numpy()
                cut=prior_cuts(hist.loc[hist.followup_minutes.gt(0)])
                for h in (1,H):
                    p={m:v[:,h-1] for m,v in laws.items()}; ready={m:np.isfinite(v).all(axis=1) for m,v in p.items()}
                    common=ready['E0']&ready['E1']; complete=follow>=h; matched=common&complete
                    assert (ready['E0 + level'][common]&ready['E1 + level'][common]).all()
                    lab={**label,'task':'Cause or survival','forecast_horizon':h}
                    readiness.append(dict(**lab,eligible=n,full_followup=int(complete.sum()),E0_ready=int(ready['E0'].sum()),
                        E1_ready=int(ready['E1'].sum()),common_readiness=int(common.sum()),matched=int(matched.sum())))
                    if not matched.any(): continue
                    y=np.where((step>0)&(step<=h),cause,'none'); obs=(y[matched,None]==np.array(EVENT_STATES)[None,:]).astype(float)
                    for m,v in p.items():
                        record_score(rows,cal,lab,m,v[matched],obs,fbs[m][matched],EVENT_STATES,cur.loc[matched],cut)
                    if h==H:
                        idx=np.flatnonzero(matched); cat=np.zeros(len(idx),int)
                        for j,k in enumerate(idx):
                            if step[k]>0: cat[j]=1+(step[k]-1)*(len(EVENT_STATES)-1)+EVENT_STATES[1:].index(cause[k])
                        obs=np.eye(1+H*(len(EVENT_STATES)-1))[cat]
                        lab={**label,'task':'First event time and cause','forecast_horizon':H}
                        for m,v in laws.items():
                            ptime=np.column_stack([v[idx,-1,0],masses[m][idx].reshape(len(idx),-1)])
                            record_score(rows,cal,lab,m,ptime,obs,fbs[m][idx],None,cur.loc[matched],cut)
    calibration=[]
    calkeys=KEYS[:-2]+['model','state','view']
    for key,a in cal.items():
        for i,(n,p,y,b,ns) in enumerate(a):
            if not n: continue
            calibration.append(dict(**dict(zip(calkeys,key)),stratum=('All' if key[-1]=='Overall' else ('Low','Middle','High','Missing')[i//10]),
                bin=i%10,observations=int(n),sessions=int(ns),probability_sum=p,event_sum=y,brier_sum=b))
    return {k:pd.DataFrame(v) for k,v in dict(session_scores=rows,selection=sel,episode_support=episode_support,
        readiness=readiness,support=support,coherence=coherence,calibration=calibration).items()}