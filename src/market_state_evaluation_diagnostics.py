"""The declared observable-state and unweighted completed-contact benchmarks."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.market_state_evaluation_protocol import require, D_NAMES, V_NAMES, EVENT_FAMILIES
from src.market_state_evaluation import score_row, exact_logs, MINUTE, local_variances, variance_forecasts
from src.market_state_prospective import direction_panel, RidgeMoments, simplex
from src.market_state_interaction import (reconstruct_session, risk_components, verify_hazard,
    prior_cuts, record_score, KEYS as CONTACT_KEYS, GROUP, FEATURE, STATES, EVENT_STATES, H)
from src.stochastic_boundary import discrete_competing_risk_law

EFF=['eff','direction']
CONTROL=EFF+['align_translation1','align_translation20','align_z','align_occupancy','log_scale','vol_level','vol_ratio','log_width_scale','log_reference_weight','age']
PERSIST=CONTROL+['eff5','eff60','strength','sign_fraction','sign_dependence','log_direction_run']
FULL=PERSIST+['dispersion1','expansion20']
D_MODELS=dict(zip(D_NAMES[1:],(EFF,CONTROL,PERSIST,FULL,FULL+['deterioration','pullback'])))
LEVEL=['vol_level','log_scale','age']; DYNAMICS=LEVEL+['vol_ratio']
V_MODELS=dict(zip(V_NAMES[1:],(LEVEL,DYNAMICS,DYNAMICS+['expansion20','log_width_scale','log_reference_weight'])))


class RegressionState:
    def __init__(self,classification):
        self.classification=classification; self.models=D_MODELS if classification else V_MODELS
        self.cols=list(dict.fromkeys(c for fs in self.models.values() for c in fs))
        self.width=3 if classification else 1
        self.moments={m:RidgeMoments(len(fs),self.width) for m,fs in self.models.items()}
        self.total=np.zeros(self.width); self.n=0; self.sessions=0; self.latest=None

    def process(self,x,f,y,label,scoring,rows,ready,cal):
        panel=direction_panel(x,f)
        scheduled=x.index+15*MINUTE<=x.index[-1]
        mask=x.eligible_origin & scheduled & np.isfinite(panel[self.cols]).all(axis=1)
        if self.classification: mask &= panel.direction.abs().eq(1)
        ix=x.index[mask]; features=panel.loc[ix]
        predictions={}; task='Directional response' if self.classification else 'Log variance MSE'
        if scoring and self.sessions>=40 and self.n and len(ix):
            require(self.latest<ix.min(),'Nonprior regression history')
            predictions={'Historical mean':np.broadcast_to(self.total/self.n,(len(ix),self.width))}
            predictions.update({m:self.moments[m].predict(features[fs].to_numpy(float)) for m,fs in self.models.items()})
            if self.classification: predictions={m:simplex(p) for m,p in predictions.items()}
            else: predictions['Zero mean']=np.zeros((len(ix),1))
        # Outcomes only enter scoring and the subsequent update.
        target=y.loc[ix,'directional_response_15' if self.classification else 'log_variance_change_15'].to_numpy(float)
        complete=np.isfinite(target); t=target[complete]; sample=features.loc[ix[complete]]
        if self.classification:
            require(np.isin(t,[-1,0,1]).all(),'Invalid response target'); obs=np.eye(3)[t.astype(int)+1]
        else: obs=t[:,None]
        if scoring:
            ready.append({**label,'task':task,'eligible':int(x.eligible_origin.sum()),'feature_scheduled':len(ix),
                'forecast_ready':len(ix) if predictions else 0,'defined_target':int(complete.sum()),'matched':len(t) if predictions else 0,
                'training_sessions':self.sessions,'training_observations':self.n,'training_last_target':self.latest})
            if predictions:
                grid=sample.index.minute%15==0
                for m,p in predictions.items():
                    p=p[complete]; loss=.5*np.square(p-obs).sum(axis=1) if self.classification else np.square(p-obs).ravel()
                    score_row(rows,{**label,'task':task,'model':m,'horizon':15,'boundary_system':'Displacement','contact_horizon':0,'event_family':''},loss,grid)
                    if self.classification:
                        for j,s in enumerate(STATES):
                            cal.reliability((label['track'],task+' '+s,15,'Displacement',m,'All minutes'),p[:,j],obs[:,j], [('All',np.ones(len(p),bool))])
        def update():
            if len(t):
                for m,fs in self.models.items(): self.moments[m].update(sample[fs].to_numpy(float),obs)
                self.total+=obs.sum(axis=0); self.n+=len(t); self.sessions+=1; self.latest=sample.index.max()+15*MINUTE
        return update


def variance_scores(x,y,label,rows,ready):
    p=variance_forecasts(x,local_variances(x),15)[['Local H15','Seasonal historical','Inherited base scale']]
    forecast=x.eligible_origin & (x.index+15*MINUTE<=x.index[-1]) & p.notna().all(axis=1)
    rv=y.rv_15; mask=forecast & np.isfinite(rv)&rv.ge(0)
    ready.append({**label,'task':'Realized variance','eligible':int(x.eligible_origin.sum()),'forecast_ready':int(forecast.sum()),'matched':int(mask.sum())})
    grid=x.index[mask].minute%15==0; t=rv.loc[mask].to_numpy()
    for m in p:
        a=p.loc[mask,m].to_numpy()
        for task,loss in [('QLIKE',np.log(a)+t/a),('RV MSE',np.square(a-t))]:
            score_row(rows,{**label,'task':task,'model':m,'horizon':15,'boundary_system':'Displacement','contact_horizon':0,'event_family':''},loss,grid)


def response_prob(history,n):
    if history.session_date.nunique()<40: return np.full((n,3),np.nan)
    y=history.terminal_state.to_numpy(int)+1
    require(np.isin(y,[0,1,2]).all(),'Invalid historical response')
    return np.broadcast_to(np.bincount(y,minlength=3)/len(y),(n,3)).copy()


def event_prob(history,n):
    history=history.loc[history.followup_minutes.gt(0)]
    shape=(n,H,len(EVENT_STATES)); mshape=(n,H,len(EVENT_STATES)-1)
    if history.session_date.nunique()<40: return np.full(shape,np.nan),np.full(mshape,np.nan)
    counts=risk_components(history,np.ones((len(history),1)))[0]
    law,mass=discrete_competing_risk_law(counts.sum(axis=1),counts[:,1:])
    law=np.broadcast_to(law,shape).copy(); mass=np.broadcast_to(mass,mshape).copy()
    verify_hazard(law,mass); return law,mass


class ContactState:
    """No weighted response/event function is invoked; retain censored histories."""
    def __init__(self): self.history={}; self.cal={}; self.last=None

    def process(self,track,date,x,f,refs,scoring,rows,logs,ready,selection):
        require(self.last is None or self.last<date,'Nonchronological contact history')
        # The reconstruction provides both origin-observable fields and separate future labels.
        ref_frame=pd.DataFrame([{**p,'track':track,'session_date':date,'horizon':h} for h,p in refs.items()])
        if ref_frame.empty:
            return lambda: setattr(self,'last',date)
        ref_frame=ref_frame.set_index(['track','session_date','horizon'])
        pieces,sel=reconstruct_session(track,date,x,f,ref_frame)
        if scoring: selection.extend(sel)
        if not pieces:
            return lambda: setattr(self,'last',date)
        episodes=pd.concat(pieces,ignore_index=True)
        require(not episodes.duplicated(GROUP+['boundary','contact_origin']).any(),'Duplicate episodes')
        pending=[]
        for keys,cur in episodes.groupby(GROUP,sort=True):
            hist=pd.concat(self.history[keys],ignore_index=True) if keys in self.history else cur.iloc[:0]
            require(hist.empty or hist.session_date.max()<date,'Nonprior contact population')
            require(hist.empty or hist.forecast_origin.max()+H*MINUTE<cur.forecast_origin.min(),'Contact history target not completed')
            if scoring: self.score_population(dict(zip(GROUP,keys)),date,hist,cur,rows,logs,ready)
            pending.append((keys,cur))
        def update():
            for keys,cur in pending: self.history.setdefault(keys,[]).append(cur)
            self.last=date
        return update

    def score_population(self,group,date,hist,cur,rows,logs,ready):
        n=len(cur); ini=cur.initial_state.to_numpy(); zeros=np.zeros(n,bool)
        def record(label,model,p,obs,matched,states,cut):
            if not matched.any(): return
            local=[]
            record_score(local,self.cal,label,model,p[matched],obs,np.zeros(matched.sum(),bool),states,cur.loc[matched],cut)
            r=local[0]; lab=dict(track=label['track'],session_date=date,task=label['task'],view='All minutes',
                horizon=label['forecast_horizon'],boundary_system=label['boundary_system'],contact_horizon=label['contact_horizon'],event_family=label['event_family'],model=model)
            rows.append({**lab,'observations':r['observations'],'loss_sum':r['brier_sum']})
            logs.append({**lab,'observations':r['observations'],'impossible':r['impossible'],'finite_log_loss_sum':r['finite_log_loss_sum'],
                         'log_loss':float('inf') if r['impossible'] else r['finite_log_loss_sum']/r['observations']})
        for h in (1,H):
            label={**group,'event_family':'Terminal response','task':'Terminal response','forecast_horizon':h,'session_date':date}
            history=hist.loc[hist[f'terminal_state_{h}'].notna()].assign(terminal_state=lambda a:a[f'terminal_state_{h}'])
            r0=response_prob(history,n); r1=np.full_like(r0,np.nan)
            for j in (-1,0,1):
                m=ini==j; r1[m]=response_prob(history.loc[history.initial_state.eq(j)],int(m.sum()))
            terminal=np.column_stack([cur[f'terminal_rejection_{h}'],np.zeros(n),cur[f'terminal_continuation_{h}']])
            p={'R0':r0,'R1':r1,'Terminal':terminal}; common=np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in p.values()])
            y=cur[f'terminal_state_{h}'].to_numpy(); complete=np.isfinite(y); matched=common&complete
            ready.append({**label,'episodes':n,'forecast_ready':int(common.sum()),'complete':int(complete.sum()),'matched':int(matched.sum())})
            obs=np.eye(3)[y[matched].astype(int)+1]; cut=prior_cuts(history)
            for m,v in p.items(): record(label,m,v,obs,matched,STATES,cut)
        for i,family in enumerate(EVENT_FAMILIES):
            # Restrict risk history to the corresponding original eligible population.
            eligible=cur[f'eligible_{i}'].to_numpy(bool)
            history=hist.loc[hist[f'eligible_{i}']].assign(event_step=lambda a:a[f'step_{i}'],event_cause=lambda a:a[f'cause_{i}'])
            e0,m0=event_prob(history,n); e1=np.full_like(e0,np.nan); m1=np.full_like(m0,np.nan)
            for j in (-1,0,1):
                mask=ini==j; e1[mask],m1[mask]=event_prob(history.loc[history.initial_state.eq(j)],int(mask.sum()))
            verify_hazard(e0,m0); verify_hazard(e1,m1)
            cut=prior_cuts(history.loc[history.followup_minutes.gt(0)])
            step=cur[f'step_{i}'].to_numpy(); cause=cur[f'cause_{i}'].to_numpy(); follow=cur.followup_minutes.to_numpy()
            for h in (1,H):
                label={**group,'event_family':family,'task':'Cause or survival','forecast_horizon':h,'session_date':date}
                p={'E0':e0[:,h-1],'E1':e1[:,h-1]}; common=eligible&np.isfinite(p['E0']).all(axis=1)&np.isfinite(p['E1']).all(axis=1)
                complete=eligible&(follow>=h); matched=common&complete
                ready.append({**label,'episodes':int(eligible.sum()),'forecast_ready':int(common.sum()),'complete':int(complete.sum()),'matched':int(matched.sum())})
                y=np.where((step>0)&(step<=h),cause,'none'); obs=(y[matched,None]==np.array(EVENT_STATES)[None,:]).astype(float)
                for m,v in p.items(): record(label,m,v,obs,matched,EVENT_STATES,cut)
                if h==H:
                    cat=np.zeros(matched.sum(),int)
                    for j,k in enumerate(np.flatnonzero(matched)):
                        if step[k]>0: cat[j]=1+(step[k]-1)*(len(EVENT_STATES)-1)+EVENT_STATES[1:].index(cause[k])
                    obs=np.eye(1+H*(len(EVENT_STATES)-1))[cat]; label={**label,'task':'First event time and cause'}
                    ready.append({**label,'episodes':int(eligible.sum()),'forecast_ready':int(common.sum()),'complete':int(complete.sum()),'matched':int(matched.sum())})
                    for m,v,mm in [('E0',e0,m0),('E1',e1,m1)]: record(label,m,np.column_stack([v[:,-1,0],mm.reshape(n,-1)]),obs,matched,None,cut)

    def calibration(self):
        rows=[]
        keys=CONTACT_KEYS[:-2]+['model','state','view']
        for key,a in self.cal.items():
            for i,(n,p,y,b,ns) in enumerate(a):
                rows.append({**dict(zip(keys,key)),'stratum':'All' if key[-1]=='Overall' else ('Low','Middle','High','Missing')[i//10],
                    'bin':i%10,'observations':int(n),'sessions':int(ns),'probability_sum':p,'event_sum':y,'brier_sum':b,'supported':n>=200 and ns>=20})
        return pd.DataFrame(rows)