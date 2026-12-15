"""Fixed chronological probability laws; no operational or rejected-model fitting."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from src.market_state import STRUCTURAL, OCCUPANCY, state_features, forward_targets
from src.market_state_reconstruction import capture_structural, add_independent_state
from src.market_state_response import local_variances, variance_forecasts
from src.market_state_scale import (future_observations, inherited_reference_scale,
    student_terminal_scores, boundary_scores, joint_path_statistics, prepare_empirical_terminal,
    empirical_terminal_scores, joint_boundary_scores, joint_coherence, QUANTILES)
from src.market_state_weighting import RankLaw, prepare_paths, weighted_boundaries
from src.predictive_forecasts import fit_reference_parameters
from src.predictive_estimators import conditional_scale_multiplier
from src.market_state_evaluation_protocol import require, CANDIDATES, VIEWS, KEYS

MINUTE=pd.Timedelta(minutes=1)
HORIZONS=(1,15)
SYSTEMS={'Structural VWAP':STRUCTURAL,'Descriptive occupancy':OCCUPANCY}
CLOCKS={'start':'07:30','anchor':'09:00','evaluation_start':'09:30','period_boundary':'12:30','end':'14:00'}
TZ='America/New_York'
REFERENCE_COLUMNS=['session_date','origin_time','target_time','horizon','innovation','naive_scale']


def windows_for(index):
    from src.research_sessions import assess_windows
    dates=index.tz_convert(TZ).strftime('%Y-%m-%d').unique()
    windows=pd.DataFrame([{'session_date':d,**{k:pd.Timestamp(f'{d} {v}',tz=TZ).tz_convert('UTC') for k,v in CLOCKS.items()}} for d in dates])
    return assess_windows(index,windows).sort_values('session_date')


class SeasonalState:
    """Exact equal-session expanding profile, updated only after each complete day."""
    def __init__(self):
        self.moments={}; self.activities={}

    def frame(self,candles,w):
        date=str(w['session_date'])
        require(not self.moments or max(self.moments)<date,'Current/future seasonal session')
        base,_=capture_structural(candles,w['anchor'])
        bucket=np.arange(len(base))//15
        profile=None; level=np.nan; activity=np.full(len(base),np.nan)
        if len(self.moments)>=20:
            # Same pandas expanding computation and order as the inherited notebook.
            row=pd.DataFrame.from_dict(self.moments,orient='index').sort_index().sort_index(axis=1).expanding(min_periods=20).mean().iloc[-1]
            if row.notna().all():
                raw=row.to_numpy(float)[bucket]; level=float(raw[1:].mean())
                require(np.isfinite(raw).all() and (raw>0).all() and level>0,'Invalid prior variance')
                profile=pd.Series(raw/level,index=base.index-MINUTE,name='seasonal_variance')
            row=pd.DataFrame.from_dict(self.activities,orient='index').sort_index().sort_index(axis=1).expanding(min_periods=20).mean().iloc[-1]
            if row.notna().all():
                activity=row.to_numpy(float)[bucket]
                require(np.isfinite(activity).all() and (activity>0).all(),'Invalid prior activity')
        x=add_independent_state(base,profile,level,activity,20)
        require(x.index.equals(pd.date_range(w['anchor']+MINUTE,w['end'],freq='min')),'Invalid availability clock')
        x['eligible_origin']=(x.index>=w['evaluation_start'])&(x.index<w['end'])
        return x

    def append(self,candles,w):
        date=str(w['session_date']); require(not self.moments or max(self.moments)<date,'Seasonal chronology violation')
        x=candles.loc[w['anchor']:w['end']-MINUTE]; bucket=np.arange(len(x))//15
        self.moments[date]=x.close.diff().pow(2).groupby(bucket).mean()
        self.activities[date]=x.tick_volume.groupby(bucket).mean()


def reference_scale(x,h,p):
    ref=inherited_reference_scale(x,h,p)
    if h==15:
        naive=np.sqrt(h*x.close.diff().pow(2).rolling(20,min_periods=20).mean())
        mask=ref.notna()
        if mask.any():
            cp={k:p['conditional_'+k] for k in ('alpha','beta','median_scale','clip_lower','clip_upper')}
            direct=x.loc[mask,'base_scale_15'].to_numpy()*conditional_scale_multiplier(naive.loc[mask].to_numpy(),cp)
            np.testing.assert_allclose(ref.loc[mask],direct,rtol=1e-12,atol=1e-12)
    return ref


def reference_inputs(x,date,h):
    base=x[f'base_scale_{h}']; naive=np.sqrt(h*x.close.diff().pow(2).rolling(20,min_periods=20).mean())
    out=future_observations(x,h).terminal-x.close
    use=x.eligible_origin & (x.index+h*MINUTE<=x.index[-1]) & np.isfinite(base)&base.gt(0)&np.isfinite(naive)&naive.gt(0)&np.isfinite(out)
    ix=x.index[use]
    return pd.DataFrame(dict(session_date=date,origin_time=ix,target_time=ix+h*MINUTE,horizon=h,
                             innovation=(out.loc[ix]/base.loc[ix]).to_numpy(),naive_scale=naive.loc[ix].to_numpy()),columns=REFERENCE_COLUMNS)


def parameter_row(p,h):
    if p is None or (h==15 and p.conditional_parameters is None): return None
    row=dict(model='C' if h==1 else 'C-SC',training_sessions=p.training_sessions,
        training_observations=p.training_observations,training_last_target=p.history_available_through,
        scale_correction=p.scale_correction,degrees_of_freedom=p.degrees_of_freedom)
    if p.conditional_parameters is not None:
        row.update({'conditional_'+k:v for k,v in p.conditional_parameters.items()})
    return row


class PriorLaws:
    def __init__(self):
        self.inputs={h:[] for h in HORIZONS}; self.reaches={h:[] for h in HORIZONS}
        self.paths={h:[] for h in HORIZONS}; self.levels=[]; self.scales=[]; self.ids=[]; self.origins=[]
        self.last=None

    def parameters(self,date,archive=None):
        require(self.last is None or self.last<date,'Current/future history')
        out={}
        for h in HORIZONS:
            if archive is not None:
                p=archive.get(h)
                if p is not None:
                    require(len(self.inputs[h])==int(p['training_sessions']) and pd.Timestamp(p['training_last_target'])==self.inputs[h][-1].target_time.max(),'Archived reference history mismatch')
            else:
                history=pd.concat(self.inputs[h],ignore_index=True) if self.inputs[h] else pd.DataFrame(columns=REFERENCE_COLUMNS)
                p=parameter_row(fit_reference_parameters(history,session_date=pd.Timestamp(date).date(),horizon_minutes=h,shape_policy='dynamic',parameter_reference=f'{date}/M{h}'),h)
            if p is not None:
                require(p['training_sessions']>=40 and p['degrees_of_freedom']>2,'Invalid reference parameter')
                out[h]=p
        return out

    def append(self,x,f,date,refs):
        require(self.last is None or self.last<date,'Duplicate/out-of-order pool update')
        for h in HORIZONS:
            z=reference_inputs(x,date,h)
            if len(z): self.inputs[h].append(z)
            if h in refs:
                s=reference_scale(x,h,refs[h]); obs=future_observations(x,h)
                ok=x.eligible_origin & (x.index+h*MINUTE<=x.index[-1]) & s.notna() & np.isfinite(obs).all(axis=1)
                if ok.any():
                    self.reaches[h].append(np.column_stack([(obs.upper[ok]-x.close[ok])/s[ok],(x.close[ok]-obs.lower[ok])/s[ok]]))
        ix,path=joint_path_statistics(x)
        if len(ix):
            for h in HORIZONS: self.paths[h].append(path[h])
            self.levels.append(f.loc[ix,'volatility_log_level'].to_numpy(float))
            self.scales.append(x.loc[ix,'base_scale_1'].to_numpy(float))
            self.ids.append(np.full(len(ix),date)); self.origins.append(ix)
        self.last=date


def forecast(x,f,prior,refs):
    """Form the complete forecast plan using only origin covariates and prior pools."""
    scheduled=x.eligible_origin & (x.index+15*MINUTE<=x.index[-1])
    geometry=np.isfinite(x[list(STRUCTURAL)+list(OCCUPANCY)]).all(axis=1)
    ready=scheduled & geometry & np.isfinite(x.base_scale_1)&x.base_scale_1.gt(0)
    local=local_variances(x); ratios={}; scales={}
    for h in HORIZONS:
        v=variance_forecasts(x,local,h)['Local H15']; ratios[h]=np.sqrt(v/x[f'base_scale_{h}'].pow(2))
        ready &= np.isfinite(ratios[h])&ratios[h].gt(0)
        if h in refs:
            scales[h]=reference_scale(x,h,refs[h]); ready &= scales[h].notna()
        else: ready &= False
    local_ready=int(ready.sum())
    sufficient=len(prior.paths[1])>=40 and all(len(prior.reaches[h])>=40 for h in HORIZONS)
    if not sufficient: ready &= False
    ix=x.index[ready]
    meta=dict(eligible=int(x.eligible_origin.sum()),scheduled=int(scheduled.sum()),geometry_ready=int((scheduled&geometry).sum()),
        local_and_reference_ready=local_ready,forecast_ready=len(ix),prior_path_sessions=len(prior.paths[1]),
        prior_reach_sessions_1=len(prior.reaches[1]),prior_reach_sessions_15=len(prior.reaches[15]),
        prior_paths=sum(map(len,prior.paths[1])),reference_ready=len(refs)==2)
    if not len(ix): return None,meta
    for h in HORIZONS: require(pd.Timestamp(refs[h]['training_last_target'])<ix.min(),'Nonprior fit')
    np.testing.assert_allclose(ratios[1].loc[ix],ratios[15].loc[ix],rtol=1e-10,atol=1e-10)
    g=ratios[15].loc[ix].to_numpy(); base=x.loc[ix,'base_scale_1'].to_numpy(float)
    paths={h:np.concatenate(prior.paths[h]) for h in HORIZONS}; sorted_paths={h:np.sort(a,axis=0) for h,a in paths.items()}
    history_level=np.concatenate(prior.levels); ids=np.concatenate(prior.ids)
    require(len(ids)==len(paths[1])==len(paths[15])==len(history_level),'Path identity mismatch')
    law=RankLaw(np.column_stack([history_level,np.zeros(len(ids))]),ids,'Level')
    current=f.loc[ix,'volatility_log_level'].to_numpy(float)
    alpha,fb,reason=law.coefficients(np.column_stack([current,np.zeros(len(ix))]))
    diag=law.diagnostics(alpha); exact=[]
    for k in sorted(set([0,len(ix)//2,len(ix)-1])):
        a,b=law.exact_concentration(alpha[k]); exact.append(dict(origin_time=ix[k],max_path_weight=a,top_1pct_path_mass=b))
    cut=np.quantile(np.concatenate(prior.scales),[1/3,2/3],method='linear')
    return dict(ix=ix,close=x.loc[ix,'close'].to_numpy(float),bands={s:x.loc[ix,list(c)].to_numpy(float) for s,c in SYSTEMS.items()},
        base=base,g=g,reference={h:scales[h].loc[ix].to_numpy() for h in HORIZONS},nu={h:float(refs[h]['degrees_of_freedom']) for h in HORIZONS},
        reaches={h:np.sort(np.concatenate(prior.reaches[h]),axis=0).T for h in HORIZONS},sorted_paths=sorted_paths,
        uniform={h:prepare_empirical_terminal(sorted_paths[h][:,0]) for h in HORIZONS},weighted=prepare_paths(paths,law),
        alpha=alpha,fb=fb,reason=reason,diagnostics=diag,exact=exact,vol=np.searchsorted(cut,base,side='right')),meta


def score_row(rows,label,loss,grid,mask=None):
    a=np.asarray(loss,float); grid=np.broadcast_to(grid,a.shape)
    mask=np.ones(a.shape,bool) if mask is None else np.asarray(mask,bool)
    require(np.isfinite(a[mask]).all(),'Nonfinite proper score')
    for view,m in zip(VIEWS,(mask,mask&grid,mask&~grid)):
        rows.append({**label,'view':view,'observations':int(m.sum()),'loss_sum':float(a[m].sum())})


def exact_logs(p,y):
    p=np.asarray(p,float); y=np.asarray(y,bool)
    require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),'Invalid probability')
    assigned=np.where(y,p,1-p); bad=assigned==0
    return dict(observations=len(p),exact_zero=int((p==0).sum()),exact_one=int((p==1).sum()),
                impossible=int(bad.sum()),finite_log_loss_sum=float(-np.log(assigned[~bad]).sum()),
                log_loss=float('inf') if bad.any() else float(-np.log(assigned).mean()) if len(p) else np.nan)


class Calibration:
    """Compact sufficient statistics; fixed bins and session contribution counts."""
    def __init__(self): self.bins={}; self.quant={}; self.pit={}
    @staticmethod
    def add(store,key,a): store.setdefault(key,np.zeros_like(a,dtype=float))[:] += a
    def reliability(self,key,p,y,groups):
        p=np.asarray(p,float); y=np.asarray(y,bool)
        require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),'Invalid reliability input')
        b=np.minimum((p*10).astype(int),9)
        for stratum,mask in groups:
            a=np.column_stack([np.bincount(b[mask],weights=v[mask],minlength=10) for v in (np.ones(len(p)),p,y,np.square(p-y))])
            self.add(self.bins,key+(stratum,),np.column_stack([a,a[:,0]>0]))
    def terminal(self,key,score,groups):
        for name,m in groups:
            n=int(m.sum()); a=np.column_stack([np.full(len(QUANTILES),n),score['below'][m].sum(axis=0),score['below_strict'][m].sum(axis=0),score['pinball'][m].sum(axis=0),np.full(len(QUANTILES),n>0)])
            self.add(self.quant,key+(name,),a)
            b=np.minimum((score['pit'][m]*10).astype(int),9); c=np.bincount(b,minlength=10)
            self.add(self.pit,key+(name,),np.column_stack([c,np.bincount(b,weights=score['pit_width'][m],minlength=10),c>0]))
    def tables(self):
        out={}
        for name,store,columns,axis in [('reliability',self.bins,['observations','probability_sum','events','brier_sum','sessions'],'bin'),
                ('quantiles',self.quant,['observations','inclusive','strict','pinball_sum','sessions'],'quantile'),('pit',self.pit,['observations','pit_width_sum','sessions'],'bin')]:
            rows=[]
            for key,a in store.items():
                for i,v in enumerate(a):
                    row=dict(zip(('track','task','horizon','boundary_system','model','view','stratum'),key))
                    row.update(dict(zip(columns,v))); row[axis]=QUANTILES[i] if axis=='quantile' else i
                    row['supported']=row['observations']>=200 and row['sessions']>=20; rows.append(row)
            out[name]=pd.DataFrame(rows)
        return out


def groups_for(vol,fb=None,up=None):
    n=len(vol); groups=[('All',np.ones(n,bool)),*[(s,vol==j) for j,s in enumerate(('Low','Middle','High'))]]
    if up is not None: groups += [('Up',up),('Down',~up)]
    if fb is not None:
        groups += [(name+'/'+s,m & v) for name,m in list(groups) for s,v in [('weighted',~fb),('fallback',fb)]]
    return groups


def combine_fallback(weighted,uniform,fb):
    for k in uniform: weighted[k][fb]=uniform[k][fb]
    return weighted


def principal_scores(x,plan,label,rows,logs,cal):
    """The fitted plan is complete before actual outcome inspection."""
    ix=plan['ix']; obs={h:future_observations(x,h).loc[ix] for h in HORIZONS}
    complete=np.logical_and.reduce([np.isfinite(a).all(axis=1).to_numpy() for a in obs.values()])
    require(complete.all(),'Complete admitted window has unavailable OHLC outcome')
    grid=ix.minute%15==0; c=plan['close']; fb=plan['fb']; vol=plan['vol']; alpha=plan['alpha']; previous={}
    for h in HORIZONS:
        y=obs[h].terminal.to_numpy()-c
        for m in CANDIDATES:
            marginal=m.startswith('M'); weighted=m.startswith('L'); factor=plan['g'] if m.endswith('H') else 1.
            s=(plan['reference'][h] if marginal else plan['base'])*factor
            if marginal: sc=student_terminal_scores(y,s,plan['nu'][h])
            else:
                sc=empirical_terminal_scores(y,s,plan['uniform'][h])
                if weighted: sc=combine_fallback(plan['weighted'][h][0].terminal(y,s,alpha),sc,fb)
            lab={**label,'model':m,'horizon':h,'contact_horizon':0,'event_family':'','boundary_system':'Displacement'}
            for task,loss in [('Terminal CRPS',sc['crps']),('Terminal pinball',sc['pinball'].mean(axis=1))]+([('Terminal NLL',sc['nll'])] if marginal else []):
                score_row(rows,{**lab,'task':task},loss,grid)
            for view,v in zip(VIEWS,(np.ones(len(ix),bool),grid,~grid)):
                cal.terminal((label['track'],'Terminal',h,'Displacement',m,view),sc,[(k,mask&v) for k,mask in groups_for(vol,fb if weighted else None)])
            joined=[]; bands_joined=[]
            for system,bands in plan['bands'].items():
                if marginal:
                    u,l=plan['reaches'][h]; a=boundary_scores(c,obs[h],bands,s,plan['nu'][h],u,l)
                    cdf=stats.t.cdf((bands-c[:,None])/s[:,None]/np.sqrt((plan['nu'][h]-2)/plan['nu'][h]),plan['nu'][h])
                else:
                    a=joint_boundary_scores(c,obs[h],bands,s,plan['sorted_paths'][h]); z=(bands-c[:,None])/s[:,None]
                    cdf=np.searchsorted(plan['sorted_paths'][h][:,0],z,side='right')/len(plan['sorted_paths'][h])
                    if weighted:
                        a=combine_fallback(weighted_boundaries(c,obs[h],bands,s,plan['weighted'][h],alpha),a,fb)
                        weighted_cdf=plan['weighted'][h][0].prob(z,alpha); weighted_cdf[fb]=cdf[fb]; cdf=weighted_cdf
                    joint_coherence(a,c,bands,previous.get((m,system))); previous[m,system]=a['p_reach']
                    joined.append(a); bands_joined.append(bands)
                lab2={**lab,'boundary_system':system}
                for task,pk,yk in [('Directional terminal','p_term','y_term'),('Directional reach','p_reach','y_reach')]:
                    p=a[pk]; yy=a[yk]; active=a['active']; phase=np.broadcast_to(grid[:,None],p.shape)
                    score_row(rows,{**lab2,'task':task},np.square(p-yy),phase,active)
                    logs.append({**lab2,'task':task,**exact_logs(p[active],yy[active])})
                    cal.reliability((label['track'],task,h,system,m,'All minutes'),p[active],yy[active],
                        groups_for(np.broadcast_to(vol[:,None],p.shape)[active],np.broadcast_to(fb[:,None],p.shape)[active] if weighted else None,a['up'][active]))
                for task,k in [('Zone RPS','rps'),('Zone Brier','zone_brier')]: score_row(rows,{**lab2,'task':task},a[k],grid)
                mass=np.diff(np.column_stack([np.zeros(len(c)),cdf,np.ones(len(c))]),axis=1)
                require((mass>=-1e-12).all(),'Invalid zone mass'); np.testing.assert_allclose(mass.sum(axis=1),1,atol=1e-12,rtol=0)
                zone=(obs[h].terminal.to_numpy()[:,None]>bands).sum(axis=1); assigned=mass[np.arange(len(c)),zone]; bad=assigned<=0
                logs.append({**lab2,'task':'Zone log loss','observations':len(c),'impossible':int(bad.sum()),'finite_log_loss_sum':float(-np.log(assigned[~bad]).sum()),'log_loss':float('inf') if bad.any() else float(-np.log(assigned).mean())})
            if joined:
                # Same-side monotonicity is also checked across both geometries.
                both={k:np.concatenate([a[k] for a in joined],axis=1) for k in ('p_term','p_reach','active','up')}
                joint_coherence(both,c,np.concatenate(bands_joined,axis=1))
    return len(ix)


def load_development(root,provenance):
    """Only the four bound development datasets, never discovery or downloads."""
    import json
    from src.research_config import RESEARCH_CONFIG
    from src.research_dataset_registry import verify_raw_dataset
    from src.research_data_diagnostics import ftmo_us100_utc_from_raw
    from src.research_sessions import validate_timestamp_index
    from src.market_state_evaluation_protocol import digest, permitted_paths
    annual={}; canonical=None
    records=sorted(provenance['development_dataset_manifests'],key=lambda r:(r['year']!=2025,r['year']))
    require({r['year'] for r in records}=={2022,2023,2024,2025} and len(records)==4,'Wrong development dataset inventory')
    for r in records:
        year=r['year']; admission=dict(r)
        for kind,base in [('raw',RESEARCH_CONFIG['raw_data_dir']),('validated',RESEARCH_CONFIG['validated_data_dir'])]:
            label=r[kind+'_label']; expected=f'us100_cash_m1_{"raw" if kind=="raw" else "utc"}_{year}'
            require(label==expected,'Wrong development label')
            for suffix in ('csv','json'): admission[kind+'_'+suffix+'_path']=str((base/label/f'{label}.{suffix}').absolute())
        paths=permitted_paths(RESEARCH_CONFIG['raw_data_dir'],RESEARCH_CONFIG['validated_data_dir'],admission)
        for kind in ('raw','validated'):
            require(digest(paths[kind+'_json'])==r[kind+'_manifest_sha256'],'Development manifest hash mismatch')
        raw=json.loads(paths['raw_json'].read_text(encoding='utf-8')); val=json.loads(paths['validated_json'].read_text(encoding='utf-8'))
        start=pd.Timestamp(raw['requested_start']); end=pd.Timestamp(raw['requested_end_exclusive'])
        require(start.year==year and end.year in (year,year+1),'Wrong development acquisition year')
        if end.year==year+1: require((end.month,end.day,end.hour,end.minute,end.second)==(1,1,0,0,0),'Wrong end-exclusive bound')
        require(raw['sha256']==val['source_sha256']==r['raw_sha256'] and val['sha256']==r['validated_sha256'],'Development hash mismatch')
        require(val['source_dataset_id']==raw['dataset_id'] and val['dataset_id']=='sha256:'+r['validated_sha256'],'Development identity mismatch')
        require(raw['symbol']==val['symbol']=='US100.cash' and raw['timeframe']==val['timeframe']=='M1','Instrument mismatch')
        require(val['broker_server']==raw['source']['broker_server']=='FTMO-Server','Broker mismatch')
        require(all(val[k] is True for k in ('structural_integrity_passed','timestamp_correction_applied','raw_timestamps_preserved')),'Invalid development integrity')
        verified=verify_raw_dataset(paths['raw_csv'].parent)
        if canonical is None: canonical=verified
        for k in ('provider','broker_company','broker_server'): require(verified[k]==canonical[k],'Different acquisition source')
        require(digest(paths['validated_csv'])==r['validated_sha256'],'Development validated bytes differ')
        f=pd.read_csv(paths['validated_csv'],usecols=['datetime','mt5_time_raw','open','high','low','close','tick_volume'])
        f['datetime']=pd.to_datetime(f.datetime,utc=True,errors='raise'); ix=validate_timestamp_index(f.datetime)
        require(len(f)==int(r['rows'])==val['rows']==verified['rows'],'Development row count mismatch')
        require(pd.DatetimeIndex(ftmo_us100_utc_from_raw(f.mt5_time_raw)).equals(ix),'Development timestamp mismatch')
        require(pd.to_datetime(f.mt5_time_raw,unit='s',utc=True).dt.year.eq(year).all() and (ix.tz_convert(TZ).year==year).all(),'Development dates outside year')
        require(ix[0]==pd.Timestamp(r['first_timestamp']) and ix[-1]==pd.Timestamp(r['last_timestamp']),'Development endpoints mismatch')
        annual[year]=f.set_index('datetime',drop=False)
    return annual,canonical


def expected_rows():
    from src.market_state_evaluation_protocol import family_specs,contexts
    return sorted({(task,view,*c,m) for _,task,view,pairs in family_specs() for c in contexts(task) for pair in pairs for m in pair})


def complete_rows(rows,label,matched,diagnostic,contact):
    """Explicit zero contributions, not a way to hide absent supported scores."""
    from src.market_state_evaluation_protocol import CONTEXT
    key=['task','view',*CONTEXT,'model']
    got={tuple(r[k] for k in key):r for r in rows}; require(len(got)==len(rows),'Duplicate session scores')
    expected=set(expected_rows()); require(set(got).issubset(expected),'Unexpected score task/model')
    d={r['task']:r['matched'] for r in diagnostic}
    e={(r['task'],r['forecast_horizon'],r['boundary_system'],r['contact_horizon'],r['event_family']):r['matched'] for r in contact}
    for k in sorted(expected):
        if k in got: continue
        task,view,h,system,ch,ev,m=k
        if ch: support=e.get((task,h,system,ch,ev),0)
        elif task=='Directional response' or task=='Log variance MSE': support=d[task]
        elif task in ('QLIKE','RV MSE'): support=d['Realized variance']
        else: support=matched
        require(support==0,f'Missing supported model score: {k}')
        rows.append({**label,**dict(zip(key,k)),'observations':0,'loss_sum':0.})
    q=pd.DataFrame(rows)
    require(q.groupby(['task','view',*CONTEXT],dropna=False).observations.nunique().eq(1).all(),'Matched count violation')
    # The same cohort is used for every terminal law/geometry; directional
    # boundary counts may differ by geometry but never by model.
    for task in ('Terminal CRPS','Terminal pinball','Terminal NLL','Zone RPS','Zone Brier'):
        require(q.loc[q.task.eq(task)&q.view.eq('All minutes'),'observations'].eq(matched).all(),'Principal population mismatch')
    return q


def track_run(track,annual,archive,*,evaluation=None,verification=False):
    """Seed once from development, then score the exact same new dates per track.

    Verification scores only the last two development sessions of each track;
    these are engineering smoke checks, not new research findings.
    """
    from src.market_state_evaluation_diagnostics import RegressionState, variance_scores, ContactState
    from threadpoolctl import threadpool_limits
    require(track in ('canonical','extended'),'Unknown track')
    require((evaluation is None)==verification,'Verification/evaluation mode conflict')
    years=(2025,) if track=='canonical' else (2022,2023,2024)
    data={y:annual[y] for y in years}
    for year,frame in data.items():
        require((frame.index.tz_convert(TZ).year==year).all(),'Development frame outside permitted year')
    if not verification:
        from src.market_state_evaluation_protocol import admitted_frame
        data[2026]=admitted_frame(evaluation)
    coverage=pd.concat([windows_for(f.index) for f in data.values()],ignore_index=True).sort_values('session_date')
    require(not coverage.session_date.duplicated().any(),'Duplicate complete-date candidate')
    hist=coverage.loc[coverage.complete & coverage.session_date.str[:4].isin([str(y) for y in years])]
    require(len(hist)==(246 if track=='canonical' else 742),'Changed development calendar')
    scoring_dates=hist.session_date.tolist()[-2:] if verification else coverage.loc[coverage.complete & coverage.session_date.str.startswith('2026-'),'session_date'].tolist()
    require(bool(scoring_dates),'Empty scoring calendar')
    seasonal=SeasonalState(); prior=PriorLaws(); reg_a=RegressionState(True); reg_b=RegressionState(False); contact=ContactState()
    scores=[]; readiness=[]; diagnostics=[]; contact_ready=[]; logs=[]; selection=[]; concentration=[]; exact=[]; params=[]; description=[]; cal=Calibration(); parity=[]
    with threadpool_limits(limits=1,user_api='blas'):
        for w in coverage.loc[coverage.complete].to_dict('records'):
            date=w['session_date']; scoring=date in scoring_dates; label=dict(track=track,session_date=date)
            candles=data[int(date[:4])].loc[w['start']:w['end']-MINUTE]
            x=seasonal.frame(candles,w); f=state_features(x)
            old={h:archive.loc[(track,date,h)].to_dict() for h in HORIZONS if (track,date,h) in archive.index}
            refs=prior.parameters(date,None if scoring else old)
            if scoring:
                # Verify fresh fits against the exact historical parameter archive
                # at the smoke dates (archive is not used to choose forecasts).
                if verification:
                    require(set(refs)==set(old),'Historical reference availability mismatch')
                    for h,p in refs.items():
                        fields=['scale_correction','degrees_of_freedom']+(['conditional_'+k for k in ('alpha','beta','median_scale','clip_lower','clip_upper')] if h==15 else [])
                        for k in fields: np.testing.assert_allclose(p[k],old[h][k],rtol=1e-8,atol=1e-8)
                        parity.append({**label,'horizon':h,'parameter_checks':len(fields),'max_absolute_error':max(abs(p[k]-old[h][k]) for k in fields)})
                for h,p in refs.items(): params.append({**label,'horizon':h,**p})
                plan,meta=forecast(x,f,prior,refs)
                # Prefix/perturbation of future OHLC, with unchanged predetermined
                # seasonal clock and structural covariates up to the cutoff.
                if verification and plan is not None:
                    k=len(x)//2; changed=x.copy()
                    for col in ('open','high','low','close'): changed.loc[x.index[k]:,col]+=37.
                    altered_f=state_features(changed)
                    alt,_=forecast(changed,altered_f,prior,refs)
                    require(alt is not None,'Perturbation erased forecast')
                    keep=plan['ix']<x.index[k]; keep2=alt['ix']<x.index[k]
                    require(plan['ix'][keep].equals(alt['ix'][keep2]),'Future perturbation changed readiness')
                    for name in ('close','base','g','alpha','fb','vol'):
                        np.testing.assert_allclose(plan[name][keep],alt[name][keep2],rtol=1e-12,atol=1e-12)
                    for h in HORIZONS: np.testing.assert_allclose(plan['reference'][h][keep],alt['reference'][h][keep2],rtol=1e-12,atol=1e-12)
                    parity.append({**label,'horizon':0,'parameter_checks':int(keep.sum()),'max_absolute_error':0.,'future_perturbation':True})
                day=[]; dr=[]; cr=[]; matched=0
                if plan is not None:
                    matched=principal_scores(x,plan,label,day,logs,cal)
                    for reason in sorted(set(plan['reason'])):
                        m=plan['reason']==reason; z={**label,'fallback_reason':reason,'origins':int(m.sum())}
                        for k,v in plan['diagnostics'].items(): z.update({k+'_min':float(v[m].min()),k+'_max':float(v[m].max()),k+'_sum':float(v[m].sum())})
                        concentration.append(z)
                    exact.extend({**label,**r} for r in plan['exact'])
                readiness.append({**label,**meta,'matched':matched,'outcome_unavailable':meta['forecast_ready']-matched})
            else: day=[]; dr=[]; cr=[]
            y=forward_targets(x,f)
            update_a=reg_a.process(x,f,y,label,scoring,day,dr,cal)
            update_b=reg_b.process(x,f,y,label,scoring,day,dr,cal)
            if scoring:
                variance_scores(x,y,label,day,dr)
                for col in f.select_dtypes(include=[np.number]).columns:
                    a=f.loc[x.eligible_origin,col].dropna().to_numpy(float)
                    description.append({**label,'feature':col,'support':len(a),'median':float(np.median(a)) if len(a) else np.nan,
                        'q10':float(np.quantile(a,.1)) if len(a) else np.nan,'q90':float(np.quantile(a,.9)) if len(a) else np.nan})
            update_contact=contact.process(track,date,x,f,refs,scoring,day,logs,cr,selection)
            if scoring:
                scores.append(complete_rows(day,label,matched,dr,cr)); diagnostics.extend(dr); contact_ready.extend(cr)
            # No same-session update of reference, reach, trajectory or seasonal fit.
            update_a(); update_b(); update_contact()
            prior.append(x,f,date,refs); seasonal.append(candles,w)
    return {'calendar':scoring_dates,'scores':pd.concat(scores,ignore_index=True),'coverage':coverage.assign(track=track),
            **{k:pd.DataFrame(v) for k,v in dict(readiness=readiness,diagnostic_readiness=diagnostics,contact_readiness=contact_ready,
                logs=logs,contact_selection=selection,concentration=concentration,exact_concentration=exact,parameters=params,description=description,verification_parity=parity).items()},
            **cal.tables(),'contact_calibration':contact.calibration()}