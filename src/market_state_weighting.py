"""Research-only continuous rank-kernel weights on common historical paths."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

FEATURES = ('volatility_log_level', 'volatility_log_ratio')
WEIGHTS = ('Uniform', 'Level', 'Level + dynamics')
SCALES = ('Inherited scale', 'Local H15')
QUANTILES = np.array([.005, .05, .15, .5, .85, .95, .995])


def rank_memberships(history, current):
    """Prior empirical midranks; interpolate linearly between unique values.

    Missing historical values are neutral (rank 1/2); missing current values
    are flagged separately by RankLaw. Tails use the extreme prior midranks.
    """
    h, q = np.asarray(history, float), np.asarray(current, float)
    ok = np.isfinite(h)
    r = np.full(len(h), .5); u = np.full(len(q), .5)
    if ok.any():
        v = h[ok]
        r[ok] = (rankdata(v, method='average')-.5)/len(v)
        unique, first = np.unique(v, return_index=True)
        mask = np.isfinite(q)
        u[mask] = np.interp(q[mask], unique, r[ok][first])
    return np.column_stack((1-r,r)), np.column_stack((1-u,u))


class RankLaw:
    """Finite-rank positive kernel: K=dot(hats(u), hats(v)), tensor for dynamics.

    One ordered historical support, one vector per origin. The normalized
    component laws are an exact computational factorization, not separate paths.
    """
    def __init__(self, history, session_ids, kind):
        h = np.asarray(history,float); ids = np.asarray(session_ids)
        assert h.ndim==2 and h.shape[1]==2 and len(h)==len(ids)>0
        assert kind in WEIGHTS
        self.history=h; self.kind=kind; self.n=len(h)
        self.sessions, inv=np.unique(ids,return_inverse=True); self.inv=inv
        self.d=WEIGHTS.index(kind)
        self.missing=(~np.isfinite(h[:,:self.d])).mean(axis=0) if self.d else np.empty(0)
        if self.d:
            a=[rank_memberships(h[:,j],np.empty(0))[0] for j in range(self.d)]
            raw=a[0] if self.d==1 else (a[0][:,:,None]*a[1][:,None,:]).reshape(self.n,4)
        else:
            raw=np.ones((self.n,1))
        # Component 0 is always the full uniform law, used for whole-law fallback.
        raw=np.column_stack((np.ones(self.n),raw)) if self.d else raw
        self.mass=np.ascontiguousarray(raw.T).sum(axis=1)
        self.components=raw/self.mass
        self.gram=self.components.T@self.components
        self.session_components=np.zeros((len(self.sessions),raw.shape[1]))
        np.add.at(self.session_components,inv,self.components)
        self.session_gram=self.session_components.T@self.session_components
        k=int(np.ceil(.01*self.n))
        self.top_bound=np.partition(self.components,self.n-k,axis=0)[-k:].sum(axis=0)
        self.max_bound=self.components.max(axis=0)
        assert np.all(self.components>0)
        np.testing.assert_allclose(
            np.ascontiguousarray(self.components.T).sum(axis=1),
            1,atol=2e-12,rtol=0
        )

    def coefficients(self, current):
        q=np.asarray(current,float); assert q.ndim==2 and q.shape[1]==2
        m=len(q)
        if not self.d:
            alpha=np.ones((m,1)); fallback=np.zeros(m,bool); reason=np.full(m,'none',object)
        else:
            b=[rank_memberships(self.history[:,j],q[:,j])[1] for j in range(self.d)]
            raw=b[0] if self.d==1 else (b[0][:,:,None]*b[1][:,None,:]).reshape(m,4)
            alpha=np.column_stack((np.zeros(m),raw*self.mass[1:]))
            alpha/=alpha.sum(axis=1,keepdims=True)
            reason=np.full(m,'none',object)
            if len(self.sessions)<40: reason[:]='prior sessions'
            elif (self.missing>.05).any(): reason[:]='historical missingness'
            reason[~np.isfinite(q[:,:self.d]).all(axis=1)]='current missingness'
            ess=1/np.einsum('ij,jk,ik->i',alpha,self.gram,alpha)
            sess=1/np.einsum('ij,jk,ik->i',alpha,self.session_gram,alpha)
            bad=(ess<.25*self.n)|(sess<max(20.,.25*len(self.sessions)))
            reason[(reason=='none')&bad]='effective support'
            fallback=reason!='none'; alpha[fallback]=0; alpha[fallback,0]=1
        np.testing.assert_allclose(alpha.sum(axis=1),1,atol=1e-12,rtol=0)
        assert (alpha>=0).all()
        return alpha,fallback,reason

    def diagnostics(self, alpha):
        a=np.asarray(alpha,float)
        sess=a@self.session_components.T
        return dict(path_ess=1/np.einsum('ij,jk,ik->i',a,self.gram,a),
                    session_ess=1/np.einsum('ij,jk,ik->i',a,self.session_gram,a),
                    max_session_weight=sess.max(axis=1),
                    max_path_weight_bound=a@self.max_bound,
                    top_1pct_path_mass_bound=a@self.top_bound)

    def exact_concentration(self, alpha):
        w=self.components@np.asarray(alpha,float)
        k=int(np.ceil(.01*self.n))
        return float(w.max()),float(np.partition(w,self.n-k)[-k:].sum())


class SortedLaw:
    """Sorted scalar statistic with its *same path* component probabilities."""
    def __init__(self, values, components, terminal=False):
        v=np.asarray(values,float); w=np.asarray(components,float)
        assert len(v)==len(w)>0 and np.isfinite(v).all()
        order=np.argsort(v,kind='stable'); self.x=v[order]; self.w=w[order]
        self.n=len(v)
        self.p=np.vstack((np.zeros(w.shape[1]),np.cumsum(self.w,axis=0)))
        self.t=np.vstack((np.cumsum(self.w[::-1],axis=0)[::-1],np.zeros(w.shape[1])))
        self.p[-1]=1.; self.t[0]=1.
        if terminal:
            # Weighted first moments; terminal statistics may be signed.
            self.wx=np.vstack((np.zeros(w.shape[1]),np.cumsum(self.w*self.x[:,None],axis=0)))
            absolute=(2*self.p[:-1]-1)*self.x[:,None]+self.wx[-1]-2*self.wx[:-1]
            pair=self.w.T@absolute
            self.pair_half=(pair+pair.T)/4

    @staticmethod
    def mix(a, values):
        return np.einsum('ij,i...j->i...',a,values)

    def prob(self, z, a, *, upper=False, strict=False):
        z=np.asarray(z,float)
        side=('right' if strict else 'left') if upper else ('left' if strict else 'right')
        ix=np.searchsorted(self.x,z,side=side)
        p=self.mix(a,(self.t if upper else self.p)[ix])
        # Only remove floating summation error; exact empty/full support is explicit.
        assert np.isfinite(p).all() and (p>=-1e-10).all() and (p<=1+1e-10).all()
        p=np.clip(p,0,1)
        return np.where(ix==0,float(upper),np.where(ix==self.n,float(not upper),p))

    def terminal(self,y,scale,a):
        y=np.asarray(y,float); s=np.asarray(scale,float); z=y/s
        assert np.isfinite(z).all() and (s>0).all()
        r=np.searchsorted(self.x,z,side='right')
        absmean=self.mix(a,z[:,None]*(2*self.p[r]-1)+self.wx[-1]-2*self.wx[r])
        crps=s*(absmean-np.einsum('ij,jk,ik->i',a,self.pair_half,a))
        assert np.isfinite(crps).all() and (crps>=-1e-8).all()
        # Invert the mixed CDF without materializing origin x path matrices.
        lo=np.zeros((len(z),len(QUANTILES)),int); hi=np.full_like(lo,self.n-1)
        while (lo<hi).any():
            mid=(lo+hi)//2
            c=self.mix(a,self.p[mid+1]); left=c>=QUANTILES
            active=lo<hi
            hi=np.where(active&left,mid,hi); lo=np.where(active&~left,mid+1,lo)
        q=self.x[lo]*s[:,None]; e=y[:,None]-q
        pl=self.prob(z,a,strict=True); pr=self.prob(z,a)
        return dict(crps=crps,pinball=np.maximum(QUANTILES*e,(QUANTILES-1)*e),
                    below=e<=0,below_strict=e<0,pit=(pl+pr)/2,pit_width=pr-pl)


def prepare_paths(stats, law):
    return {h:tuple(SortedLaw(v,law.components,terminal=j==0) for j,v in enumerate(a.T)) for h,a in stats.items()}


def weighted_boundaries(close, observed, bands, scale, prepared, alpha):
    c=np.asarray(close,float); b=np.asarray(bands,float); s=np.asarray(scale,float)
    term,high,low=(np.asarray(observed[k],float) for k in ('terminal','upper','lower'))
    assert (np.diff(b,axis=1)>=0).all() and (s>0).all()
    t,u,l=prepared; signed=(b-c[:,None])/s[:,None]; up=signed>0; active=signed!=0; d=abs(signed)
    pt=np.where(up,t.prob(d,alpha,upper=True),t.prob(-d,alpha))
    pr=np.where(up,u.prob(d,alpha,upper=True),l.prob(d,alpha,upper=True))
    cdf=t.prob(signed,alpha); masses=np.diff(np.column_stack((np.zeros(len(b)),cdf,np.ones(len(b)))),axis=1)
    assert (masses>=-1e-12).all(); np.testing.assert_allclose(masses.sum(axis=1),1,atol=1e-12,rtol=0)
    yt=np.where(up,term[:,None]>=b,term[:,None]<=b); yr=np.where(up,high[:,None]>=b,low[:,None]<=b)
    assert not (yt[active]&~yr[active]).any()
    zones=(term[:,None]>b).sum(axis=1)
    return dict(active=active,up=up,p_term=pt,y_term=yt,p_reach=pr,y_reach=yr,
                rps=np.square(cdf-(zones[:,None]<=np.arange(6))).mean(axis=1),
                zone_brier=.5*np.square(masses-(zones[:,None]==np.arange(7))).sum(axis=1))



def run_track_weighting(track, sessions, features, readiness, refs, old):
    """Replay only the requested historical joint cohort, never a latent/scale refit.

    The current session's path outcomes are appended only after all forecasts.
    Inputs readiness, refs, old are the pinned, already filtered per-track tables.
    """
    import pandas as pd
    from src.market_state import STRUCTURAL, OCCUPANCY
    from src.market_state_scale import (joint_path_statistics, future_observations,
        inherited_reference_scale, local_variances, variance_forecasts, minute_phase,
        prepare_empirical_terminal, empirical_terminal_scores, joint_boundary_scores,
        joint_coherence)
    from threadpoolctl import threadpool_limits
    systems={'Structural VWAP':list(STRUCTURAL),'Descriptive occupancy':list(OCCUPANCY)}
    assert track in ('canonical','extended')
    years=(2025,) if track=='canonical' else (2022,2023,2024)
    assert all(int(d[:4]) in years for d in sessions)
    assert list(sessions)==sorted(sessions) and set(readiness.index)<=set(sessions)
    assert readiness.excluded_origins.eq(0).all()
    assert readiness.index.is_unique and refs.index.is_unique and old.index.is_unique
    hist_state=[]; hist_dates=[]; hist_base=[]; hist_paths={1:[],15:[]}
    rows=[]; support=[]; coherence=[]; parity=[]; cal={}; quant={}; pit={}
    done=0

    def accumulate(store,key,values):
        a=np.asarray(values,float)
        store.setdefault(key,np.zeros_like(a))[:] += a

    def reliability(key,p,y,up,vol,fb):
        bins=np.minimum((10*p).astype(int),9)
        vals=(np.ones(len(p)),p,y,(p-y)**2,p==0,p==1,((p==0)&y)|((p==1)&~y))
        for name,groups,ng in [('Overall',np.zeros(len(p),int),1),('Direction',up.astype(int),2),
                               ('Volatility',vol,3),('Fallback',fb.astype(int),2)]:
            a=np.column_stack([np.bincount(groups*10+bins,weights=v,minlength=ng*10) for v in vals])
            accumulate(cal,key+(name,),np.column_stack((a,a[:,0]>0)))

    def terminal_cal(key,sc,vol,fb,grid):
        for view,mask in [('All minutes',np.ones(len(grid),bool)),('M15 grid',grid),('Between grid',~grid)]:
            for name,sel in [('All',mask),*[(k,mask&(vol==j)) for j,k in enumerate(('Low','Middle','High'))],
                             ('No fallback',mask&~fb),('Fallback',mask&fb)]:
                if not sel.any(): continue
                a=np.column_stack((np.full(len(QUANTILES),sel.sum()),sc['below'][sel].sum(axis=0),
                    sc['below_strict'][sel].sum(axis=0),sc['pinball'][sel].sum(axis=0),np.ones(len(QUANTILES))))
                accumulate(quant,key+(view,name),a)
                bins=np.minimum((sc['pit'][sel]*10).astype(int),9)
                n=np.bincount(bins,minlength=10); w=np.bincount(bins,weights=sc['pit_width'][sel],minlength=10)
                accumulate(pit,key+(view,name),np.column_stack((n,w,n>0)))

    def add_score(label,loss,grid,mask,fb,prob=None,y=None):
        a=np.asarray(loss,float); grid=np.broadcast_to(grid,a.shape); fb=np.broadcast_to(fb,a.shape)
        assert np.isfinite(a[mask]).all()
        g=mask&grid
        row={**label,'observations':int(mask.sum()),'loss_sum':float(a[mask].sum()),
             'grid_observations':int(g.sum()),'grid_loss_sum':float(a[g].sum()),
             'fallback_n':int((mask&fb).sum()),'grid_fallback_n':int((g&fb).sum())}
        if prob is not None:
            for prefix,sel in [('',mask),('grid_',g)]:
                p=prob[sel]; outcome=y[sel]; assigned=np.where(outcome,p,1-p); bad=assigned==0
                row.update({prefix+'events':int(outcome.sum()),prefix+'probability_sum':float(p.sum()),
                    prefix+'exact_zero':int((p==0).sum()),prefix+'exact_one':int((p==1).sum()),
                    prefix+'impossible':int(bad.sum()),prefix+'finite_log_loss_sum':float(-np.log(assigned[~bad]).sum())})
        if mask.any(): rows.append(row)

    def use_uniform(result, control, fallback):
        for k in result: result[k][fallback]=control[k][fallback]
        return result

    with threadpool_limits(limits=1,user_api='blas'):
        for date,x in sessions.items():
            f=features[date]; state=f.loc[:,list(FEATURES)]
            assert state.index.equals(x.index)
            ix,today=joint_path_statistics(x)
            if date in readiness.index:
                rr=readiness.loc[date]; done+=1
                assert len(hist_dates)==int(rr.prior_joint_sessions)
                assert all(d<date for d in hist_dates)
                history=np.concatenate(hist_state); ids=np.repeat(hist_dates,[len(a) for a in hist_state])
                paths={h:np.concatenate(a) for h,a in hist_paths.items()}
                assert len(history)==len(ids)==len(paths[1])==len(paths[15])==int(rr.prior_joint_paths)
                ready=pd.Series(x.index.isin(ix),index=x.index)&np.isfinite(x[systems['Structural VWAP']+systems['Descriptive occupancy']]).all(axis=1)
                lv=local_variances(x); local={}
                for h in (1,15):
                    p=refs.loc[(date,h)]
                    assert p.model==('C' if h==1 else 'C-SC') and p.training_sessions>=40
                    ref=inherited_reference_scale(x,h,p)
                    ready &= ref.notna()
                    local[h]=variance_forecasts(x,lv,h)['Local H15']
                assert ready.sum()==int(rr.inherited_origins)==int(rr.matched_origins)
                origins=x.index[ready]
                assert len(origins)>0 and all(pd.Timestamp(refs.loc[(date,h),'training_last_target'])<origins.min() for h in (1,15))
                base=x.loc[origins,'base_scale_1'].to_numpy(float)
                factors={h:np.sqrt(local[h].loc[origins]/x.loc[origins,f'base_scale_{h}'].pow(2)).to_numpy() for h in (1,15)}
                np.testing.assert_allclose(factors[1],factors[15],rtol=1e-10,atol=1e-10)
                assert np.isfinite(factors[15]).all() and (factors[15]>0).all()
                scales={'Inherited scale':base,'Local H15':base*factors[15]}
                grid=minute_phase(origins,15)==0
                assert grid.sum()==int(rr.grid_origins) and (~grid).sum()==int(rr.between_grid_origins)
                current=state.loc[origins].to_numpy(float)
                vol=np.searchsorted(np.quantile(np.concatenate(hist_base),[1/3,2/3]),base,side='right')
                obs={h:future_observations(x,h).loc[origins] for h in (1,15)}
                # Readiness is decided before outcome inspection; this complete cohort has no missing outcomes.
                assert all(np.isfinite(a).all().all() for a in obs.values())
                close=x.close.loc[origins].to_numpy(); bands={k:x.loc[origins,v].to_numpy() for k,v in systems.items()}
                sorted_paths={h:np.sort(p,axis=0) for h,p in paths.items()}
                uniform_prepared={h:prepare_empirical_terminal(p[:,0]) for h,p in sorted_paths.items()}
                controls={}
                for kind in WEIGHTS:
                    law=RankLaw(history,ids,kind); alpha,fb,reason=law.coefficients(current)
                    diag=law.diagnostics(alpha)
                    # Exact concentration at deterministic first/middle/last origin; all-origin bounds elsewhere.
                    audits=sorted(set([0,len(origins)//2,len(origins)-1]))
                    ex=[law.exact_concentration(alpha[i]) for i in audits]
                    for i,(m,t) in zip(audits,ex):
                        assert m<=diag['max_path_weight_bound'][i]+1e-12 and t<=diag['top_1pct_path_mass_bound'][i]+1e-12
                    info=dict(track=track,session_date=date,weighting=kind,origins=len(origins),grid_origins=int(grid.sum()),
                              historical_paths=len(history),historical_sessions=len(hist_dates),fallback_n=int(fb.sum()),
                              grid_fallback_n=int((fb&grid).sum()),missing_level=float((~np.isfinite(history[:,0])).mean()),
                              missing_dynamics=float((~np.isfinite(history[:,1])).mean()),
                              exact_audit_max_path_weight=max(m for m,t in ex),exact_audit_max_top_1pct_mass=max(t for m,t in ex))
                    for k,v in diag.items():
                        info.update({k+'_min':float(v.min()),k+'_mean':float(v.mean()),k+'_max':float(v.max())})
                    for why in ('prior sessions','historical missingness','current missingness','effective support'):
                        info['fallback_'+why.replace(' ','_')]=int((reason==why).sum())
                    support.append(info)
                    if kind!='Uniform': prepared=prepare_paths(paths,law)
                    for scale_name,scale in scales.items():
                        model=scale_name+' / '+kind; previous={}
                        for h in (1,15):
                            label=dict(track=track,session_date=date,horizon=h,law='Common-path empirical',model=model)
                            y=obs[h].terminal.to_numpy()-close
                            key=(scale_name,h,'terminal')
                            if kind=='Uniform':
                                sc=empirical_terminal_scores(y,scale,uniform_prepared[h]); controls[key]=sc
                            else:
                                sc=use_uniform(prepared[h][0].terminal(y,scale,alpha),controls[key],fb)
                            for task,loss in [('Terminal CRPS',sc['crps']),('Terminal pinball',sc['pinball'].mean(axis=1))]:
                                add_score({**label,'boundary_system':'Displacement','task':task},loss,grid,np.ones(len(grid),bool),fb)
                            terminal_cal((track,h,model),sc,vol,fb,grid)
                            combined=[]
                            for system,b in bands.items():
                                key=(scale_name,h,system)
                                if kind=='Uniform':
                                    a=joint_boundary_scores(close,obs[h],b,scale,sorted_paths[h]); controls[key]=a
                                else:
                                    a=use_uniform(weighted_boundaries(close,obs[h],b,scale,prepared[h],alpha),controls[key],fb)
                                combined.append(a)
                                check=joint_coherence(a,close,b,previous.get(system)); previous[system]=a['p_reach']
                                coherence.append({**label,'boundary_system':system,**check})
                                for task,pk,yk in [('Directional terminal','p_term','y_term'),('Directional reach','p_reach','y_reach')]:
                                    p,yb=a[pk],a[yk]; active=a['active']
                                    add_score({**label,'boundary_system':system,'task':task},(p-yb)**2,grid[:,None],active,fb[:,None],p,yb)
                                    reliability((track,h,model,system,task),p[active],yb[active],a['up'][active],
                                        np.broadcast_to(vol[:,None],p.shape)[active],np.broadcast_to(fb[:,None],p.shape)[active])
                                for task,lk in [('Zone RPS','rps'),('Zone Brier','zone_brier')]:
                                    add_score({**label,'boundary_system':system,'task':task},a[lk],grid,np.ones(len(grid),bool),fb)
                            both={k:np.concatenate([a[k] for a in combined],axis=1) for k in ('p_term','p_reach','active','up')}
                            b=np.concatenate(list(bands.values()),axis=1)
                            check=joint_coherence(both,close,b,previous.get('Both geometries')); previous['Both geometries']=both['p_reach']
                            coherence.append({**label,'boundary_system':'Both geometries',**check})
                    if kind!='Uniform': del prepared
                # Compare every uniform all/grid score against the committed sufficient statistics.
                for row in reversed(rows):
                    if row['session_date']!=date: break
                    if not row['model'].endswith(' / Uniform'): continue
                    scale_name=row['model'].split(' / ')[0]
                    k=(date,row['horizon'],row['boundary_system'],row['task'],scale_name)
                    prev=old.loc[k]
                    for name in ('observations','grid_observations'): assert row[name]==int(prev[name])
                    for name in ('loss_sum','grid_loss_sum'): np.testing.assert_allclose(row[name],prev[name],rtol=1e-9,atol=1e-8)
                    parity.append(dict(track=track,session_date=date,horizon=row['horizon'],boundary_system=row['boundary_system'],
                        task=row['task'],model=scale_name,observations=row['observations'],grid_observations=row['grid_observations'],
                        all_absolute_error=abs(row['loss_sum']-prev.loss_sum),grid_absolute_error=abs(row['grid_loss_sum']-prev.grid_loss_sum)))
                if done%50==0: print(track,done,'of',len(readiness),'sessions scored',flush=True)
            if len(ix):
                hist_state.append(state.loc[ix].to_numpy(float)); hist_dates.append(date)
                hist_base.append(x.loc[ix,'base_scale_1'].to_numpy(float))
                for h in (1,15): hist_paths[h].append(today[h])
    assert done==len(readiness)
    raw=pd.DataFrame(rows); keys=['track','session_date','horizon','law','boundary_system','task','model']
    assert not raw.duplicated(keys).any()
    assert raw.groupby(keys[:-1]).model.nunique().eq(6).all()
    assert raw.groupby(keys[:-1])[['observations','grid_observations']].nunique().eq(1).all().all()
    assert len(parity)==len(raw)//3==len(old)
    compact=raw[keys+['observations','loss_sum','grid_observations','grid_loss_sum']].copy()
    numeric=[c for c in raw if c not in keys]; summary=raw.groupby([k for k in keys if k!='session_date'],as_index=False)[numeric].sum()
    cal_rows=[]; quant_rows=[]; pit_rows=[]
    for (tr,h,m,s,t,view),a in cal.items():
        names={'Overall':['All'],'Direction':['Down','Up'],'Volatility':['Low','Middle','High'],'Fallback':['No fallback','Fallback']}[view]
        for i,(n,p,y,l,z,o,bad,ns) in enumerate(a):
            if n: cal_rows.append(dict(track=tr,horizon=h,model=m,boundary_system=s,task=t,view=view,stratum=names[i//10],bin=i%10,
                observations=int(n),sessions=int(ns),mean_probability=p/n,observed_frequency=y/n,brier=l/n,exact_zero=int(z),exact_one=int(o),impossible=int(bad),supported=n>=200 and ns>=20))
    for (tr,h,m,v,s),a in quant.items():
        for tau,(n,k,j,p,ns) in zip(QUANTILES,a):
            quant_rows.append(dict(track=tr,horizon=h,model=m,view=v,stratum=s,quantile=tau,observations=int(n),sessions=int(ns),coverage=k/n,strict_coverage=j/n,mean_pinball=p/n,supported=n>=200 and ns>=20))
    for (tr,h,m,v,s),a in pit.items():
        for i,(n,w,ns) in enumerate(a):
            pit_rows.append(dict(track=tr,horizon=h,model=m,view=v,stratum=s,bin=i,observations=int(n),sessions=int(ns),frequency=n/a[:,0].sum(),mean_pit_interval_width=w/n if n else np.nan))
    return {k:pd.DataFrame(v) for k,v in [('session_scores',compact),('score_totals',summary),('support',support),
            ('uniform_parity',parity),('coherence',coherence),('calibration',cal_rows),('quantiles',quant_rows),('pit',pit_rows)]}