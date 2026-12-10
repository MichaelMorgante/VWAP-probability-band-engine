"""Research-only two-state Gaussian emissions, prior-only fits and forward filters."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import logsumexp

CADENCE = 15
MIN_SESSIONS = 40
VAR_FLOOR = 1e-4  # standardized log-level variance
PROB_FLOOR = 1e-12
MAX_ITER = 400
TOL = 1e-6


@dataclass
class GaussianStates:
    mean: np.ndarray
    variance: np.ndarray
    initial: np.ndarray
    transition: np.ndarray


def normalize(a, axis=-1):
    a = np.maximum(a, PROB_FLOOR)
    return a / a.sum(axis=axis, keepdims=True)


def ordered(p):
    k = np.argsort(p.mean)
    return GaussianStates(p.mean[k], p.variance[k], p.initial[k], p.transition[np.ix_(k,k)])


def emission_log(x, p):
    return -.5*(np.log(2*np.pi*p.variance)+(np.asarray(x)[...,None]-p.mean)**2/p.variance)


def groups_by_length(sequences):
    groups = {}
    for s in sequences:
        s = np.asarray(s, float)
        if s.ndim != 1 or not len(s) or not np.isfinite(s).all():
            raise ValueError('Expected nonempty finite univariate segments')
        groups.setdefault(len(s), []).append(s)
    return [np.stack(v) for _,v in sorted(groups.items())]


def forward_backward(group, p, training=False):
    """Batched log-domain filter; backward quantities exist only in fitting."""
    e = emission_log(group,p)
    n,t,_ = e.shape
    la = np.empty_like(e); logs = np.empty((n,t))
    tr = np.log(p.transition)
    a = np.broadcast_to(np.log(p.initial),(n,2))
    for j in range(t):
        z = a+e[:,j]
        logs[:,j] = logsumexp(z,axis=1)
        la[:,j] = z-logs[:,j,None]
        if j+1<t:
            a = logsumexp(la[:,j,:,None]+tr[None,:,:],axis=1)
    if not training:
        return np.exp(la), logs
    lb = np.zeros_like(e); xi = np.zeros((2,2))
    for j in range(t-2,-1,-1):
        z = tr[None,:,:]+(e[:,j+1]+lb[:,j+1])[:,None,:]
        lb[:,j] = logsumexp(z,axis=2)-logs[:,j+1,None]
        pair = la[:,j,:,None]+z-logs[:,j+1,None,None]
        xi += np.exp(pair).sum(axis=0)
    lg = la+lb
    gamma = np.exp(lg-logsumexp(lg,axis=2,keepdims=True))
    return gamma, logs, xi


def em_statistics(groups,p,markov):
    counts=np.zeros(2); sx=np.zeros(2); sx2=np.zeros(2)
    initial=np.zeros(2); trans=np.zeros((2,2)); ll=0.
    for g in groups:
        if markov:
            w,logs,xi=forward_backward(g,p,training=True)
            initial+=w[:,0].sum(axis=0); trans+=xi
        else:
            z=emission_log(g,p)+np.log(p.initial)
            logs=logsumexp(z,axis=2)
            w=np.exp(z-logs[...,None])
        ll+=float(logs.sum()); counts+=w.sum(axis=(0,1))
        sx+=(w*g[...,None]).sum(axis=(0,1))
        sx2+=(w*g[...,None]**2).sum(axis=(0,1))
    return ll,counts,sx,sx2,initial,trans


def fit_em(groups,initial,markov,max_iter=MAX_ITER,tol=TOL):
    p=initial; previous=None; status='iteration limit'
    for i in range(max_iter+1):
        ll,n,sx,sx2,pi,tr=em_statistics(groups,p,markov)
        if not np.isfinite(ll) or not np.isfinite(n).all():
            status='nonfinite'; break
        if previous is not None:
            improvement=ll-previous
            if improvement < -1e-8*(1+abs(previous)):
                status='likelihood decrease'; break
            if abs(improvement)<=tol*(1+abs(previous)):
                status='converged'; break
        if (n<=PROB_FLOOR).any():
            status='empty state'; break
        if i==max_iter: break
        m=sx/n; v=np.maximum(sx2/n-m*m,VAR_FLOOR)
        weights=normalize(n)
        p=GaussianStates(m,v,normalize(pi) if markov else weights,
                         normalize(tr,axis=1) if markov else np.tile(weights,(2,1)))
        previous=ll
    p=ordered(p)
    # Relabel posterior masses using the returned sorted state parameters.
    ll,n,*_=em_statistics(groups,p,markov)
    if status=='converged' and (n.min()/n.sum()<.01 or p.mean[1]-p.mean[0]<1e-6):
        status='degenerate state'
    return p,dict(status=status,iterations=i,train_loglik=ll,
                  low_mass=float(n[0]/n.sum()),high_mass=float(n[1]/n.sum()),
                  variance_floor_states=int((p.variance<=VAR_FLOOR).sum()))


def fit_pair(sequences):
    """Same data/transform, 2 states, Gaussian variance floor and label rule.

    Mixture uses quantile initialization. HMM uses its fitted emissions with
    two fixed transition starts (iid and sticky); select on training only.
    No retrospective smoothed probabilities leave this fitting function.
    """
    x=np.concatenate(sequences); center=float(x.mean()); scale=float(x.std())
    if not np.isfinite(scale) or scale<1e-8:
        raise ValueError('Constant or invalid training feature')
    groups=groups_by_length([(a-center)/scale for a in sequences])
    z=(x-center)/scale; w=np.full(2,.5)
    initial=GaussianStates(np.quantile(z,[.25,.75]),np.ones(2),w,np.tile(w,(2,1)))
    mix,mi=fit_em(groups,initial,False)
    candidates={}; infos={'mixture':mi}
    for name,a in [('iid',mix.transition),('sticky',np.array([[.8,.2],[.2,.8]]))]:
        p=GaussianStates(mix.mean.copy(),mix.variance.copy(),mix.initial.copy(),a.copy())
        candidates[name],infos[name]=fit_em(groups,p,True)
    good=[k for k in candidates if infos[k]['status']=='converged']
    # Keep the best *converged* training solution. An unsuccessful start is logged.
    best=max(good or list(candidates),key=lambda k:infos[k]['train_loglik'])
    hmm=candidates[best]
    ready=mi['status']=='converged' and infos[best]['status']=='converged'
    return dict(mix=mix,hmm=hmm,center=center,scale=scale,median=float(np.median(x)),
                selected=best,infos=infos,ready=ready,observations=len(x),segments=len(sequences))


def segments(series,cadence=CADENCE):
    """Gaps and sessions terminate a sequence; never bridge missing data."""
    if not series.index.is_unique or not series.index.is_monotonic_increasing or series.index.tz is None:
        raise ValueError('Invalid availability index')
    a=series.loc[np.isfinite(series.to_numpy(float))]
    if a.empty: return []
    starts=np.r_[0, np.flatnonzero((a.index[1:]-a.index[:-1])!=pd.Timedelta(minutes=cadence))+1,len(a)]
    return [a.iloc[i:j] for i,j in zip(starts[:-1],starts[1:])]


def filter_segment(values,fit):
    x=(np.asarray(values,float)-fit['center'])/fit['scale']
    g=x[None,:]
    pm,lm=forward_backward(g,fit['mix']); ph,lh=forward_backward(g,fit['hmm'])
    # Densities in the *original* log-level units (training-only Jacobian).
    normal=-.5*(np.log(2*np.pi)+x*x)-np.log(fit['scale'])
    return np.column_stack([pm[0,:,1],ph[0,:,1],lm[0]-np.log(fit['scale']),
                            lh[0]-np.log(fit['scale']),normal])


def walk_emissions(sessions,features=('block_level','recursive_level'),min_sessions=MIN_SESSIONS):
    """Monthly scheduled refits, strictly earlier sessions, common emission rows.

    The only observations supplied are eligible, completed measurements. No
    target data. At a failed refit the month is unavailable (no stale fallback).
    """
    history={f:[] for f in features}; history_dates=[]; fit_rows=[]; ready_rows=[]
    predictions={}; month=None; fits={}; fit_date=None; latest=None
    for date,frame in sorted(sessions.items()):
        assert str(date)[:4] in ('2022','2023','2024','2025')
        assert (frame.index.minute%CADENCE==0).all()
        common=frame[list(features)].copy()
        common.loc[~np.isfinite(common.to_numpy(float)).all(axis=1),:]=np.nan
        pieces={f:segments(common[f]) for f in features}
        assert len({sum(len(s) for s in a) for a in pieces.values()})==1
        if str(date)[:7]!=month:
            month=str(date)[:7]; fit_date=date; fits={}
            if len(history_dates)>=min_sessions:
                assert history_dates[-1]<date and latest<frame.index.min()
                for f in features:
                    fit=fit_pair(history[f]); fits[f]=fit
                    for model,p,info in [('mixture',fit['mix'],fit['infos']['mixture']),
                                         ('HMM iid start',None,fit['infos']['iid']),
                                         ('HMM sticky start',None,fit['infos']['sticky']),
                                         ('HMM',fit['hmm'],fit['infos'][fit['selected']])]:
                        row=dict(feature=f,fit_date=date,latest_training_date=history_dates[-1],
                                 latest_training_origin=latest,training_sessions=len(history_dates),
                                 training_observations=fit['observations'],training_segments=fit['segments'],
                                 model=model,selected_start=fit['selected'],pair_ready=fit['ready'],
                                 center=fit['center'],scale=fit['scale'],**info)
                        if p is not None:
                            for j,k in enumerate(('low','high')):
                                row[f'{k}_mean']=fit['center']+fit['scale']*p.mean[j]
                                row[f'{k}_sd']=fit['scale']*np.sqrt(p.variance[j])
                                row[f'{k}_initial']=p.initial[j]
                                row[f'{k}_self_transition']=p.transition[j,j]
                                row[f'{k}_expected_minutes']=CADENCE/p.transition[j,1-j]
                            row['mean_separation_std']=p.mean[1]-p.mean[0]
                        fit_rows.append(row)
        pair_ready=len(fits)==len(features) and all(f['ready'] for f in fits.values())
        ready_rows.append(dict(session_date=date,scheduled=len(frame),common=int(common.notna().all(axis=1).sum()),
                               fit_date=fit_date,training_sessions=len(history_dates),pair_ready=pair_ready,
                               filtered=int(common.notna().all(axis=1).sum()) if pair_ready else 0))
        out=pd.DataFrame(index=frame.index)
        for f in features:
            for c in ('p_mix','p_hmm','ll_mix','ll_hmm','ll_normal','cell','segment_start'):
                out[f'{f}_{c}']=np.nan
            if pair_ready:
                fit=fits[f]
                for s in pieces[f]:
                    a=filter_segment(s.to_numpy(),fit)
                    out.loc[s.index,[f'{f}_{c}' for c in ('p_mix','p_hmm','ll_mix','ll_hmm','ll_normal')]]=a
                    out.loc[s.index,f'{f}_cell']=(s.to_numpy()>fit['median']).astype(float)
                    out.loc[s.index,f'{f}_segment_start']=np.r_[1.,np.zeros(len(s)-1)]
        predictions[date]=out
        if pieces[features[0]]:
            for f in features: history[f].extend(s.to_numpy(float) for s in pieces[f])
            history_dates.append(date); latest=pieces[features[0]][-1].index[-1]
    return predictions,pd.DataFrame(fit_rows),pd.DataFrame(ready_rows)

# Prospective outcome forecasts use only archived, originally filtered values.
from .market_state_prospective import RidgeMoments

RATIO_FLOOR = 1e-3  # positive variance multiplier for QLIKE; report all clipping


def walk_outcomes(sessions, horizon, models, min_sessions=MIN_SESSIONS):
    """Matched expanding ridge fits for two distinct independent outcomes.

    For RV, fit the normalized realized-variance ratio RV / Local H15 variance;
    multiply the positive predicted ratio by the known scale. For log variance
    change, fit the original target directly. Train on previously scored
    *historically filtered* rows, never post-hoc states. No same-day update.
    """
    cols=list(dict.fromkeys(c for fs in models.values() for c in fs))
    score_rows=[]; ready_rows=[]; phase_rows=[]
    for task in ('log_variance_change','RV'):
        moments={m:RidgeMoments(len(fs),1) for m,fs in models.items()}
        training_sessions=0; ntrain=0; ysum=0.; latest=None
        for date,z in sorted(sessions.items()):
            assert str(date)[:4] in ('2022','2023','2024','2025')
            assert z.index.is_unique and z.index.is_monotonic_increasing and z.index.tz is not None
            assert (z.index.minute%CADENCE==0).all()
            # scheduled follows the known session end, not observed target readiness.
            sched=z['scheduled'].astype(bool)
            finite=np.isfinite(z[cols].to_numpy(float)).all(axis=1)
            if task=='RV':
                finite &= np.isfinite(z['scale']) & z['scale'].gt(0)
                if horizon==15: finite &= np.isfinite(z['inherited_scale']) & z['inherited_scale'].gt(0)
            feature_ready=finite & sched
            frame=z.loc[feature_ready]
            y=frame[task].to_numpy(float)
            ok=np.isfinite(y)
            if task=='RV': ok &= y>=0
            sample=frame.loc[ok]
            outcome=y[ok]
            train_y=outcome/sample.scale.to_numpy(float) if task=='RV' else outcome
            assert np.isfinite(train_y).all()
            assert not z.loc[~sched,task].notna().any()
            can=training_sessions>=min_sessions and ntrain>0 and len(frame)>0
            ready_rows.append(dict(session_date=date,task=task,horizon=horizon,scheduled=int(sched.sum()),
                emission_ready=int(z['emission_ready'].sum()),feature_ready=len(frame),defined=len(sample),
                forecast_ready=len(frame) if can else 0,matched=len(sample) if can else 0,
                training_sessions=training_sessions,training_observations=ntrain,latest_training_target=latest))
            if can:
                assert latest < frame.index.min()
                # All forecasts formed before using this session's observed outcomes.
                predictions={m:a.predict(frame[models[m]].to_numpy(float)).ravel() for m,a in moments.items()}
                predictions['Historical mean']=np.full(len(frame),ysum/ntrain)
                if task=='log_variance_change': predictions['Zero mean']=np.zeros(len(frame))
                else: predictions['Local H15']=np.ones(len(frame))
                if task=='RV' and horizon==15:
                    predictions['Inherited scale']=frame.inherited_scale.to_numpy(float)/frame.scale.to_numpy(float)
                if len(sample):
                    phases=(sample.index.hour*60+sample.index.minute)%horizon
                    fixed=phases==0
                    for model,full in predictions.items():
                        assert np.isfinite(full).all()
                        if task=='RV':
                            # Local H15 and inherited scale are unmodified controls.
                            clipped=(full<RATIO_FLOOR) if model not in ('Local H15','Inherited scale') else np.zeros(len(full),bool)
                            scale=frame.scale.to_numpy(float)
                            pred=(np.where(clipped,RATIO_FLOOR,full)*scale)[ok]
                            assert (pred>0).all() and np.isfinite(pred).all()
                            losses={'RV QLIKE':np.log(pred)+outcome/pred,'RV MSE':(outcome-pred)**2}
                        else:
                            clipped=np.zeros(len(full),bool)
                            losses={'log_variance_change':(outcome-full[ok])**2}
                        for name,loss in losses.items():
                            assert np.isfinite(loss).all()
                            score_rows.append(dict(session_date=date,task=name,horizon=horizon,model=model,
                                observations=len(loss),loss_sum=float(loss.sum()),nonoverlap_n=int(fixed.sum()),
                                nonoverlap_loss_sum=float(loss[fixed].sum()),fallback_n=0,
                                clipped_n=int(clipped[ok].sum()),forecast_clipped_n=int(clipped.sum()),forecast_n=len(full)))
                            for phase in sorted(set(phases)):
                                mask=phases==phase
                                phase_rows.append(dict(session_date=date,task=name,horizon=horizon,model=model,
                                    phase=int(phase),observations=int(mask.sum()),loss_sum=float(loss[mask].sum())))
            # No training on the current session until all its forecasts are formed.
            if len(sample):
                for model,a in moments.items(): a.update(sample[models[model]].to_numpy(float),train_y[:,None])
                training_sessions+=1; ntrain+=len(sample); ysum+=float(train_y.sum())
                latest=sample.index.max()+pd.Timedelta(minutes=horizon)
    return tuple(pd.DataFrame(a) for a in (score_rows,ready_rows,phase_rows))