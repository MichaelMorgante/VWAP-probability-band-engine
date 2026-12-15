"""Research-only matched, prior-session forecasts of observable state targets."""
from __future__ import annotations
import numpy as np
import pandas as pd

MIN_SESSIONS = 40
RIDGE = .01  # mean squared loss + RIDGE * squared standardised slopes
CELL_SHRINK = 20.0
CELL_SESSIONS = 20


def simplex(values):
    """Euclidean projection onto the probability simplex, row by row."""
    a = np.asarray(values, float)
    u = np.sort(a, axis=1)[:, ::-1]
    j = np.arange(1, a.shape[1]+1)
    c = (np.cumsum(u, axis=1)-1)/j
    k = (u > c).sum(axis=1)-1
    p = np.maximum(a-c[np.arange(len(a)), k, None], 0)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
    return p


class RidgeMoments:
    """Expanding sufficient statistics, with training-only standardisation."""
    def __init__(self, p, k):
        self.n = 0
        self.sx = np.zeros(p); self.sy = np.zeros(k)
        self.xx = np.zeros((p,p)); self.xy = np.zeros((p,k))

    def update(self, x, y):
        self.n += len(x)
        self.sx += x.sum(axis=0); self.sy += y.sum(axis=0)
        self.xx += x.T @ x; self.xy += x.T @ y

    def predict(self, x):
        if not self.n:
            raise ValueError("No training observations")
        mx, my = self.sx/self.n, self.sy/self.n
        cov = self.xx/self.n-np.outer(mx,mx)
        cov = (cov+cov.T)/2
        spread = np.sqrt(np.maximum(np.diag(cov),0))
        spread = np.where(spread > 1e-12*np.maximum(1,abs(mx)), spread, 1.)
        a = cov/np.outer(spread,spread)
        b = (self.xy/self.n-np.outer(mx,my))/spread[:,None]
        beta = np.linalg.solve(a+RIDGE*np.eye(len(mx)),b)
        return my + ((x-mx)/spread) @ beta


def direction_run(direction):
    """Observed consecutive nonzero signs of trailing efficiency; no ATH labels."""
    out = np.full(len(direction), np.nan)
    previous, age = np.nan, 0
    for i, d in enumerate(direction):
        if not np.isfinite(d):
            previous, age = np.nan, 0
            continue
        age = 0 if d == 0 else age+1 if d == previous else 1
        out[i] = age
        previous = d
    return pd.Series(out,index=direction.index)


def direction_panel(x, f):
    """Causal covariates; alignment uses the origin's observable efficiency sign."""
    d = f['direction']
    z = pd.DataFrame(index=x.index)
    z['direction'] = d
    z['eff'] = f['efficiency_20'].abs()
    z['eff5'] = d*f['efficiency_5']
    z['eff60'] = d*f['efficiency_60']
    z['strength'] = f['strength_20']
    z['align_translation1'] = d*f['translation_1']
    z['align_translation20'] = d*f['translation_20']
    z['align_z'] = d*f['structural_z']
    z['align_occupancy'] = d*(f['occupancy_position']-.5)
    z['log_scale'] = np.log(x['base_scale_1'].where(x['base_scale_1'].gt(0)))
    z['vol_level'] = f['volatility_log_level']
    z['vol_ratio'] = f['volatility_log_ratio']
    z['log_width_scale'] = np.log(f['structural_scale_ratio'].where(f['structural_scale_ratio'].gt(0)))
    z['log_reference_weight'] = np.log(f['reference_weight'].where(f['reference_weight'].gt(0)))
    z['age'] = f['anchor_age_minutes']/60
    z['dispersion1'] = f['dispersion_1']
    z['dispersion_points1'] = f['dispersion_points_1']
    z['expansion20'] = f['structural_change_20']
    z['dispersion_points20'] = x['sigma'].diff(20)
    z['sign_fraction'] = f['aligned_sign_fraction']
    z['sign_dependence'] = f['sign_dependence_20']
    z['log_direction_run'] = np.log1p(direction_run(d))
    z['deterioration'] = f['efficiency_change_aligned_5']
    z['pullback'] = f['pullback_20']
    z['activity'] = f['activity_log_ratio']
    z['surprise'] = f['surprise_1']
    return z.replace([np.inf,-np.inf],np.nan)


def partition_codes(history, current):
    """Prior-only efficiency thirds × volatility median; equal cutoffs allowed."""
    cuts = np.quantile(history[:,0],[1/3,2/3])
    vcut = np.median(history[:,1])
    def encode(a):
        return 2*np.searchsorted(cuts,a[:,0],side='right')+(a[:,1]>vcut).astype(int)
    return encode(history),encode(current),cuts,vcut


def cell_predictions(hist_codes, current_codes, history_y, history_dates, mean):
    """Historical cell means with explicit contributing-session fallback."""
    p = np.broadcast_to(mean,(len(current_codes),len(mean))).copy()
    fallback = np.ones(len(p),bool)
    for cell in np.unique(current_codes):
        h = hist_codes == cell; c = current_codes == cell
        n = int(h.sum())
        if n and np.unique(history_dates[h]).size >= CELL_SESSIONS:
            p[c] = (history_y[h].sum(axis=0)+CELL_SHRINK*mean)/(n+CELL_SHRINK)
            fallback[c] = False
    return p, fallback


def walk_state(sessions, *, task, horizon, models, category_models=None,
                deterministic=False, min_sessions=MIN_SESSIONS, prediction_sink=None):
    """Each frame: eligible, target, date-local clock, covariates, optional labels.

    All candidates share a finite-feature population per task, both training
    and evaluation. Forecasts for the entire session precede its update.
    Category labels are descriptive, not latent truth. No 2026 dates accepted.
    """
    if prediction_sink is not None and task != "log_variance_change":
        raise ValueError("Prediction capture is restricted to scalar volatility transitions")

    category_models = category_models or {}
    cols = list(dict.fromkeys(c for fs in models.values() for c in fs))
    if deterministic:
        cols = list(dict.fromkeys(cols+['eff','vol_level']))
    is_class = task == 'response'
    width = 3 if is_class else 1
    regressions = {m:RidgeMoments(len(fs),width) for m,fs in models.items()}
    names = ['Historical mean',*models,*category_models]
    if task in ('aligned_return','log_variance_change'): names += ['Zero mean']
    if task == 'efficiency': names += ['Efficiency persistence']
    if deterministic: names += ['Observable cells']
    hist_y, hist_x, hist_date = [],[],[]
    hist_cat = {m:[] for m in category_models}
    ntrain = 0; ysum = np.zeros(width); training_sessions = 0
    latest_target = None
    rows, ready, calibration, residuals = [],[],[],[]
    for date, frame in sorted(sessions.items()):
        assert str(date)[:4] in ('2022','2023','2024','2025')
        assert frame.index.is_unique and frame.index.is_monotonic_increasing
        eligible = frame['eligible'].astype(bool)
        finite = np.isfinite(frame[cols].to_numpy(float)).all(axis=1)
        for c in category_models.values(): finite &= frame[c].notna().to_numpy()
        if 'direction' in frame:
            finite &= frame['direction'].abs().eq(1).to_numpy()
        feature_ready = eligible & finite
        complete = frame['target'].notna() & np.isfinite(frame['target'])
        scheduled = frame.index+pd.Timedelta(minutes=horizon)<=frame.index[-1]
        forecast_frame = frame.loc[feature_ready & scheduled]
        score_mask = complete.loc[forecast_frame.index].to_numpy(bool)
        sample = forecast_frame.loc[score_mask]
        assert not (complete & ~scheduled).any(), "Target crosses session end"
        target = sample['target'].to_numpy(float)
        if is_class:
            assert np.isin(target,[-1,0,1]).all()
            y = (target[:,None] == np.array([-1,0,1])).astype(float)
        else:
            y = target[:,None]
        can_forecast = training_sessions>=min_sessions and ntrain>0 and len(forecast_frame)>0
        can_score = can_forecast and len(sample)>0
        ready.append(dict(session_date=date,eligible=int(eligible.sum()),feature_ready=int(feature_ready.sum()),
                          scheduled_followup=int((eligible & scheduled).sum()),
                          forecast_ready=len(forecast_frame) if can_forecast else 0,
                          defined_target=int((eligible&complete).sum()),common=len(sample),
                          matched=len(sample) if can_score else 0,training_sessions=training_sessions,
                          training_observations=ntrain))
        if can_forecast:
            assert latest_target < forecast_frame.index.min()
            mu = ysum/ntrain
            shape = (len(forecast_frame),width)
            predictions = {'Historical mean':np.broadcast_to(mu,shape)}
            for m,fs in models.items(): predictions[m] = regressions[m].predict(forecast_frame[fs].to_numpy(float))
            if task in ('aligned_return','log_variance_change'): predictions['Zero mean']=np.zeros(shape)
            if task=='efficiency': predictions['Efficiency persistence']=forecast_frame[['eff']].to_numpy(float)
            fallbacks={}
            if deterministic or category_models:
                hy, hd = np.concatenate(hist_y),np.concatenate(hist_date)
            if deterministic:
                hc,cc,cuts,vcut=partition_codes(np.concatenate(hist_x),forecast_frame[['eff','vol_level']].to_numpy(float))
                predictions['Observable cells'],fallbacks['Observable cells']=cell_predictions(hc,cc,hy,hd,mu)
            for m,c in category_models.items():
                predictions[m],fallbacks[m]=cell_predictions(np.concatenate(hist_cat[m]),forecast_frame[c].to_numpy(str),hy,hd,mu)
            if prediction_sink is not None:
                prediction_sink(date, forecast_frame.index.copy(),
                                {m: v.copy() for m, v in predictions.items()},
                                latest_target, training_sessions, ntrain)
            # Score only defined outcomes, after forming every eligible forecast.
            # A fixed minute phase; diagnostic only, no claim of independence.
            nonoverlap=(sample.index.hour*60+sample.index.minute)%horizon==0
            for m in names if can_score else ():
                pred=predictions[m][score_mask]
                if is_class:
                    pred=simplex(pred)
                    error=.5*np.square(pred-y).sum(axis=1)
                    scalar_resid=(y-pred) @ np.array([-1.,0.,1.])
                    for j,label in enumerate(('reversal','tie','continuation')):
                        bins=np.minimum((pred[:,j]*10).astype(int),9)
                        for b in np.unique(bins):
                            ix=bins==b
                            calibration.append(dict(session_date=date,model=m,state=label,bin=int(b),
                                observations=int(ix.sum()),probability_sum=float(pred[ix,j].sum()),events=int(y[ix,j].sum())))
                else:
                    if task=='efficiency': pred=np.clip(pred,-1,1)
                    scalar_resid=(y-pred).ravel(); error=scalar_resid**2
                assert np.isfinite(error).all()
                rows.append(dict(session_date=date,model=m,observations=len(y),loss_sum=float(error.sum()),
                    nonoverlap_n=int(nonoverlap.sum()),nonoverlap_loss_sum=float(error[nonoverlap].sum()),
                    fallback_n=int(fallbacks.get(m,np.zeros(len(forecast_frame),bool))[score_mask].sum())))
                # Correlation only for genuinely separated clock times in the same session.
                r=pd.Series(scalar_resid,index=sample.index)
                for lag in sorted(set((1,horizon,20))):
                    shifted=r.reindex(r.index-pd.Timedelta(minutes=lag)).to_numpy()
                    good=np.isfinite(shifted)
                    aa,bb=r.to_numpy()[good],shifted[good]
                    corr=np.corrcoef(aa,bb)[0,1] if len(aa)>2 and aa.std()>0 and bb.std()>0 else np.nan
                    residuals.append(dict(session_date=date,model=m,lag=lag,pairs=int(good.sum()),correlation=corr,
                                          mean_residual=float(r.mean())))
        # No information from this session enters earlier or same-session fits.
        if len(sample):
            for m,fs in models.items(): regressions[m].update(sample[fs].to_numpy(float),y)
            if deterministic or category_models:
                hist_y.append(y); hist_date.append(np.full(len(y),training_sessions))
            if deterministic: hist_x.append(sample[['eff','vol_level']].to_numpy(float))
            for m,c in category_models.items(): hist_cat[m].append(sample[c].to_numpy(str))
            ysum+=y.sum(axis=0); ntrain+=len(y); training_sessions+=1
            latest_target=sample.index.max()+pd.Timedelta(minutes=horizon)
    return tuple(pd.DataFrame(v) for v in (rows,ready,calibration,residuals))


def paired_intervals(scores, calendars, contrasts, *, replications=2000, seed=42):
    """Observation-weighted matched deltas; simultaneous family per track/task/horizon.

    All eligible sessions in each track's calendar, including zero-score sessions.
    Circular blocks are in complete-session order, not wall-clock minutes;
    no cross-track concatenation. Wrap and coverage gaps are limitations.
    """
    result=[]
    for keys, group in scores.groupby(['track','task','horizon'],sort=True):
        track,task,horizon=keys
        dates=pd.Index(calendars[track]); assert dates.is_unique and dates.is_monotonic_increasing
        available=set(group['model'])
        pairs=[(a,b) for a,b in contrasts if a in available and b in available]
        if not pairs: continue
        losses=[]; counts=[]; deltas_no=[]
        for a,b in pairs:
            aa=group[group.model.eq(a)].set_index('session_date').sort_index()
            bb=group[group.model.eq(b)].set_index('session_date').sort_index()
            assert aa.index.is_unique and aa.index.equals(bb.index) and aa.index.isin(dates).all()
            np.testing.assert_array_equal(aa.observations,bb.observations)
            np.testing.assert_array_equal(aa.nonoverlap_n,bb.nonoverlap_n)
            losses.append((aa.loss_sum-bb.loss_sum).reindex(dates,fill_value=0).to_numpy())
            counts.append(aa.observations.reindex(dates,fill_value=0).to_numpy())
            nn=aa.nonoverlap_n.sum()
            deltas_no.append((aa.nonoverlap_loss_sum-bb.nonoverlap_loss_sum).sum()/nn if nn else np.nan)
        loss=np.column_stack(losses); count=np.column_stack(counts)
        total=count.sum(axis=0); support=(count>0).sum(axis=0)
        point=np.divide(loss.sum(axis=0),total,out=np.full(len(pairs),np.nan),where=total>0)
        rng=np.random.default_rng(seed); n=len(dates)
        for block in (1,5,10):
            starts=rng.integers(0,n,size=(replications,(n+block-1)//block))
            ix=((starts[:,:,None]+np.arange(block))%n).reshape(replications,-1)[:,:n]
            boot=np.full((replications,len(pairs)),np.nan)
            for j in range(len(pairs)):
                numerator=loss[:,j][ix].sum(axis=1); denominator=count[:,j][ix].sum(axis=1)
                boot[:,j]=np.divide(numerator,denominator,out=np.full(replications,np.nan),where=denominator>0)
            se=boot.std(axis=0,ddof=1)
            valid=np.isfinite(se)&(se>0)&(support>=max(10,2*block))
            half=np.full(len(pairs),np.nan)
            if valid.any():
                maximum=np.abs((boot[:,valid]-point[valid])/se[valid]).max(axis=1)
                half[valid]=np.quantile(maximum,.95)*se[valid]
            for j,(a,b) in enumerate(pairs):
                lo,hi=point[j]-half[j],point[j]+half[j]
                conclusion='inconclusive support' if not valid[j] else 'candidate' if hi<0 else 'benchmark' if lo>0 else 'inconclusive interval'
                result.append(dict(track=track,task=task,horizon=horizon,candidate=a,benchmark=b,block=block,
                    calendar_sessions=n,contributing_sessions=int(support[j]),observations=int(total[j]),
                    delta_loss=point[j],nonoverlap_delta=deltas_no[j],bootstrap_se=se[j],lower=lo,upper=hi,conclusion=conclusion))
    return pd.DataFrame(result)


def summarize_scores(scores):
    s=scores.groupby(['track','task','horizon','model'],as_index=False).sum(numeric_only=True)
    s['mean_loss']=s.loss_sum/s.observations
    s['nonoverlap_loss']=s.nonoverlap_loss_sum/s.nonoverlap_n.replace(0,np.nan)
    s['fallback_fraction']=s.fallback_n/s.observations
    return s