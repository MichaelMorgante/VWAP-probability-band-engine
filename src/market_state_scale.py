"""Research-only continuous variance adjustments and fixed-shape probability scores."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy import stats, special
from src.market_state_prospective import RidgeMoments, RIDGE, MIN_SESSIONS, direction_panel
from src.market_state_overlap import emission_probes, minute_phase
from src.market_state_response import local_variances, variance_forecasts

MINUTE = pd.Timedelta(minutes=1)
LEVEL = ['vol_level', 'log_scale', 'age']
DYNAMICS = LEVEL + ['vol_ratio']
MEASUREMENTS = DYNAMICS + ['block_level']
STRUCTURE = MEASUREMENTS + ['expansion20', 'log_width_scale', 'log_reference_weight']
CONTINUOUS_MODELS = {'Continuous level': LEVEL, 'Continuous dynamics': DYNAMICS,
                     'Continuous measurements': MEASUREMENTS, 'Continuous + structure': STRUCTURE}
CONTINUOUS_CONTRASTS = [('Continuous level', 'Historical mean'),
    ('Continuous dynamics', 'Continuous level'), ('Continuous measurements', 'Continuous dynamics'),
    ('Continuous + structure', 'Continuous measurements'), ('Continuous measurements', 'Zero mean'),
    ('Continuous level', 'Local H15'), ('Continuous dynamics', 'Local H15'),
    ('Continuous measurements', 'Local H15'), ('Continuous + structure', 'Local H15'),
    ('Local H15', 'Inherited scale')]
RATIO_FLOOR = 1e-3


def continuous_panel(x, f):
    """Full eligible M1 clock; most recent scheduled completed block, never next block.

    A missing block invalidates the carried value at that grid timestamp. The
    age is minutes since that scheduled timestamp, not since an earlier valid block.
    No propagation across sessions or through a missing scheduled block.
    """
    z = direction_panel(x, f).loc[x.eligible_origin].copy()
    p = emission_probes(x, f, 15)
    if not len(p):
        z['block_level'] = np.nan
        z['block_age'] = np.nan
    else:
        z['block_level'] = p.block_level.reindex(z.index, method='ffill')
        last = pd.Series(p.index, index=p.index).reindex(z.index, method='ffill')
        z['block_age'] = (z.index.to_series() - last).dt.total_seconds()/60
        assert z.block_age.dropna().between(0, 14).all()
        np.testing.assert_allclose(z.loc[p.index, 'block_level'], p.block_level, equal_nan=True)
        np.testing.assert_allclose(z.loc[p.index, 'vol_level'], p.recursive_level, equal_nan=True)
    return z[STRUCTURE + ['block_age']]


def outcome_grid(x, z, targets, h, q):
    """Same 15-minute target/cohort definitions as the preceding ridge experiment."""
    g = z.loc[minute_phase(z.index, 15) == 0].copy()
    p = variance_forecasts(x, q, h)
    g['scheduled'] = g.index + h*MINUTE <= x.index[-1]
    # walk_outcomes uses this column only for a support diagnostic. No latent gate.
    g['emission_ready'] = g[STRUCTURE].notna().all(axis=1)
    g['log_variance_change'] = targets[f'log_variance_change_{h}'].reindex(g.index)
    g['RV'] = targets[f'rv_{h}'].reindex(g.index)
    g['scale'] = p['Local H15'].reindex(g.index)
    if h == 15:
        g['inherited_scale'] = p['Inherited base scale'].reindex(g.index)
    assert not g.loc[~g.scheduled, ['RV', 'log_variance_change']].notna().any().any()
    return g


def ridge_parameters(m):
    """Extract the identical RidgeMoments solution, not a new fit or penalty."""
    mx, my = m.sx/m.n, m.sy/m.n
    cov = m.xx/m.n - np.outer(mx, mx)
    cov = (cov + cov.T)/2
    spread = np.sqrt(np.maximum(np.diag(cov), 0))
    spread = np.where(spread > 1e-12*np.maximum(1, abs(mx)), spread, 1.)
    a = cov/np.outer(spread, spread)
    b = (m.xy/m.n - np.outer(mx, my))/spread[:, None]
    beta = np.linalg.solve(a + RIDGE*np.eye(len(mx)), b)
    return mx, spread, beta.ravel(), float(my[0])


def capture_ratio_parameters(sessions, models=CONTINUOUS_MODELS, min_sessions=MIN_SESSIONS):
    """M15 RV/Local-H15 fit on the common grid, export compact prior-only coefficients.

    No target filtering before forecasting. Fit all scheduled feature-ready grid
    rows whose outcomes are defined, only after that session is complete.
    """
    cols = list(dict.fromkeys(c for fs in models.values() for c in fs))
    moments = {m: RidgeMoments(len(fs), 1) for m, fs in models.items()}
    n_sessions, latest = 0, None
    rows, parity = [], []
    for date, z in sorted(sessions.items()):
        assert date[:4] in ('2022', '2023', '2024', '2025')
        assert (minute_phase(z.index, 15) == 0).all()
        finite = np.isfinite(z[cols]).all(axis=1) & z.scheduled
        finite &= np.isfinite(z.scale) & z.scale.gt(0) & np.isfinite(z.inherited_scale) & z.inherited_scale.gt(0)
        frame = z.loc[finite]
        sample = frame.loc[np.isfinite(frame.RV) & frame.RV.ge(0)]
        if n_sessions >= min_sessions and len(frame):
            assert latest < frame.index.min()
            for name, fs in models.items():
                a = moments[name]
                center, spread, beta, mean = ridge_parameters(a)
                pred = mean + ((frame[fs].to_numpy(float)-center)/spread) @ beta
                np.testing.assert_allclose(pred, a.predict(frame[fs].to_numpy(float)).ravel(), rtol=1e-12, atol=1e-12)
                rows.append(dict(session_date=date, model=name, training_sessions=n_sessions,
                    training_observations=a.n, latest_training_target=latest, features=json.dumps(fs),
                    center=json.dumps(center.tolist()), spread=json.dumps(spread.tolist()),
                    beta=json.dumps(beta.tolist()), mean=mean))
                raw = pd.Series(pred, index=frame.index).reindex(sample.index).to_numpy()
                v = np.maximum(raw, RATIO_FLOOR)*sample.scale.to_numpy()
                y = sample.RV.to_numpy()
                parity.append(dict(session_date=date, model=name, observations=len(y),
                    qlike_sum=float((np.log(v)+y/v).sum()), mse_sum=float(np.square(v-y).sum()),
                    clipped_n=int((raw<RATIO_FLOOR).sum())))
        if len(sample):
            y = (sample.RV/sample.scale).to_numpy()[:, None]
            for name, fs in models.items():
                moments[name].update(sample[fs].to_numpy(float), y)
            n_sessions += 1
            latest = sample.index.max()+15*MINUTE
    return pd.DataFrame(rows), pd.DataFrame(parity)


def ratio_from_parameters(z, p):
    fs = json.loads(p['features'])
    center, spread, beta = (np.asarray(json.loads(p[k]), float) for k in ('center', 'spread', 'beta'))
    if not (len(fs)==len(center)==len(spread)==len(beta) and (spread>0).all()):
        raise ValueError('Malformed prior-only coefficient record')
    assert int(p['training_sessions']) >= MIN_SESSIONS
    assert pd.Timestamp(p['latest_training_target']) < z.index.min()
    raw = float(p['mean']) + ((z[fs].to_numpy(float)-center)/spread) @ beta
    return pd.Series(raw, index=z.index, name='raw_ratio')


def select_scale_candidates(inference):
    """Predeclared research-screen, not final retention or phase selection.

    M15 RV QLIKE: at least one favourable principal track and no adverse
    principal track. Inconclusive on the other track is explicitly not replication.
    Structural candidate additionally needs its incremental contrast and own
    comparison against Local H15. No search over coefficients or covariates.
    """
    q = inference.loc[inference.task.eq('RV QLIKE') & inference.horizon.eq(15) & inference.block.eq(10)]
    def status(a, b):
        d = q.loc[q.candidate.eq(a) & q.benchmark.eq(b)]
        assert set(d.track)=={'canonical', 'extended'} and len(d)==2
        out = dict(zip(d.track, d.conclusion))
        return out, 'candidate' in out.values() and 'benchmark' not in out.values()
    rows = []
    for a in ('Continuous level', 'Continuous dynamics', 'Continuous measurements', 'Continuous + structure'):
        s, ok = status(a, 'Local H15')
        # Level/dynamics/measurements are the declared parsimonious nested fits.
        inc = True
        if a == 'Continuous + structure':
            t, inc = status(a, 'Continuous measurements')
        else:
            t = {'canonical':'not required','extended':'not required'}
        rows.append(dict(model=a, canonical=s['canonical'], extended=s['extended'],
                         incremental_canonical=t['canonical'], incremental_extended=t['extended'],
                         screen_pass=bool(ok and inc)))
    out = pd.DataFrame(rows)
    # Keep the structural comparison nested: if the base did not pass, do not
    # compare structure without that baseline. This is a conservative screen.
    if not out.loc[out.model.eq('Continuous measurements'), 'screen_pass'].item():
        out.loc[out.model.eq('Continuous + structure'), 'screen_pass'] = False
    return out

QUANTILES = np.array([.005, .05, .15, .5, .85, .95, .995])

def future_observations(x, h):
    """OHLC extrema of completed future candles, on availability clock."""
    return pd.DataFrame({'terminal': x.close.shift(-h),
        'upper': x.high.rolling(h, min_periods=h).max().shift(-h),
        'lower': x.low.rolling(h, min_periods=h).min().shift(-h)}, index=x.index)


def inherited_reference_scale(x, h, parameter):
    """Exact C / C-SC base and frozen conditional multiplier specification."""
    base = x[f'base_scale_{h}']
    naive = np.sqrt(h*x.close.diff().pow(2).rolling(20, min_periods=20).mean())
    if h == 1:
        mult = float(parameter['scale_correction'])
    elif h == 15:
        a, b, m, lo, hi = [float(parameter['conditional_'+k]) for k in ('alpha','beta','median_scale','clip_lower','clip_upper')]
        log_ratio = np.log(naive.where(naive.gt(0))) - np.log(m)
        mult = np.exp(.5*(a+b*log_ratio.clip(lo,hi)))
    else:
        raise ValueError('Only inherited M1/M15 references are defined')
    result = base*mult
    return result.where(np.isfinite(result) & result.gt(0) & naive.gt(0))


def student_terminal_scores(displacement, rms, nu):
    """Exact Student-t CRPS, negative log density and quantile diagnostics.

    RMS is the declared terminal dispersion parameter; it is not scipy's scale.
    No change to inherited shape or score-driven probability clipping.
    """
    y, rms = np.asarray(displacement, float), np.asarray(rms, float)
    assert nu>2 and np.isfinite(rms).all() and (rms>0).all()
    s = rms*np.sqrt((nu-2)/nu)
    z = y/s
    F = stats.t.cdf(z, nu)
    f = stats.t.pdf(z, nu)
    const = 2*np.sqrt(nu)/(nu-1)*np.exp(special.betaln(.5,nu-.5)-2*special.betaln(.5,nu/2))
    crps = s*(z*(2*F-1)+2*f*(nu+z*z)/(nu-1)-const)
    nll = -stats.t.logpdf(z, nu)+np.log(s)
    quantile = s[:, None]*stats.t.ppf(QUANTILES,nu)[None,:]
    e = y[:, None]-quantile
    pinball = np.maximum(QUANTILES*e, (QUANTILES-1)*e)
    assert np.isfinite(crps).all() and (crps>=-1e-10).all() and np.isfinite(nll).all()
    return dict(crps=crps, nll=nll, pit=F, pit_width=np.zeros(len(y)), pinball=pinball, below=e<=0, below_strict=e<0)


def boundary_scores(close, observed, bands, scale, nu, upper_sorted, lower_sorted):
    """Fixed marginal t terminal and inherited empirical inclusive reach kernel.

    The two separate marginals are NOT asserted to be one stochastic path law.
    At exact initial coincidence directional scores are undefined; zone scores remain.
    """
    c = np.asarray(close,float); b = np.asarray(bands,float); s = np.asarray(scale,float)
    term, high, low = (np.asarray(observed[k],float) for k in ('terminal','upper','lower'))
    assert (np.diff(b,axis=1)>=0).all() and (s>0).all()
    signed = (b-c[:,None])/s[:,None]
    up = signed>0; active = signed!=0
    d = np.abs(signed)
    p_term = stats.t.sf(d/np.sqrt((nu-2)/nu),nu)
    cdf = stats.t.cdf(signed/np.sqrt((nu-2)/nu),nu)
    p_reach = np.where(up,(len(upper_sorted)-np.searchsorted(upper_sorted,d,side='left'))/len(upper_sorted),
                       (len(lower_sorted)-np.searchsorted(lower_sorted,d,side='left'))/len(lower_sorted))
    y_term = np.where(up,term[:,None]>=b,term[:,None]<=b)
    y_reach = np.where(up,high[:,None]>=b,low[:,None]<=b)
    assert not (y_term[active] & ~y_reach[active]).any()
    zones = (term[:,None]>b).sum(axis=1)
    masses = np.diff(np.column_stack([np.zeros(len(b)),cdf,np.ones(len(b))]),axis=1)
    assert (masses>=-1e-12).all()
    np.testing.assert_allclose(masses.sum(axis=1),1,atol=1e-12,rtol=0)
    return dict(active=active, up=up, p_term=p_term, y_term=y_term, p_reach=p_reach, y_reach=y_reach,
                rps=np.square(cdf-(zones[:,None]<=np.arange(6))).mean(axis=1),
                zone_brier=.5*np.square(masses-(zones[:,None]==np.arange(7))).sum(axis=1))


def joint_path_statistics(x):
    """Exact inherited 15-candle OHLC support, in origin base_scale_1 units.

    All returned statistics share identical ordered path identities. Sorting
    is only a calculation for uniform probabilities, not a change to the law.
    The transient OHLC paths are not exported.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    ready = x.eligible_origin & x.base_scale_1.gt(0) & np.isfinite(x.base_scale_1)
    ready &= x.index+15*MINUTE<=x.index[-1]
    ix = x.index[ready]
    pos = np.flatnonzero(ready.to_numpy())
    if not len(pos):
        return ix, {h: np.empty((0,3)) for h in (1,15)}
    a = x[['open','high','low','close']].to_numpy(float)
    w = sliding_window_view(a,15,axis=0).swapaxes(1,2)
    assert (pos+15<len(x)).all()
    paths = (w[pos+1]-x.close.to_numpy()[pos,None,None])/x.base_scale_1.to_numpy()[pos,None,None]
    assert paths.shape==(len(pos),15,4) and np.isfinite(paths).all()
    assert (paths[:,:,1]>=paths[:,:,[0,3]].max(axis=2)-1e-12).all()
    assert (paths[:,:,2]<=paths[:,:,[0,3]].min(axis=2)+1e-12).all()
    out={h: np.column_stack([paths[:,h-1,3],paths[:,:h,1].max(axis=1),-paths[:,:h,2].min(axis=1)]) for h in (1,15)}
    for h,a in out.items():
        ob=future_observations(x,h).loc[ix]
        c=x.close.loc[ix]; s=x.base_scale_1.loc[ix]
        np.testing.assert_allclose(a,np.column_stack([(ob.terminal-c)/s,(ob.upper-c)/s,(c-ob.lower)/s]),rtol=1e-12,atol=1e-12)
    return ix,out


def prepare_empirical_terminal(sorted_values):
    """Precompute uniform empirical absolute-error and pair-distance terms."""
    a=np.asarray(sorted_values,float)
    assert len(a)>0 and np.isfinite(a).all() and (np.diff(a)>=0).all()
    n=len(a); prefix=np.r_[0.,np.cumsum(a)]
    pair_half=float(np.dot(2*np.arange(n,dtype=float)-n+1,a)/n**2)
    return a,prefix,pair_half


def empirical_terminal_scores(displacement, scale, prepared):
    """Uniform empirical CRPS in points and atom-aware quantile/PIT diagnostics.

    No continuous log density is claimed for a discrete empirical measure.
    CRPS uses sorted statistics, O(log n) per origin after one preparation.
    """
    y,s=np.asarray(displacement,float),np.asarray(scale,float)
    a,prefix,pair_half=prepared; n=len(a)
    z=y/s; assert (s>0).all() and np.isfinite(z).all()
    l=np.searchsorted(a,z,side='left'); r=np.searchsorted(a,z,side='right')
    abs_mean=(z*r-prefix[r]+prefix[-1]-prefix[r]-z*(n-r))/n
    crps=s*(abs_mean-pair_half)
    assert (crps>=-1e-9).all() and np.isfinite(crps).all()
    q=a[np.ceil(n*QUANTILES).astype(int)-1]*s[:,None]
    e=y[:,None]-q
    return dict(crps=crps,pinball=np.maximum(QUANTILES*e,(QUANTILES-1)*e),below=e<=0,
                below_strict=e<0,pit=(l+r)/(2*n),pit_width=(r-l)/n)


def joint_boundary_scores(close, observed, bands, scale, sorted_stats):
    """Marginals of one uniform common-scale OHLC path law, inclusive tails."""
    c=np.asarray(close,float); b=np.asarray(bands,float); s=np.asarray(scale,float)
    term,high,low=(np.asarray(observed[k],float) for k in ('terminal','upper','lower'))
    terminal,upper,lower=sorted_stats.T; n=len(terminal)
    assert n>0 and (np.diff(b,axis=1)>=0).all() and (s>0).all()
    signed=(b-c[:,None])/s[:,None]; up=signed>0; active=signed!=0; d=np.abs(signed)
    def tail(a): return (len(a)-np.searchsorted(a,d,side='left'))/len(a)
    p_term=np.where(up,tail(terminal),tail(-terminal[::-1]))
    p_reach=np.where(up,tail(upper),tail(lower))
    cdf=np.searchsorted(terminal,signed,side='right')/n
    y_term=np.where(up,term[:,None]>=b,term[:,None]<=b)
    y_reach=np.where(up,high[:,None]>=b,low[:,None]<=b)
    assert not (y_term[active]&~y_reach[active]).any()
    zones=(term[:,None]>b).sum(axis=1)
    masses=np.diff(np.column_stack([np.zeros(len(b)),cdf,np.ones(len(b))]),axis=1)
    assert (masses>=-1e-12).all()
    np.testing.assert_allclose(masses.sum(axis=1),1,atol=1e-12,rtol=0)
    return dict(active=active,up=up,p_term=p_term,y_term=y_term,p_reach=p_reach,y_reach=y_reach,
                rps=np.square(cdf-(zones[:,None]<=np.arange(6))).mean(axis=1),
                zone_brier=.5*np.square(masses-(zones[:,None]==np.arange(7))).sum(axis=1))


def joint_coherence(a, close, bands, previous=None):
    """Nested terminal/reach, distance and horizon comparisons per origin."""
    p,r,active=a['p_term'],a['p_reach'],a['active']
    d=np.abs(np.asarray(bands)-np.asarray(close)[:,None])
    same=(a['up'][:,:,None]==a['up'][:,None,:])&active[:,:,None]&active[:,None,:]
    farther=d[:,:,None]<d[:,None,:]
    violations={'nesting':(p-r)[active],
        'distance':(r[:,None,:]-r[:,:,None])[same&farther],
        'terminal_distance':(p[:,None,:]-p[:,:,None])[same&farther],
        'horizon':(previous-r)[active] if previous is not None else np.empty(0)}
    out={}
    for k,v in violations.items():
        out[k+'_comparisons']=len(v); out[k+'_violations']=int((v>1e-12).sum())
        out[k+'_max_violation']=float(max(0.,v.max())) if len(v) else 0.
        assert out[k+'_violations']==0
    return out


def _bootstrap_counts(n, replications, seed):
    """Same circular session draws as paired_intervals, stored as multiplicities."""
    rng=np.random.default_rng(seed)
    offsets=np.arange(replications,dtype=np.int64)[:,None]*n
    out={}
    for block in (1,5,10):
        starts=rng.integers(0,n,size=(replications,(n+block-1)//block))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(replications,-1)[:,:n]
        w=np.bincount((ix+offsets).ravel(),minlength=replications*n).reshape(replications,n).astype(float)
        assert (w.sum(axis=1)==n).all()
        out[block]=w
    return out


def paired_scale_intervals(scores, calendars, contrasts, *, replications=2000, seed=42, draws=None):
    """Vectorised equivalent of inherited paired session-block inference.

    Bootstrap an observation-weighted ratio of paired session loss differences.
    Use identical draws and simultaneous family construction, including zero
    contribution sessions. Multiplicity matrix products avoid per-pair gathers.
    The only difference from paired_intervals is summation order.
    """
    from threadpoolctl import threadpool_limits
    if draws is None: draws={}
    result=[]
    with threadpool_limits(limits=1,user_api='blas'):
        for (track,task,horizon),group in scores.groupby(['track','task','horizon'],sort=True):
            dates=pd.Index(calendars[track]); n=len(dates)
            assert dates.is_unique and dates.is_monotonic_increasing
            models={m:g.set_index('session_date').sort_index() for m,g in group.groupby('model',sort=False)}
            pairs=[(a,b) for a,b in contrasts if a in models and b in models]
            if not pairs: continue
            losses=[]; counts=[]; fixed=[]
            for a,b in pairs:
                aa,bb=models[a],models[b]
                assert aa.index.is_unique and aa.index.equals(bb.index) and aa.index.isin(dates).all()
                np.testing.assert_array_equal(aa.observations,bb.observations)
                np.testing.assert_array_equal(aa.nonoverlap_n,bb.nonoverlap_n)
                losses.append((aa.loss_sum-bb.loss_sum).reindex(dates,fill_value=0).to_numpy(float))
                counts.append(aa.observations.reindex(dates,fill_value=0).to_numpy(float))
                nn=aa.nonoverlap_n.sum()
                fixed.append((aa.nonoverlap_loss_sum-bb.nonoverlap_loss_sum).sum()/nn if nn else np.nan)
            loss=np.column_stack(losses); count=np.column_stack(counts)
            total=count.sum(axis=0); support=(count>0).sum(axis=0)
            point=np.divide(loss.sum(axis=0),total,out=np.full(len(pairs),np.nan),where=total>0)
            key=(n,replications,seed)
            if key not in draws: draws[key]=_bootstrap_counts(n,replications,seed)
            for block,w in draws[key].items():
                numerator=w@loss; denominator=w@count
                boot=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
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
                        calendar_sessions=n,contributing_sessions=int(support[j]),observations=int(total[j]),delta_loss=point[j],
                        nonoverlap_delta=fixed[j],bootstrap_se=se[j],lower=lo,upper=hi,conclusion=conclusion))
    return pd.DataFrame(result)


SESSION_SCORE_KEYS=['track','session_date','horizon','law','boundary_system','task','model']


def compact_session_scores(scores):
    """Store all/grid paired sums once; off-grid sums are the exact complement."""
    keys=SESSION_SCORE_KEYS
    a=scores.loc[scores.view.eq('All minutes'),keys+['observations','loss_sum']].set_index(keys)
    b=scores.loc[scores.view.eq('M15 grid'),keys+['observations','loss_sum']].set_index(keys)
    assert a.index.is_unique and b.index.is_unique and b.index.isin(a.index).all()
    out=a.join(b.rename(columns={'observations':'grid_observations','loss_sum':'grid_loss_sum'}),how='left').fillna(0).reset_index()
    out['grid_observations']=out.grid_observations.astype(int)
    assert out.grid_observations.le(out.observations).all()
    return out


def expand_session_scores(compact):
    """Recover all three declared clock views from session sufficient statistics."""
    assert not compact.duplicated(SESSION_SCORE_KEYS).any()
    a=compact[SESSION_SCORE_KEYS+['observations','loss_sum']].copy()
    g=compact[SESSION_SCORE_KEYS+['grid_observations','grid_loss_sum']].rename(columns={'grid_observations':'observations','grid_loss_sum':'loss_sum'})
    b=a.copy(); b[['observations','loss_sum']]=a[['observations','loss_sum']]-g[['observations','loss_sum']]
    a['nonoverlap_n']=np.where(a.horizon.eq(1),a.observations,g.observations)
    a['nonoverlap_loss_sum']=np.where(a.horizon.eq(1),a.loss_sum,g.loss_sum)
    g['nonoverlap_n']=g.observations; g['nonoverlap_loss_sum']=g.loss_sum
    b['nonoverlap_n']=np.where(b.horizon.eq(1),b.observations,0)
    b['nonoverlap_loss_sum']=np.where(b.horizon.eq(1),b.loss_sum,0.)
    out=pd.concat([a.assign(view='All minutes'),g.assign(view='M15 grid'),b.assign(view='Between grid')],ignore_index=True)
    assert out.observations.ge(0).all()
    return out.loc[out.observations.gt(0)].reset_index(drop=True)