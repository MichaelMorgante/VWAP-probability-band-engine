"""Research-only origin, sampling-phase and emission dependence diagnostics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from .market_state_prospective import walk_state

MINUTE = pd.Timedelta(minutes=1)


def independent_variance_target(close, horizon):
    """Independent array calculation on a complete availability clock."""
    ix = close.index
    if (ix.tz is None or not ix.is_unique or not ix.is_monotonic_increasing
            or not (ix[1:] - ix[:-1] == MINUTE).all()):
        raise ValueError('Expected continuous completed-origin clock')
    c = close.to_numpy(float)
    if len(c) <= max(20, horizon) or not np.isfinite(c).all():
        raise ValueError('Insufficient or nonfinite close path')
    r2 = np.diff(c)**2
    past = np.full(len(c), np.nan)
    future = np.full(len(c), np.nan)
    past[20:] = sliding_window_view(r2, 20).mean(axis=1)
    future[:-horizon] = sliding_window_view(r2, horizon).mean(axis=1)
    log_past = np.full(len(c), np.nan)
    log_future = np.full(len(c), np.nan)
    np.log(past, out=log_past, where=past>0)
    np.log(future, out=log_future, where=future>0)
    return pd.DataFrame({'past_variance':past, 'future_variance':future,
                         'log_past':log_past, 'log_future':log_future,
                         'target':log_future-log_past}, index=ix)


def minute_phase(index, horizon):
    """Exact inherited phase definition in UTC; never positional slicing."""
    if index.tz is None or horizon < 1:
        raise ValueError('Timezone-aware clock and positive horizon required')
    t = index.tz_convert('UTC')
    return np.asarray((t.hour*60+t.minute) % horizon, dtype=int)


def capture_transition(sessions, horizon, models, *, min_sessions=40):
    """Capture predictions before scoring via the unchanged inherited fit.

    Targets are joined only after forecasts have been produced. The callback
    receives no realized target. Forecast-ready undefined outcomes are retained.
    """
    parts = []
    def sink(date, origins, predictions, latest_target, training_sessions, ntrain):
        if not latest_target < origins.min():
            raise AssertionError('Training target is not strictly historical')
        p = pd.DataFrame({f'pred::{m}':np.asarray(v).ravel().copy()
                          for m,v in predictions.items()}, index=origins)
        if not np.isfinite(p.to_numpy()).all():
            raise AssertionError('Nonfinite forecast')
        p['session_date'] = date
        p['last_training_target'] = latest_target
        p['training_sessions'] = training_sessions
        p['training_observations'] = ntrain
        parts.append(p)
    scores, readiness, _, _ = walk_state(sessions, task='log_variance_change',
        horizon=horizon, models=models, min_sessions=min_sessions, prediction_sink=sink)
    if not parts:
        raise ValueError('No ready forecasts')
    p = pd.concat(parts).sort_index()
    if not p.index.is_unique:
        raise AssertionError('Duplicate forecast origins')
    p['target'] = pd.concat([z['target'] for z in sessions.values()]).reindex(p.index)
    p['target_defined'] = np.isfinite(p.target)
    p['target_end'] = p.index+horizon*MINUTE
    p['phase'] = minute_phase(p.index,horizon)
    assert (p.last_training_target<p.index).all()
    for (_,phase), g in p.groupby(['session_date','phase']):
        assert (g.index[1:]-g.index[:-1]>=horizon*MINUTE).all()
    return p, scores, readiness


def losses_from_capture(p):
    """Only defined outcomes score; all forecast-ready rows remain in p."""
    q=p.loc[p.target_defined]
    cols=[c for c in p if c.startswith('pred::')]
    out=pd.DataFrame(index=q.index)
    for c in cols:
        out[c[6:]]=(q[c]-q.target)**2
    assert np.isfinite(out.to_numpy()).all()
    return out


def phase_pairs(p, contrasts, by):
    """Matched point estimates grouped by declared context; phases not replicates."""
    l=losses_from_capture(p)
    q=p.loc[l.index]
    records=[]
    for a,b in contrasts:
        w=q[list(dict.fromkeys(['session_date',*by]))].copy()
        w['candidate_loss']=l[a]
        w['benchmark_loss']=l[b]
        w['delta']=l[a]-l[b]
        w['target']=q.target
        w['log_past']=q.log_past if 'log_past' in q else np.nan
        w['log_future']=q.log_future if 'log_future' in q else np.nan
        g=w.groupby(by,sort=True,observed=True,dropna=False)
        t=g.agg(observations=('delta','size'),sessions=('session_date','nunique'),
                candidate_loss_sum=('candidate_loss','sum'),benchmark_loss_sum=('benchmark_loss','sum'),
                delta_sum=('delta','sum'),mean_target=('target','mean'),
                mean_log_past=('log_past','mean'),mean_log_future=('log_future','mean')).reset_index()
        t['delta_loss']=t.delta_sum/t.observations
        t['candidate']=a; t['benchmark']=b
        records.append(t)
    return pd.concat(records,ignore_index=True)


def phase_bootstrap_input(p, horizon, candidate, benchmark):
    """Re-use paired_intervals with a simultaneous family over all phases."""
    l=losses_from_capture(p)
    q=p.loc[l.index]
    parts=[]; contrasts=[]
    for phase in range(horizon):
        label=f'phase {phase:02d}'
        a,b=f'{label} candidate',f'{label} benchmark'
        contrasts.append((a,b))
        mask=q.phase.eq(phase)
        for model,col in ((a,candidate),(b,benchmark)):
            g=pd.DataFrame({'session_date':q.loc[mask,'session_date'], 'loss':l.loc[mask,col]})
            s=g.groupby('session_date',as_index=False).agg(observations=('loss','size'),loss_sum=('loss','sum'))
            s['model']=model
            s['nonoverlap_n']=s.observations
            s['nonoverlap_loss_sum']=s.loss_sum
            parts.append(s)
    return pd.concat(parts,ignore_index=True),contrasts


def standardize_phase_context(context):
    """Compare phases at identical all-origin bucket weights on common buckets."""
    phases=sorted(context.phase.unique())
    counts=context.pivot(index='phase',columns='time_bucket',values='observations').reindex(phases)
    delta=context.pivot(index='phase',columns='time_bucket',values='delta_loss').reindex(phases)
    common=counts.notna().all(axis=0)&counts.gt(0).all(axis=0)
    if not common.any():
        raise ValueError('No common intraday composition support')
    c=counts.loc[:,common]; d=delta.loc[:,common]
    weights=c.sum(axis=0)/c.to_numpy().sum()
    standardized=d.mul(weights,axis=1).sum(axis=1)
    observed=(d*c).sum(axis=1)/c.sum(axis=1)
    return pd.DataFrame({'phase':phases,'common_bucket_count':int(common.sum()),
                         'all_buckets_count':len(common),'common_observations':c.sum(axis=1).to_numpy(),
                         'all_observations':counts.sum(axis=1).to_numpy(),
                         'common_all_origin_delta':float((d*c).to_numpy().sum()/c.to_numpy().sum()),
                         'observed_common_delta':observed.to_numpy(),
                         'standardized_delta':standardized.to_numpy(),
                         'composition_component':(observed-standardized).to_numpy()})

def emission_probes(frame, features, cadence):
    """Predeclared measurement probes only, not a fitted emission specification.

    At grid time t, the single block uses the L completed increments ending
    at t; the adjacent-block log change uses two such blocks. Sampling a
    recursive feature does not discard its earlier history.
    """
    if cadence not in (5,15,30):
        raise ValueError('Only predeclared cadences are supported')
    if not frame.index.equals(features.index):
        raise ValueError('Feature/observation clock mismatch')
    ix=frame.index
    if ix.tz is None or not ix.is_unique or not (ix[1:]-ix[:-1]==MINUTE).all():
        raise ValueError('Continuous availability clock required')
    r2=frame.close.diff().pow(2)
    profile=frame.seasonal_variance.where(frame.seasonal_variance.gt(0))
    scaled=r2/profile
    block=scaled.rolling(cadence,min_periods=cadence).mean()
    level=frame.seasonal_level.where(frame.seasonal_level.gt(0))
    positive=(block.gt(0)&level.notna())
    log_block=np.log((block/level).where(positive))
    out=pd.DataFrame({'recursive_level':features.volatility_log_level,
                      'recursive_ratio':features.volatility_log_ratio,
                      'block_level':log_block,
                      'block_change':log_block-log_block.shift(cadence),
                      'block_zero':block.eq(0).where(block.notna()),
                      'block_defined':block.notna(),
                      'structural_expansion':features.structural_change_20,
                      'relative_width':np.log(features.structural_scale_ratio.where(features.structural_scale_ratio.gt(0))),
                      'reference_weight':np.log(features.reference_weight.where(features.reference_weight.gt(0))),
                      'activity':features.activity_log_ratio,
                      'surprise':features.surprise_1},index=ix)
    out=out.replace([np.inf,-np.inf],np.nan)
    return out.loc[(minute_phase(ix,cadence)==0)&frame.eligible_origin].copy()


def exact_lag_correlation(series, lag_minutes):
    """Within-session clock lag, including gaps in readiness."""
    a=series.to_numpy(float)
    b=series.reindex(series.index-lag_minutes*MINUTE).to_numpy(float)
    ok=np.isfinite(a)&np.isfinite(b)
    a,b=a[ok],b[ok]
    corr=np.corrcoef(a,b)[0,1] if len(a)>2 and a.std()>0 and b.std()>0 else np.nan
    return int(ok.sum()),float(corr)


def contiguous_support(series, cadence):
    """No artificial transition across an unavailable scheduled observation."""
    ix=series.index[series.notna()]
    if not len(ix): return 0,0,0
    starts=np.r_[True, (ix[1:]-ix[:-1])!=cadence*MINUTE]
    lengths=np.diff(np.r_[np.flatnonzero(starts),len(ix)])
    return int(len(ix)-len(lengths)),int(len(lengths)),int(lengths.max())