"""Research-only continuous variance adjustments and fixed-shape probability scores."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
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