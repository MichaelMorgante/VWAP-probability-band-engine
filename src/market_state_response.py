"""Research-only structural-memory and local return-volatility sensitivities."""
import numpy as np
import pandas as pd

HALFLIVES=(5,15,30)


def shadow_sigmas(pre, post):
    """Fixed original reference, alternative displacement RMS memories.

    pre is pre-anchor OHLC/tick volume indexed by candle opening clock;
    post is pinned post-anchor reconstruction indexed by availability.
    Warm sensitivities use actual pre-anchor residuals, not the H15 seed.
    """
    w=pre['tick_volume'].clip(lower=1)
    typical=pre[['high','low','close']].mean(axis=1)
    v=(w*typical).cumsum()/w.cumsum()
    residual_pre=(pre['close']-v).pow(2).to_numpy()
    residual_post=(post['close']-post['reference']).pow(2).to_numpy()
    values=pd.Series(np.r_[residual_pre,residual_post])
    assert len(pre)>0 and np.isfinite(values).all()
    out=pd.DataFrame(index=post.index)
    for h in HALFLIVES:
        q=values.ewm(halflife=h,adjust=False).mean().iloc[len(pre):].to_numpy()
        reset=pd.Series(residual_post).ewm(halflife=h,adjust=False).mean().to_numpy()
        out[f'warm_{h}']=np.maximum(np.sqrt(q),1e-10)
        out[f'reset_{h}']=np.maximum(np.sqrt(reset),1e-10)
        if h==15:
            np.testing.assert_allclose(q,post['underlying_variance'],atol=1e-7,rtol=1e-10)
            np.testing.assert_allclose(out[f'warm_{h}'],post['sigma'],atol=1e-8,rtol=0)
    return out


def local_variances(x):
    """Common 30-increment warm-up; squared seasonally adjusted returns."""
    s=x['seasonal_variance'].where(x['seasonal_variance'].gt(0))
    u2=x['close'].diff().pow(2)/s
    return pd.DataFrame({f'q_{h}':u2.ewm(halflife=h,adjust=False,min_periods=30).mean().where(u2.notna())
                         for h in HALFLIVES},index=x.index)


def variance_forecasts(x, q, horizon):
    # This is a known prior-session seasonal clock, not future realised prices.
    clock=sum(x['seasonal_variance'].shift(-j) for j in range(1,horizon+1))
    p=pd.DataFrame({f'Local H{h}':q[f'q_{h}']*clock for h in HALFLIVES},index=x.index)
    p['Seasonal historical']=x['seasonal_level']*clock
    if horizon in (1,15): p['Inherited base scale']=x[f'base_scale_{horizon}'].pow(2)
    return p.where(p.gt(0)&np.isfinite(p))


def synthetic_responses(seed=42):
    """Expected squared-input steps, impulse, stationary noise; no price forecasts."""
    rng=np.random.default_rng(seed)
    # All conditions start from an exact declared initial variance of 1.
    n=90; k=np.arange(1,n+1)
    scenarios={'step up':np.full(n,4.),'step down':np.full(n,.25),
               'impulse':np.r_[16.,np.ones(n-1)]}
    rows=[]; metrics=[]
    noise=rng.standard_normal((2000,600))**2
    for h in HALFLIVES:
        lam=np.exp2(-1/h)
        for name,inputs in scenarios.items():
            q=pd.Series(np.r_[1.,inputs]).ewm(halflife=h,adjust=False).mean().to_numpy()[1:]
            if name!='impulse':
                exact=inputs[0]+(1-inputs[0])*lam**k
                np.testing.assert_allclose(q,exact,atol=1e-12,rtol=0)
                half=int(np.flatnonzero(np.abs(q-inputs[0])<=abs(1-inputs[0])*.5+1e-12)[0]+1)
                assert half==h
                metrics.append(dict(half_life=h,scenario=name,half_error_minutes=half,peak_variance=float(q.max())))
            else:
                np.testing.assert_allclose(q,1+(1-lam)*15*lam**(k-1),atol=1e-12,rtol=0)
                metrics.append(dict(half_life=h,scenario=name,half_error_minutes=h,peak_variance=float(q.max())))
            rows.extend(dict(half_life=h,scenario=name,minute=int(t),variance=float(v)) for t,v in zip(k,q))
        q=np.ones(len(noise))
        for inp in noise.T: q=lam*q+(1-lam)*inp
        metrics.append(dict(half_life=h,scenario='stationary noise',empirical_variance=float(q.var(ddof=1)),
                            theoretical_variance=2*(1-lam)/(1+lam)))
    # Drift-dominated vs alternating paths: same return RMS, distinct
    # displacement RMS. Equal volume, typical=close; shadow geometry only.
    for name,inc in {'constant drift':np.ones(180),'alternating':np.tile([1.,-1.],90),
                     'alternating step down':np.r_[np.tile([3.,-3.],45),np.tile([.5,-.5],45)]}.items():
        price=100+np.cumsum(inc); v=np.cumsum(price)/np.arange(1,len(price)+1)
        for h in HALFLIVES:
            d=pd.Series((price-v)**2).ewm(halflife=h,adjust=False).mean().pow(.5)
            r=pd.Series(inc**2).ewm(halflife=h,adjust=False).mean().pow(.5)
            rows.extend(dict(half_life=h,scenario=name,minute=i+1,variance=np.nan,
                             displacement_rms=float(a),return_rms=float(b)) for i,(a,b) in enumerate(zip(d,r)))
    return pd.DataFrame(rows),pd.DataFrame(metrics)

def isolated_correction(frame):
    """Combine the three already approved *output* corrections, not new rules."""
    out=pd.DataFrame(index=frame.index)
    out['health_L']=frame['ath_trend_health']
    zero=frame['zero_only_health'].ne(out['health_L'])
    # Zero decay precedes healthy-expanding classification; other precedence
    # (NO_TREND, BUILDING, strong compression) was preserved in Block A.
    out['health_C']=frame['spread_only_health'].where(~zero,frame['zero_only_health'])
    out['spread_L']=frame['ath_spread_state']; out['spread_C']=frame['spread_only_state']
    active=frame['ath_direction'].isin(['UP','DOWN'])
    out['orange_L']=frame['ath_orange_pressure']
    out['orange_C']=frame['orange_only_pressure'].where(active,out['orange_L'])
    # Missing prior same-anchor geometry is not silently replaced by zero.
    for suffix in ('L','C'):
        cols=[f'{k}_{suffix}' for k in ('health','spread','orange')]
        ready=out[cols].notna().all(axis=1)
        labels = out[cols].astype("string").fillna("")

        out[f"ATH_{suffix}"] = (
            labels[cols[0]] + "|" +
            labels[cols[1]] + "|" +
            labels[cols[2]]
        ).where(ready)
    return out