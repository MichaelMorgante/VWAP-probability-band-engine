import numpy as np
import pandas as pd
from src.market_state_response import synthetic_responses,shadow_sigmas,local_variances,variance_forecasts


def test_responses_and_shadow_parity():
    rows,metrics=synthetic_responses()
    assert len(rows)>0 and set(metrics.half_life)=={5,15,30}
    ix=pd.date_range('2025-01-03 13:00',periods=120,freq='min',tz='UTC')
    p=100+np.sin(np.arange(120)/3)+np.arange(120)*.1
    all_=pd.DataFrame({'close':p,'high':p+.5,'low':p-.5,'tick_volume':1.},index=ix)
    pre=all_.iloc[:40]; post=all_.iloc[40:].copy(); post.index+=pd.Timedelta(minutes=1)
    v1=pre.close.expanding().mean(); post['reference']=post.close.expanding().mean()
    u=np.r_[(pre.close-v1)**2,(post.close-post.reference)**2]
    post['underlying_variance']=pd.Series(u).ewm(halflife=15,adjust=False).mean().iloc[40:].to_numpy()
    post['sigma']=post.underlying_variance.pow(.5).clip(lower=1e-10)
    a=shadow_sigmas(pre,post)
    b=shadow_sigmas(pre,post.iloc[:35]); pd.testing.assert_frame_equal(a.iloc[:35],b)
    post['seasonal_variance']=1.; post['seasonal_level']=2.; post['base_scale_1']=3.; post['base_scale_15']=5.
    q=local_variances(post); f=variance_forecasts(post,q,15)
    assert f.iloc[-15:].drop(columns='Inherited base scale').isna().all().all()
    np.testing.assert_allclose(f['Local H5'].dropna(),(q.q_5*15).iloc[:-15].dropna())