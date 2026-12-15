import numpy as np
import pandas as pd
from src.market_state_prospective import (simplex,RidgeMoments,direction_run,walk_state,
    paired_intervals,partition_codes,cell_predictions)


def test_simplex_and_ridge():
    p=simplex(np.array([[-1,2,.1],[.2,.3,.5],[2,2,2]]))
    np.testing.assert_allclose(p,[[0,1,0],[.2,.3,.5],[1/3]*3])
    x=np.arange(60.).reshape(30,2); y=3*x[:,[0]]-2
    a=RidgeMoments(2,1); b=RidgeMoments(2,1)
    a.update(x,y); b.update(x[:10],y[:10]); b.update(x[10:],y[10:])
    np.testing.assert_allclose(a.predict(x),b.predict(x),atol=1e-10)


def test_walk_forward_and_fallback():
    sessions={}
    for i,date in enumerate(pd.date_range('2025-01-02',periods=8)):
        ix=pd.date_range(date+pd.Timedelta(hours=14),periods=25,freq='min',tz='UTC')
        z=pd.DataFrame({'eligible':True,'eff':np.linspace(.1,.9,25),'vol_level':np.sin(np.arange(25)),
                        'target':np.tile([-1.,0.,1.,1.,-1.],5),'cat':'A'},index=ix)
        z.loc[ix[-1],'target']=np.nan; sessions[date.strftime('%Y-%m-%d')]=z
    models={'Ridge':['eff','vol_level']}
    a=walk_state(sessions,task='response',horizon=1,models=models,category_models={'Legacy':'cat'},deterministic=True,min_sessions=2)
    assert a[0].session_date.nunique()==6
    assert a[0].groupby('session_date').observations.nunique().eq(1).all()
    changed={k:v.copy() for k,v in sessions.items()}; last=list(changed)[-1]
    changed[last]['target']=-changed[last]['target']
    b=walk_state(changed,task='response',horizon=1,models=models,category_models={'Legacy':'cat'},deterministic=True,min_sessions=2)
    pd.testing.assert_frame_equal(a[0].loc[a[0].session_date.ne(last)],b[0].loc[b[0].session_date.ne(last)])
    # Predicted probability sums on the changed current session are unchanged.
    for m in a[2].model.unique():
        aa=a[2].loc[a[2].session_date.eq(last)&a[2].model.eq(m)].probability_sum.to_numpy()
        bb=b[2].loc[b[2].session_date.eq(last)&b[2].model.eq(m)].probability_sum.to_numpy()
        np.testing.assert_allclose(aa,bb)
    assert a[0].loc[a[0].model.eq('Observable cells'),'fallback_n'].eq(24).all()
    s=a[0].assign(track='canonical',task='response',horizon=1)
    out=paired_intervals(s,{'canonical':list(sessions)},[('Ridge','Historical mean')],replications=50)
    assert len(out)==3 and out.conclusion.eq('inconclusive support').all()


def test_direction_duration():
    np.testing.assert_allclose(direction_run(pd.Series([np.nan,1,1,0,-1,-1,1])),[np.nan,1,2,0,1,2,1],equal_nan=True)