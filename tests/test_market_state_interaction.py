import numpy as np
import pandas as pd
from src.market_state_interaction import (H, EVENT_STATES, risk_components,
    hazard_from_components, weighted_response, weighted_event)


def test_risk_sets_exact_and_censoring():
    d=pd.DataFrame({'followup_minutes':[15,15,1,0], 'event_step':[1,2,0,0],
                    'event_cause':['recross','equality','none','none']})
    c=risk_components(d,np.ones((4,1)))
    np.testing.assert_array_equal(c[0,0,:3],[2,1,0])
    np.testing.assert_array_equal(c[0,1,:3],[0,0,1])
    law,m=hazard_from_components(np.ones((1,1)),c)
    np.testing.assert_allclose(law[0,0,:3],[2/3,1/3,0])
    np.testing.assert_allclose(law[0,-1,:3],[0,1/3,2/3])
    assert (m[0,2:]==0).all()
    # Right censoring with remaining survival is NOT extrapolated.
    c=risk_components(d.iloc[2:3],np.ones((1,1)))
    law,_=hazard_from_components(np.ones((1,1)),c)
    assert law[0,0,0]==1 and np.isnan(law[0,1:]).all()


def test_weighted_counts_before_hazard():
    d=pd.DataFrame({'followup_minutes':[15,15,15], 'event_step':[1,2,0],
                    'event_cause':['contacted','neighbour','none']})
    w=np.array([[.2,.5],[.3,.1],[.5,.4]])
    a=np.array([[.25,.75]])
    law,m=hazard_from_components(a,risk_components(d,w))
    p=(w@a[0])
    np.testing.assert_allclose(law[0,0,[0,3]],[1-p[0],p[0]])
    np.testing.assert_allclose(law[0,-1,[0,3,4]],[p[2],p[0],p[1]])
    np.testing.assert_allclose(np.r_[law[0,-1,0],m[0].ravel()].sum(),1)


def test_level_response_and_fallback():
    d=pd.DataFrame({'session_date':[f'{i:03}' for i in range(60)],
        'volatility_log_level':np.arange(60.),'terminal_state':np.r_[np.full(30,-1),np.ones(30)]})
    q=pd.DataFrame({'volatility_log_level':[0.,59.,np.nan]})
    base,p,fb,_=weighted_response(d,q)
    assert p[0,0]>base[0,0]>p[1,0] and p[0,1]==p[1,1]==0
    assert fb.tolist()==[False,False,True]
    np.testing.assert_array_equal(p[2],base[2])
    assert np.isnan(weighted_response(d.iloc[:39],q)[0]).all()


def test_event_fallback_and_support():
    d=pd.DataFrame({'session_date':[f'{i:03}' for i in range(60)],
        'volatility_log_level':np.arange(60.),'followup_minutes':15,
        'event_step':np.r_[np.ones(30,int),np.zeros(30,int)],
        'event_cause':np.r_[np.repeat('recross',30),np.repeat('none',30)]})
    q=pd.DataFrame({'volatility_log_level':[0.,59.,np.nan]})
    b,bm,p,m,fb,_=weighted_event(d,q)
    assert p[0,0,1]>b[0,0,1]>p[1,0,1]
    np.testing.assert_array_equal(p[2],b[2]); np.testing.assert_array_equal(m[2],bm[2])
    assert fb.tolist()==[False,False,True]