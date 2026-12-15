import pandas as pd
from src.market_state_response import isolated_correction


def test_combined_correction():
    x=pd.DataFrame({'ath_trend_health':['old','old','NO_TREND'],'zero_only_health':['decay','old','NO_TREND'],
        'spread_only_health':['expanded','expanded','NO_TREND'],'ath_spread_state':['a','a','a'],'spread_only_state':['b','b','a'],
        'ath_direction':['UP','UP','NONE'],'ath_orange_pressure':['old','old','none'],'orange_only_pressure':[None,'prior',None]})
    out=isolated_correction(x)
    assert out.health_C.tolist()==['decay','expanded','NO_TREND']
    assert pd.isna(out.ATH_C.iloc[0]) and out.orange_C.iloc[2]=='none'