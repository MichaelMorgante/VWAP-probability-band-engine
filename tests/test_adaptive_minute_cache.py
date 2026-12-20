import unittest
from datetime import date
from unittest.mock import patch
import pandas as pd
from src.adaptive_clock import SessionClock,BidBar
from src.adaptive_seasonality import SeasonalProfile
from src.adaptive_terminal_state import MinutePredictiveState,build_session_state

class MinuteCacheTests(unittest.TestCase):
    def test_shared_descriptive_prefix_and_cache_invalidation(self):
        d=date(2025,7,9); clock=SessionClock(d); t=clock.context_ms
        profile=SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(1.,)*26,(1.,)*20)
        m=MinutePredictiveState(clock,profile)
        for i in range(120):
            price=100+i*.05+(i%3)*.1
            b=BidBar(t+i*60000,price,price,price,price,1)
            m.update(b,as_of_ms=b.completion_ms)
        with patch("src.adaptive_terminal_state.build_session_state",wraps=build_session_state) as f:
            a=m.state(b.completion_ms)
            v=m.state(b.completion_ms)
            self.assertEqual(f.call_count,1)
            pd.testing.assert_frame_equal(a,v)
            old=build_session_state(pd.Series(m.post,index=m.seasonal.index[:len(m.post)]),
                                    None,horizons=(1,),lookback=20)
            pd.testing.assert_frame_equal(a[["reference","residual"]],old[["reference","residual"]])
            a.iloc[-1,a.columns.get_loc("close")]=-1
            self.assertEqual(m.state(b.completion_ms).close.iloc[-1],b.close)
            b=BidBar(b.completion_ms,120,120,120,120,1)
            m.update(b,as_of_ms=b.completion_ms)
            self.assertEqual(m.state(b.completion_ms).close.iloc[-1],120)
            self.assertEqual(f.call_count,2)

if __name__=="__main__":
    unittest.main()