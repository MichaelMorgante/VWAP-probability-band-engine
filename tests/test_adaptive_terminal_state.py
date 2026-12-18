import unittest
from datetime import date
from pathlib import Path

from src.adaptive_clock import BidBar, PreviousQuoteGrid, Quote, SessionClock
from src.adaptive_features import NativeReturns
from src.adaptive_seasonality import SeasonalProfile
from src.adaptive_terminal_state import (
    FINE_ARCHIVE, MinutePredictiveState, bid_origin_features,
    load_fine_releases, fine_variances,
)


class TerminalStateTests(unittest.TestCase):
    def test_independent_fine_and_path_readiness(self):
        d=date(2025,7,9); c=SessionClock(d); start=c.context_ms
        p=SeasonalProfile(d,date(2025,7,8),100,"fixture",(1.,)*26,(5.,)*26,(1.,)*20)
        minute=MinutePredictiveState(c,p)
        g=PreviousQuoteGrid(c,step_s=5,strict_before=True)
        h=NativeReturns(c,step_s=5,age_limit_s=5,native_price="bid",strict_before=True)
        for i in range(1441):
            t=start+5000*i
            h.update(g.publish(t))
            if i and i%12==0:
                close=100+(i-1)*.1
                minute.update(BidBar(t-60000,close,close,close,close,1),as_of_ms=t)
            if i<1440:
                price=100+i*.1
                g.observe(Quote(t,i,price,price+1))
        origin=start+7200000
        features=bid_origin_features(minute,h,origin,closed_origin_group=())
        self.assertTrue(features.path_ready and features.fine_ready)
        hit=Quote(origin,1440,features.native_bid+100,features.native_bid+101)
        conflict=bid_origin_features(minute,h,origin,closed_origin_group=(hit,))
        self.assertTrue(conflict.fine_ready)
        self.assertFalse(conflict.path_ready)
        releases=load_fine_releases(Path(FINE_ARCHIVE))
        result={x.model:x for x in fine_variances(conflict,releases)}
        self.assertTrue(all(x.variance>0 for x in result.values()))
        self.assertEqual(result["Fine direct"].release.df,result["C-SC"].release.df)
        self.assertEqual(result["Fine direct"].target,"bid_terminal_second_moment")
        self.assertEqual(result["RV fine"].target,"future_bid_5s_realized_variation")
        self.assertEqual(result["Fine direct"].release.effective.month,7)


if __name__=="__main__":
    unittest.main()