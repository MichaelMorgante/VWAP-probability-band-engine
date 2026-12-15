import unittest
import numpy as np
import pandas as pd
from src.adaptive_trend_health import _classify_trend_health, _classify_spread_state
from src.market_state_reconstruction import capture_structural, add_independent_state, corrected_zero_health, SOLID, OCC


def candles_fixture():
    # Includes 90 pre-anchor candles; the post-anchor movement is directional
    # with varying tick weights and a nonzero pre-anchor RMS.
    idx = pd.date_range("2025-02-03 12:30", periods=210, freq="min", tz="UTC")
    x = 20000 + 1.8*np.arange(len(idx)) + 2*np.sin(np.arange(len(idx))/7)
    return pd.DataFrame({"datetime": idx, "open": x-.15, "high": x+.7,
                         "low": x-.8, "close": x, "tick_volume": 20+np.arange(len(idx))%11}, index=idx)


class ReconstructionTests(unittest.TestCase):
    def test_isolated_zero_fix(self):
        h = dict(trend_direction="UP", trend_state="CONFIRMED_UP_TREND",
                 shift_class="VERY_STRONG_SHIFT", compression_state="NONE",
                 spread_state="NOT_EXPANDING", shift_ratio=0., avg_trend_shift=12., current_shift=0.)
        h["trend_health"] = _classify_trend_health(h["trend_direction"],h["trend_state"],h["shift_class"],h["compression_state"],h["spread_state"],h["shift_ratio"])
        self.assertEqual(h["trend_health"],"VERY_STRONG_UP_TREND")
        self.assertEqual(corrected_zero_health(h),"DECAYING_UP_TREND")
        self.assertEqual(corrected_zero_health({**h,"avg_trend_shift":0.}),h["trend_health"])
        self.assertEqual(corrected_zero_health({**h,"trend_state":"BUILDING_UP_TREND"}),h["trend_health"])
        self.assertEqual(_classify_spread_state(1),"MIXED_EXPANSION")
        self.assertEqual(_classify_spread_state(2),"EXPANDING")
        self.assertEqual(_classify_spread_state(3),"STRONG_EXPANSION")

    def test_anchor_mirror_and_prior_touch(self):
        x = candles_fixture()
        anchor = x.index[90]
        a, parity = capture_structural(x,anchor)
        self.assertEqual(a.index[0],anchor+pd.Timedelta(minutes=1))
        self.assertEqual(a["session_bar_count"].iloc[0],1)
        self.assertEqual(a["ath_direction"].iloc[0],"NONE")
        self.assertGreater(a["underlying_variance"].iloc[0],0.)
        self.assertTrue(a["ath_spread_count"].le(1).all())
        self.assertTrue(a["spread_only_count"].le(3).all())
        self.assertTrue(a["prior_up_orange"].iloc[:1].isna().all())
        self.assertTrue(a["prior_up_orange_count"].iloc[:10].isna().all())
        np.testing.assert_array_equal(a["prior_up_orange"].iloc[1:].to_numpy(),(a["high"].iloc[1:].to_numpy()>=a["solid_2+"].iloc[:-1].to_numpy()).astype(float))
        reflected=x.copy()
        for c in ("open","close"):
            reflected[c]=40000-x[c]
        reflected["high"]=40000-x["low"]
        reflected["low"]=40000-x["high"]
        b,_=capture_structural(reflected,anchor)
        np.testing.assert_allclose(a["reference"]+b["reference"],40000.,atol=1e-8,rtol=0)
        np.testing.assert_allclose(a["sigma"],b["sigma"],atol=1e-8,rtol=0)
        np.testing.assert_allclose(a[list(SOLID)].to_numpy()+b[list(SOLID)[::-1]].to_numpy(),40000.,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(a["ath_direction"].map({"UP":"DOWN","DOWN":"UP","NONE":"NONE"}),b["ath_direction"])

    def test_occupancy_independent_of_seasonal_profile(self):
        x=candles_fixture()
        a,_=capture_structural(x,x.index[90])
        p=pd.Series(1.,index=a.index-pd.Timedelta(minutes=1))
        u=add_independent_state(a,None,np.nan,np.nan)
        v=add_independent_state(a,p,1.,50.)
        pd.testing.assert_frame_equal(u[list(OCC)],v[list(OCC)])
        self.assertTrue(u["base_scale_1"].isna().all())
        self.assertTrue(v["base_scale_1"].notna().any())
        self.assertTrue(u[list(OCC)].notna().all(axis=1).any())
        self.assertTrue(v["occupancy_position"].dropna().between(0,1).all())
        prefix=add_independent_state(a.iloc[:80],p,1.,50.)
        pd.testing.assert_frame_equal(prefix[list(OCC)],v[list(OCC)].iloc[:80])
        # The supplied seasonal clock must extend through the forecast horizon
        # for predictive scales to agree at the final prefix boundary.
        np.testing.assert_allclose(prefix["base_scale_1"],v["base_scale_1"].iloc[:80],equal_nan=True)
        np.testing.assert_allclose(prefix["base_scale_15"],v["base_scale_15"].iloc[:80],equal_nan=True)