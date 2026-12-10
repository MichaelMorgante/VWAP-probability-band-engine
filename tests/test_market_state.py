import unittest
import numpy as np
import pandas as pd
from src.market_state import state_features, forward_targets, positive_ratio, check_clock


def fixture(close):
    close = np.asarray(close, dtype=float)
    n = len(close)
    index = pd.date_range("2025-02-03 14:01", periods=n, freq="min", tz="UTC", name="origin_time")
    c = pd.Series(close, index=index)
    ref = c.expanding().mean()
    sigma = np.sqrt((c-ref).pow(2).ewm(halflife=15, adjust=False).mean()).clip(lower=1e-10)
    frame = pd.DataFrame({"close": c, "reference": ref, "sigma": sigma,
        "base_scale_1": 2., "base_scale_15": 2*np.sqrt(15), "seasonal_variance": 1.,
        "seasonal_level": 4., "tick_volume": 100., "activity_expectation": 50.,
        "ath_direction": "NONE", "up_lane": False, "down_lane": False,
        "reference_weight": 1/np.arange(1,n+1), "occupancy_position": .5}, index=index)
    return frame


class MarketStateTests(unittest.TestCase):
    def test_directional_and_stationary(self):
        for d in (-1, 1):
            x = fixture(20000+d*np.arange(100)*2)
            f = state_features(x)
            self.assertTrue(f["efficiency_20"].iloc[:20].isna().all())
            self.assertTrue(f["efficiency_20"].iloc[20:].eq(d).all())
            np.testing.assert_allclose(f["intensity_20"].iloc[20:], 2.)
            self.assertEqual(f["aligned_sign_fraction"].iloc[-1],1.)
            self.assertEqual(f["sign_dependence_20"].iloc[-1],1.)
            self.assertEqual(f["pullback_20"].iloc[-1],0.)
            self.assertTrue(f["q_30"].iloc[:30].isna().all())
            np.testing.assert_allclose(f["q_30"].iloc[30:],4.)
            np.testing.assert_allclose(f["volatility_log_ratio"].iloc[30:],0.)
            np.testing.assert_allclose(f["volatility_log_level"].iloc[30:],0.)
        x = fixture(np.full(100,20000.))
        f = state_features(x)
        self.assertTrue(f["efficiency_20"].isna().all())
        self.assertTrue(f["stationary_20"].iloc[20:].all())
        self.assertTrue(f["volatility_log_ratio"].isna().all())
        self.assertTrue(f["aligned_sign_fraction"].isna().all())

    def test_prefix_and_tail_perturbation(self):
        rng = np.random.default_rng(42)
        x = fixture(20000+np.cumsum(rng.normal(size=120)))
        expected = state_features(x)
        cut = 80
        pd.testing.assert_frame_equal(expected.iloc[:cut],state_features(x.iloc[:cut]))
        changed = x.copy()
        changed.iloc[cut:,changed.columns.get_loc("close")] += 500
        changed.iloc[cut:,changed.columns.get_loc("tick_volume")] *= 2
        pd.testing.assert_frame_equal(expected.iloc[:cut],state_features(changed).iloc[:cut])
        # Changing future prices changes future labels, not current features.
        y = forward_targets(x,expected)
        yp = forward_targets(changed,state_features(changed))
        self.assertNotEqual(y["return_15"].iloc[cut-1],yp["return_15"].iloc[cut-1])

    def test_forward_alignment(self):
        x = fixture(20000+np.arange(100)**1.2)
        f = state_features(x)
        y = forward_targets(x,f)
        for h in (1,15,30):
            i = 40
            path = x["close"].iloc[i:i+h+1].to_numpy()
            r = np.diff(path)
            self.assertAlmostEqual(y[f"return_{h}"].iloc[i],path[-1]-path[0])
            self.assertAlmostEqual(y[f"rv_{h}"].iloc[i],np.sum(r*r),places=7)
            self.assertTrue(y[f"return_{h}"].iloc[-h:].isna().all())
            self.assertTrue(y[f"rv_{h}"].iloc[-h:].isna().all())
        self.assertEqual(y["efficiency_15"].iloc[40],1.)

    def test_missing_profiles_and_clock(self):
        x = fixture(np.arange(100)+20000.)
        x[["base_scale_1","base_scale_15","seasonal_variance","seasonal_level","activity_expectation"]] = np.nan
        f = state_features(x)
        self.assertTrue(f["translation_20"].isna().all())
        self.assertTrue(f["volatility_log_ratio"].isna().all())
        self.assertTrue(f["activity_log_ratio"].isna().all())
        self.assertTrue(f["efficiency_20"].iloc[20:].eq(1).all())
        with self.assertRaises(ValueError):
            state_features(x.drop(x.index[30]))

    def test_actual_age_and_clean_run(self):
        x = fixture(np.arange(100)+20000.)
        x.loc[x.index[2:5],"up_lane"] = True
        x.loc[x.index[4:8],"ath_direction"] = "UP"
        x.loc[x.index[6:8],"up_lane"] = True
        f = state_features(x)
        self.assertEqual(f["ath_clean_run"].iloc[4],3)
        self.assertEqual(f["ath_active_age"].iloc[4],1)
        self.assertEqual(f["ath_interruption"].iloc[5],1)
        self.assertEqual(f["ath_active_age"].iloc[7],4)
        self.assertEqual(f["ath_clean_run"].iloc[7],2)
        self.assertEqual(f["ath_active_age"].iloc[8],0)