"""Research-only capture of the pinned historical runner; no engine changes."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import research_runner
from src.adaptive_distribution import build_session_state
from src.adaptive_trend_health import _classify_trend_health, _classify_spread_state, _classify_orange_pressure
from src.config import CONFIG

MINUTE = pd.Timedelta(minutes=1)
SOLID = ("solid_3-", "solid_2-", "solid_1-", "solid_1+", "solid_2+", "solid_3+")
OCC = ("occupancy_q_005", "occupancy_q_050", "occupancy_q_150", "occupancy_q_850", "occupancy_q_950", "occupancy_q_995")
LEVELS = (.005, .05, .15, .85, .95, .995)


def corrected_zero_health(health):
    """Isolate only valid zero-current decay. Keep earlier precedence."""
    h = health
    if (h["avg_trend_shift"] > 0 and h["current_shift"] == 0
            and h["trend_direction"] in ("UP", "DOWN")
            and h["trend_state"] != "NO_TREND"
            and not h["trend_state"].startswith("BUILDING")
            and not (h["compression_state"] == "STRONG_COMPRESSION"
                     and h["shift_class"] in ("WEAK_SHIFT", "MINIMUM_SHIFT"))):
        return f'DECAYING_{h["trend_direction"]}_TREND'
    return h["trend_health"]


def capture_structural(candles, anchor):
    """One inherited runner call; intercept only the returned state for observation.

    The patch is temporary, single-threaded, and restores the runner even on
    exceptions. No mock call log, state mutation or modified trading inputs.
    """
    config = deepcopy(CONFIG)
    assert config["reference_type"] == "VWAP"
    assert config["ewma_halflife"] == 15
    assert config["adaptive_shift_current_window"] == 1
    assert config["adaptive_orange_pressure_window"] == 10
    original = research_runner.update_engine_state
    captured = []

    def observe(state, bar, *args, **kwargs):
        result = original(state, bar, *args, **kwargs)
        h = result.adaptive_trend_health
        row = result._ath_history[-1]
        spread3 = sum(bool(x["up_spreading"]) for x in result._ath_history[-3:]) if h["trend_direction"] in ("UP", "DOWN") else 0
        corrected_spread = _classify_spread_state(spread3)
        spread_health = _classify_trend_health(
            h["trend_direction"], h["trend_state"], h["shift_class"],
            h["compression_state"], corrected_spread, h["shift_ratio"])
        captured.append({
            **{f"ath_{k}": value for k, value in h.items()},
            "ath_direction": h["trend_direction"],
            "up_lane": bool(row["up_lane"]), "down_lane": bool(row["down_lane"]),
            "instant_up_shift": row["instant_up_shift"], "instant_down_shift": row["instant_down_shift"],
            "legacy_up_orange": bool(row["up_orange_touch"]),
            "legacy_down_orange": bool(row["down_orange_touch"]),
            "up_spreading": bool(row["up_spreading"]), "down_spreading": bool(row["down_spreading"]),
            "underlying_variance": float(result._ewma_var),
            "cumulative_weight": float(result._cum_v),
            "legacy_trend_bin": result.context["trend_bin"],
            "legacy_volume_bin": result.context["volume_bin"],
            "legacy_time_bin": result.context["time_bin"],
            "legacy_z_velocity_bin": result.context["z_velocity_bin"],
            "zero_only_health": corrected_zero_health(h),
            "spread_only_state": corrected_spread,
            "spread_only_health": spread_health,
            "spread_only_count": spread3,
        })
        return result

    with patch.object(research_runner, "update_engine_state", new=observe):
        snapshots = research_runner.run_historical_session(candles, config, anchor_utc=anchor)
    assert research_runner.update_engine_state is original
    index = pd.DatetimeIndex(snapshots["available_at_utc"], name="origin_time")
    assert index.equals(pd.DatetimeIndex(candles.index + MINUTE, name="origin_time"))
    assert len(captured) == len(index)
    keep = ["close", "reference", "sigma", "z_score", "session_bar_count", *SOLID]
    result = snapshots[keep].set_axis(index).join(pd.DataFrame(captured, index=index))
    for key in ("open", "high", "low", "tick_volume"):
        result[key] = candles[key].to_numpy()
    # Independent parity against the already established vectorised geometry.
    weights = np.maximum(candles["tick_volume"].to_numpy(float), 1.)
    typical = candles[["high", "low", "close"]].sum(axis=1).to_numpy()/3
    a = candles.index.get_loc(anchor)
    v = np.empty(len(weights))
    for start, stop in ((0, a), (a, len(weights))):
        if start < stop:
            w = weights[start:stop]
            v[start:stop] = np.cumsum(w*typical[start:stop])/np.cumsum(w)
    q = pd.Series((candles["close"].to_numpy()-v)**2).ewm(halflife=15, adjust=False).mean().to_numpy()
    d = np.maximum(np.sqrt(q), 1e-10)
    vector_bands = v[:, None] + d[:, None]*np.array([-3,-2,-1,1,2,3])
    np.testing.assert_allclose(result["reference"], v, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result["sigma"], d, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result[list(SOLID)], vector_bands, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result["underlying_variance"], q, atol=1e-7, rtol=1e-10)
    parity = {"reference_max_error": float(np.max(np.abs(result["reference"].to_numpy()-v))),
              "sigma_max_error": float(np.max(np.abs(result["sigma"].to_numpy()-d))),
              "band_max_error": float(np.max(np.abs(result[list(SOLID)].to_numpy()-vector_bands))),
              "variance_max_error": float(np.max(np.abs(result["underlying_variance"].to_numpy()-q)))}
    assert a > 0, "A warmed reference anchor requires pre-anchor observations"
    lam = np.exp2(-1/15)
    expected_anchor_q = lam*result["underlying_variance"].iloc[a-1] + (1-lam)*(result["close"].iloc[a]-result["reference"].iloc[a])**2
    np.testing.assert_allclose(result["underlying_variance"].iloc[a], expected_anchor_q, atol=1e-7, rtol=1e-10)
    parity["anchor_warmed_variance_error"] = abs(float(result["underlying_variance"].iloc[a]-expected_anchor_q))
    result = result.iloc[a:].copy()
    result["reference_weight"] = np.maximum(result["tick_volume"],1)/result["cumulative_weight"]
    # Orange touch of previously visible geometry; the anchor has no prior
    # same-anchor snapshot. Full 10-bar comparable support is required.
    for side, observed, band, op in (("up", "high", "solid_2+", "ge"), ("down", "low", "solid_2-", "le")):
        b = result[band].shift()
        hit = getattr(result[observed],op)(b).astype(float).where(b.notna())
        result[f"prior_{side}_orange"] = hit
        result[f"prior_{side}_orange_count"] = hit.rolling(10).sum()
    count = result["prior_up_orange_count"].where(result["ath_direction"].eq("UP"), result["prior_down_orange_count"])
    count = count.where(result["ath_direction"].isin(["UP","DOWN"]))
    result["orange_only_count"] = count
    result["orange_only_pressure"] = count.map(lambda n: _classify_orange_pressure(int(n)) if pd.notna(n) else None)
    return result, parity


def add_independent_state(frame, profile, seasonal_level, activity, lookback=20):
    """Reuse inherited occupancy and seasonal dispersion on the full anchor clock."""
    prices = frame["close"].copy()
    prices.index = prices.index - MINUTE
    state = build_session_state(prices, profile, horizons=(1,15), lookback=lookback)
    assert state.index.equals(frame.index)
    out = frame.join(state[["base_scale_1", "base_scale_15", "normalised_rms"]])
    residual = state["residual"].rolling(lookback, min_periods=lookback)
    for level, col in zip(LEVELS, OCC):
        out[col] = state["reference"] + residual.quantile(level, interpolation="linear")
    out["occupancy_median"] = state["reference"] + residual.quantile(.5, interpolation="linear")
    out["occupancy_reference"] = state["reference"]
    # Empirical right-inclusive position in the descriptive residual sample;
    # not the exact inverse of its linearly interpolated displayed quantiles.
    errors = state["residual"].to_numpy(float)
    offset = (state["close"]-state["reference"]).to_numpy(float)
    rank = np.full(len(out), np.nan)
    for i in range(lookback-1,len(out)):
        hist = errors[i-lookback+1:i+1]
        if np.isfinite(hist).all() and np.isfinite(offset[i]):
            rank[i] = np.mean(hist <= offset[i])
    out["occupancy_position"] = rank
    out["seasonal_variance"] = np.nan if profile is None else profile.reindex(prices.index).to_numpy(float)
    out["seasonal_level"] = seasonal_level
    out["activity_expectation"] = activity
    ready = out[list(OCC)].notna().all(axis=1)
    assert (np.diff(out.loc[ready,list(OCC)].to_numpy(), axis=1)>=0).all()
    return out