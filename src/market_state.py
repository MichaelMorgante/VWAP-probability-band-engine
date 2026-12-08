"""Causal intraday market-state measurements and observable forward targets."""
from __future__ import annotations

import numpy as np
import pandas as pd

MINUTE = pd.Timedelta(minutes=1)
MEMORIES = (5, 20, 60)
HORIZONS = (1, 15, 30)
STRUCTURAL = ("solid_3-", "solid_2-", "solid_1-", "solid_1+", "solid_2+", "solid_3+")
OCCUPANCY = ("occupancy_q_005", "occupancy_q_050", "occupancy_q_150",
             "occupancy_q_850", "occupancy_q_950", "occupancy_q_995")
LEVELS = (.005, .05, .15, .85, .95, .995)
MULTIPLIERS = np.array([-3, -2, -1, 1, 2, 3])


def check_clock(index):
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or not len(index) or index.hasnans or index.has_duplicates
            or not index.is_monotonic_increasing
            or not index.equals(index.floor("min"))
            or not (index[1:] - index[:-1] == MINUTE).all()):
        raise ValueError("Expected a continuous, timezone-aware minute clock")
    if index.tz_convert("America/New_York").normalize().nunique() != 1:
        raise ValueError("A state calculation must not cross session dates")


def positive_ratio(a, b):
    """Missing/nonpositive denominator is unavailable, not a zero signal."""
    return a / b.where(np.isfinite(b) & b.gt(0))


def state_features(frame):
    """Post-anchor, full-session frame indexed by candle availability.

    Required fields: close, reference, sigma, base_scale_1, seasonal_variance,
    seasonal_level, tick_volume, activity_expectation, ath_direction, up_lane,
    down_lane, reference_weight. Profiles are predetermined from prior sessions.
    No forward outcomes are used. All windows are strictly within the frame.
    """
    check_clock(frame.index)
    c, v, d = (frame[k].astype(float) for k in ("close", "reference", "sigma"))
    s = frame["base_scale_1"].astype(float)
    r = c.diff()
    f = pd.DataFrame(index=frame.index)
    f["increment"] = r
    f["stationary_20"] = r.abs().rolling(20).sum().eq(0).where(r.abs().rolling(20).count().eq(20))
    for L in MEMORIES:
        travel = r.abs().rolling(L).sum()
        net = r.rolling(L).sum()
        f[f"efficiency_{L}"] = positive_ratio(net, travel)
        f[f"intensity_{L}"] = np.sqrt(r.pow(2).rolling(L).mean())
    e = f["efficiency_20"]
    direction = np.sign(e)
    f["direction"] = direction
    f["strength_20"] = positive_ratio(c.diff(20).abs(), np.sqrt(20) * s)
    f["translation_points_20"] = v.diff(20)
    f["translation_20"] = positive_ratio(v.diff(20), 20 * s)
    f["structural_change_20"] = np.log(positive_ratio(d, d.shift(20)).where(d.gt(0)))
    f["structural_z"] = positive_ratio(c - v, d)
    f["structural_scale_ratio"] = positive_ratio(d, s)
    f["occupancy_position"] = frame["occupancy_position"]
    f["abs_z_change_5"] = f["structural_z"].abs().diff(5)
    f["translation_points_1"] = v.diff()
    f["dispersion_points_1"] = d.diff()
    f["translation_1"] = positive_ratio(v.diff(), s.shift())
    f["dispersion_1"] = positive_ratio(d.diff(), s.shift())
    f["surprise_1"] = positive_ratio(r.abs(), s.shift())
    signs = np.sign(r)
    nonzero = signs.ne(0) & signs.notna()
    npos = signs.eq(1).rolling(20).sum()
    nneg = signs.eq(-1).rolling(20).sum()
    f["aligned_sign_fraction"] = positive_ratio(npos.where(direction.eq(1), nneg), npos+nneg).where(direction.abs().eq(1))
    product = (signs * signs.shift()).where(nonzero & nonzero.shift(fill_value=False))
    # 20 increments contain 19 adjacent pairs, not 20.
    f["sign_dependence_20"] = product.rolling(19, min_periods=1).mean().where(r.rolling(20).count().eq(20))
    f["sign_pair_count_20"] = product.rolling(19, min_periods=1).count().where(r.rolling(20).count().eq(20))
    f["efficiency_change_aligned_5"] = (direction * e.diff(5)).where(direction.abs().eq(1))
    peak = c.rolling(21).max()  # 20 increments, 21 closes
    trough = c.rolling(21).min()
    pullback = (peak - c).where(direction.eq(1), c - trough)
    f["pullback_20"] = positive_ratio(pullback, s).where(direction.abs().eq(1))
    f["activity_log_ratio"] = np.log(positive_ratio(frame["tick_volume"], frame["activity_expectation"]).where(frame["tick_volume"].gt(0)))
    f["reference_weight"] = frame["reference_weight"]
    f["anchor_age_minutes"] = np.arange(len(frame), dtype=int)  # elapsed since first post-anchor completion
    u2 = positive_ratio(r.pow(2), frame["seasonal_variance"])
    # Start at first available squared increment. Both use 30 valid increments
    # as the initial common readiness gate; 60-increment support is diagnostic.
    count = u2.notna().cumsum()
    f["volatility_memory_count"] = count.where(u2.notna())
    for H in (5, 30):
        f[f"q_{H}"] = u2.ewm(halflife=H, adjust=False, min_periods=30).mean().where(u2.notna())
    f["volatility_log_ratio"] = np.log(positive_ratio(f["q_5"], f["q_30"]).where(f["q_5"].gt(0)))
    f["volatility_log_level"] = np.log(positive_ratio(f["q_30"], frame["seasonal_level"]).where(f["q_30"].gt(0)))
    f["slow_seed_weight"] = np.exp2(-(count-1)/30).where(count.ge(30) & u2.notna())
    f["ath_direction"] = frame["ath_direction"]
    age, run, interruption = [], [], []
    last, a, j, ku, kd = "NONE", 0, 0, 0, 0
    for side, up, down in zip(frame["ath_direction"], frame["up_lane"], frame["down_lane"]):
        ku = ku+1 if up else 0
        kd = kd+1 if down else 0
        k = 0
        if side not in ("UP", "DOWN"):
            a = j = 0
        else:
            if side != last:
                a = j = 0
            a += 1
            lane = up if side == "UP" else down
            k = ku if side == "UP" else kd
            j = 0 if lane else j+1
        age.append(a); run.append(k); interruption.append(j)
        last = side
    f["ath_active_age"] = age  # since declared activation, not pre-confirmation onset
    f["ath_clean_run"] = run
    f["ath_interruption"] = interruption
    f.replace([np.inf, -np.inf], np.nan, inplace=True)
    return f


def forward_targets(frame, features):
    """Separate future-only observations; origin at completed candle t."""
    check_clock(frame.index)
    if not frame.index.equals(features.index):
        raise ValueError("Feature and target clocks differ")
    c = frame["close"].astype(float)
    r = c.diff()
    d = features["direction"]
    y = pd.DataFrame(index=frame.index)
    for h in HORIZONS:
        suffix = f"_{h}"
        net = c.shift(-h) - c
        rv = r.pow(2).rolling(h).sum().shift(-h)
        travel = r.abs().rolling(h).sum().shift(-h)
        y["return"+suffix] = net
        y["terminal_sign"+suffix] = np.sign(net)
        if h in (1, 15):
            y["normalised_return"+suffix] = positive_ratio(net, frame[f"base_scale_{h}"])
        y["rv"+suffix] = rv
        y["mean_variance"+suffix] = rv/h
        y["stationary"+suffix] = travel.eq(0).where(travel.notna())
        y["directional_response"+suffix] = np.sign(d*net).where(d.abs().eq(1))
        if h != 1:
            y["efficiency"+suffix] = positive_ratio(net, travel)
            y["efficiency_change"+suffix] = y["efficiency"+suffix] - features["efficiency_20"]
            past_variance = features["intensity_20"].pow(2)
            y["log_variance_change"+suffix] = np.log(positive_ratio(rv/h, past_variance).where(rv.gt(0)))
        assert y["return"+suffix].tail(h).isna().all()
    y.replace([np.inf, -np.inf], np.nan, inplace=True)
    return y

def decompose_boundaries(frame):
    """Geometry at completed origins; first post-anchor shift unavailable."""
    check_clock(frame.index)
    v, d = frame["reference"], frame["sigma"]
    a = pd.DataFrame(index=frame.index)
    a["delta_v"] = v.diff()
    a["delta_d"] = d.diff()
    for k, col in zip(MULTIPLIERS, STRUCTURAL):
        a[f"delta_{col}"] = frame[col].diff()
        a[f"error_{col}"] = a[f"delta_{col}"] - (a["delta_v"] + k*a["delta_d"])
    a["width_error"] = (frame[STRUCTURAL[-1]]-frame[STRUCTURAL[0]]).diff() - 6*a["delta_d"]
    a["outward_up"] = a["delta_v"] + 3*a["delta_d"]
    a["outward_down"] = -a["delta_v"] + 3*a["delta_d"]
    a["both_outward"] = ((a["outward_up"] > 0) & (a["outward_down"] > 0)).where(a["delta_v"].notna())
    # Each independent descriptive pair has its own midpoint and half-width.
    for k in (1, 2, 3):
        lo, hi = frame[OCCUPANCY[3-k]], frame[OCCUPANCY[2+k]]
        m, w = (hi+lo)/2, (hi-lo)/2
        a[f"occ_mid_{k}"] = m
        a[f"occ_halfwidth_{k}"] = w
        a[f"occ_translation_{k}"] = m.diff()
        a[f"occ_widening_{k}"] = w.diff()
        a[f"occ_upper_error_{k}"] = hi.diff() - m.diff() - w.diff()
        a[f"occ_lower_error_{k}"] = lo.diff() - m.diff() + w.diff()
        if "occupancy_median" in frame:
            a[f"occ_asymmetry_{k}"] = m - frame["occupancy_median"]
    return a