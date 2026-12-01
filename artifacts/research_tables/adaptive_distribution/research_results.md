# Adaptive Conditional Distribution Research

## Chronological validation results

Complete eligible validation sessions: **123**.

The evaluation period is January-June 2026. The 2025 known-development sample supplies the initial estimation history. Subsequent estimation follows the predefined expanding policy.

### Predictive scoring

#### 1-minute horizon

| Model | Observations | CRPS | Mean pinball | Relative CRPS skill |
| --- | --- | --- | --- | --- |
| Rolling RMS Gaussian | 33,210 | 7.528155 | 2.180929 | +0.0000% |
| Seasonal EWMA Gaussian | 33,210 | 7.480740 | 2.139985 | +0.6298% |
| Student's t | 33,210 | 7.476070 | 2.137201 | +0.6919% |
| Empirical innovations | 33,210 | 7.476009 | 2.137228 | +0.6927% |
| Recalibrated Gaussian | 33,210 | 7.498567 | 2.145612 | +0.3930% |

Paired full-window CRPS contrasts with simultaneous 95% confidence intervals using ten-session moving blocks:

| Contrast | Mean improvement | Lower bound | Upper bound | Inference |
| --- | --- | --- | --- | --- |
| A vs Naive | +0.047415 | +0.034138 | +0.060693 | positive contrast |
| C vs Naive | +0.052085 | +0.039801 | +0.064370 | positive contrast |
| D vs Naive | +0.052146 | +0.039792 | +0.064500 | positive contrast |
| C vs A | +0.004670 | +0.001403 | +0.007937 | positive contrast |
| D vs A | +0.004731 | +0.001313 | +0.008149 | positive contrast |
| D vs C | +0.000061 | -0.002201 | +0.002324 | inconclusive |

#### 15-minute horizon

| Model | Observations | CRPS | Mean pinball | Relative CRPS skill |
| --- | --- | --- | --- | --- |
| Rolling RMS Gaussian | 31,488 | 28.398098 | 8.213479 | +0.0000% |
| Seasonal EWMA Gaussian | 31,488 | 28.272843 | 8.116350 | +0.4411% |
| Student's t | 31,488 | 28.240228 | 8.105678 | +0.5559% |
| Empirical innovations | 31,488 | 28.195400 | 8.087529 | +0.7138% |
| Recalibrated Gaussian | 31,488 | 28.363791 | 8.151176 | +0.1208% |

Paired full-window CRPS contrasts with simultaneous 95% confidence intervals using ten-session moving blocks:

| Contrast | Mean improvement | Lower bound | Upper bound | Inference |
| --- | --- | --- | --- | --- |
| A vs Naive | +0.125256 | +0.038544 | +0.211967 | positive contrast |
| C vs Naive | +0.157870 | +0.068172 | +0.247568 | positive contrast |
| D vs Naive | +0.202699 | +0.089512 | +0.315886 | positive contrast |
| C vs A | +0.032614 | +0.015201 | +0.050027 | positive contrast |
| D vs A | +0.077443 | +0.024496 | +0.130390 | positive contrast |
| D vs C | +0.044829 | -0.005362 | +0.095020 | inconclusive |

### Extreme-interval calibration

| Horizon | Model | Observed coverage | Lower exceedance | Upper exceedance |
| --- | --- | --- | --- | --- |
| 1m | Seasonal EWMA Gaussian | 97.772% | 1.210% | 1.018% |
| 1m | Recalibrated Gaussian | 98.350% | 0.894% | 0.756% |
| 1m | Student's t | 99.085% | 0.479% | 0.437% |
| 1m | Empirical innovations | 98.994% | 0.416% | 0.590% |
| 1m | Rolling RMS Gaussian | 97.275% | 1.463% | 1.262% |
| 15m | Seasonal EWMA Gaussian | 97.923% | 1.394% | 0.683% |
| 15m | Recalibrated Gaussian | 98.349% | 1.118% | 0.534% |
| 15m | Student's t | 99.101% | 0.610% | 0.289% |
| 15m | Empirical innovations | 99.025% | 0.438% | 0.537% |
| 15m | Rolling RMS Gaussian | 97.596% | 1.486% | 0.918% |

Nominal central coverage is 99%. Strict directional exceedances are reported individually. The full calibration tables additionally contain model-implied empirical masses, boundary ties and dependence-aware uncertainty intervals.

### Empirical support

| Horizon | Observations | Outside support | Rate | Affected sessions |
| --- | --- | --- | --- | --- |
| 1m | 33,210 | 0 | 0.0000% | 0 |
| 15m | 31,488 | 0 | 0.0000% | 0 |

The empirical predictive distribution has finite support. Outcomes beyond its estimated support remain possible in the market.

## Interpretation and limitations

The simpler Gaussian construction is an eligible candidate, not merely a reference benchmark. Additional distributional complexity requires evidence of incremental statistical value.

Score superiority, probability calibration, extreme-event support, conditional robustness, readiness and boundary geometry must be interpreted together. No automated winner is assigned by the export.

Descriptive occupancy boundaries represent recent local residual distributions rather than calibrated future-price probabilities.

The validation sample has not been reused for parameter optimisation. The retrospective holdout remains unexamined. No profitability, production performance or trading-edge conclusions are established.

## Candidate review and research conclusions

### 1 Development findings

The controlled development comparisons did not justify replacing the
latest completed close with a fitted conditional location.

Scaled matched-memory EWMA dispersion and intraday seasonal
normalisation were retained for validation. The original structural
half-life and direct horizon estimators were not promoted.

The equal-weight activity-clock experiment did not justify replacing
the seasonal fixed-memory estimator. This negative result is specific
to the construction tested and does not constitute a rejection of all
activity-dependent estimation methods.

The frozen candidate definitions, rather than development rankings
alone, determine the chronological comparison.

### 2 Chronological validation and candidate assessment

The January-June 2026 validation comprises 123 complete sessions,
33,210 matched one-minute forecast origins and 31,488 matched
fifteen-minute forecast origins.

The principal predictive scoring results are:

| Candidate | 1-minute CRPS | 15-minute CRPS |
|---|---:|---:|
| Naive | 7.528155 | 28.398098 |
| A | 7.480740 | 28.272843 |
| B | 7.498567 | 28.363791 |
| C | 7.476070 | 28.240228 |
| D | 7.476009 | 28.195400 |

Relative CRPS improvements against Naive are modest. Candidate A
improves CRPS by approximately 0.630% and 0.441%, C by 0.692%
and 0.556%, and D by 0.693% and 0.714%, respectively.

At both horizons, A, C and D outperform Naive, while C and D
outperform A, under the simultaneous full-window confidence
intervals for session-block lengths of 1, 5 and 10.

The incremental superiority of D over C remains inconclusive
at every tested block length. The principal 95% intervals for
D versus C are [-0.002201, 0.002324] and
[-0.005362, 0.095020] price points.

Candidate B worsens CRPS relative to A at both horizons despite
improving nominal extreme-interval coverage. Scale recalibration
alone is therefore not supported as a replacement for A.
The attribution contrasts are not simultaneous selection contrasts.

The evidence favours non-Gaussian distributional shape beyond
scale recalibration alone, without establishing equivalence
between C and D.

| Candidate | Research disposition |
|---|---|
| Naive | Retained as the transparent benchmark. |
| A | Incremental dispersion and seasonality evidence accepted; retained as the Gaussian comparator. |
| B | Retained as an attribution control only; not promoted. |
| C | Provisional research preference at both horizons under the frozen parsimony rule, subject to calibration restrictions and master approval. |
| D | Retained as a competing candidate; incremental superiority over C remains inconclusive. |

### 3 Temporal and conditional robustness

C and D outperform Naive in every monthly point estimate at
both horizons. However, both trail A in June at the one-minute
horizon. A trails Naive in January and April at fifteen minutes.

These are diagnostic point estimates rather than independent
significance claims. They do not justify retrospective monthly,
intraday or regime-dependent model switching.

The diagnostic ten-session intervals for C versus Naive at
fifteen minutes cross zero in the afternoon and cross-boundary
strata. D versus C is positive in the morning alone under
the pointwise diagnostic interval.

The direct fifteen-minute RMS construction loses to scaled Naive
by approximately 0.873 CRPS points, with a 95% improvement interval
of [-1.049, -0.624].

The original one-minute VWAP Gaussian has CRPS of approximately
52.161 compared with 7.528 for Naive on common forecast origins.

This is a comparison of predictive targets and does not constitute
evidence against VWAP as an independent structural reference.

### 4 Probability calibration and distributional limitations

The full-window observed coverage of nominal 99% central intervals
for C is 99.085% and 99.101% at the one-minute and fifteen-minute
horizons, respectively. The corresponding values for D are
98.994% and 99.025%.

Aggregate coverage conceals directional and conditional errors.

For C, the principal ten-session diagnostic does not reject
either strict tail or central mass at 70% at either horizon.
Non-rejection is not proof of adequate calibration.

At 90%, the upper strict exceedance and central mass are
incompatible with the model at both horizons. Observed central
coverage is approximately 90.361% and 90.990%.

At 99%, all three full-window events are not rejected at the
one-minute horizon. However, the fifteen-minute upper strict
exceedance rate is only approximately 0.289%, compared with
the nominal 0.5%, and its error interval excludes zero.

The fifteen-minute 99% central event is not rejected.

Conditional extreme-interval calibration also remains imperfect.
For C, incompatible 99% central mass occurs in the high-volatility
stratum at both horizons and the low-volatility stratum at one minute.

D exhibits incompatible one-minute upper extreme-tail mass relative
to its exact empirical model probability.

Consequently, no probability label is certified as reliably
calibrated across all conditions. In particular, the 90% labels
and the fifteen-minute 99% directional label for C must not be
promoted as fully calibrated probability statements.

The individual calibration diagnostics do not constitute
simultaneous tests across every reported stratum.

Improved extreme coverage also requires wider intervals.
Mean 99% widths at one minute are approximately 68.88, 84.12
and 82.44 price points for A, C and D, respectively.
At fifteen minutes the corresponding widths are approximately
266.67, 328.78 and 319.60.

The empirical candidate has no realised out-of-support observations
in this validation sample. Nevertheless, finite historical support
must not be interpreted as a physical bound on possible market
outcomes. No artificial continuous NLL or PIT is assigned to D.

Overlapping forward outcomes, finite historical support and
limited session counts constrain inference about rare events.
Session-block sensitivity analysis mitigates, but does not
eliminate, these limitations.

### 5 Independent descriptive occupancy

The independent EWMA residual construction is ready for
32,103 of 33,333 eligible current observations (96.31%).

Observed current occupancy for nominal residual masses of 70%,
90% and 99% is approximately 62.225%, 83.357% and 95.944%.

These are descriptive realised occupancy statistics rather than
calibration measurements for future-price probabilities.

On matched 90% origins, mean occupancy boundary movement is
approximately 3.73 and 3.79 price points per minute, compared
with 10.11 and 10.83 for C.

Corresponding mean widths are approximately 56.87 and 57.84
points for occupancy, compared with 43.96 and 169.56 for C.

The occupancy construction therefore offers a distinct, more
persistent local reference geometry. It is retained as an
independent descriptive research object rather than a substitute
predictive distribution or an established trading signal.

No arbitrary acceptance threshold for boundary geometry is imposed.

### 6 Research recommendation and remaining limitations

Candidate C is the provisional predictive research preference
under the frozen parsimony procedure. Candidate D remains
a credible alternative whose incremental benefit is inconclusive.

This recommendation is conditional on the calibration restrictions
described above and is submitted for master review.

It does not constitute production selection or authorisation
to integrate the research into the operational engine.

The original structural and operational VWAP baselines remain
unchanged. The pre-validation specification is preserved.
The retrospective holdout remains protected.

No parameters have been retrospectively refitted using
validation outcomes.

Boundary-interaction probabilities, prospective performance,
execution effects, trading profitability and production readiness
remain outside the established findings of this study.

## Reproducibility

The full numerical CSV tables, historical fitting provenance and research metadata accompany these results.

[Pre-validation research protocol](../phase3_frozen_specification.json)

