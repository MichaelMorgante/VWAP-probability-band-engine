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

## Reproducibility

The full numerical CSV tables, historical fitting provenance and research metadata accompany these results.

[Pre-validation research protocol](../phase3_frozen_specification.json)

