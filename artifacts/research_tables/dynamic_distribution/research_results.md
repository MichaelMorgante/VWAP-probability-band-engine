# Dynamic Conditional Distribution Research

US100.cash M1 | 2025 development | January-June 2026 chronological evaluation

This report consolidates the documented research findings and accompanies the complete numerical tables and publication figures.

## Chronological predictive performance

| Model | 1-minute CRPS | 15-minute CRPS |
|---|---:|---:|
| Naive | 7.528155 | 28.398098 |
| A | 7.480740 | 28.272843 |
| B | 7.498567 | 28.363791 |
| C | 7.476070 | 28.240228 |
| D | 7.476009 | 28.195400 |
| E | 7.476343 | 28.196811 |
| C-SC | 7.470998 | 28.202450 |
| M | 7.479946 | 28.246269 |
| Q | 7.475816 | 28.205102 |
| H | 7.476098 | 28.198845 |
| W | 7.475777 | 28.197609 |

Lower CRPS indicates better predictive accuracy. Comparisons are interpreted separately by horizon.

## Innovation distribution diagnostics

### 4.8 Empirical findings and implications

The reconstructed development sample comprises 97,836
historically corrected innovations across 186 complete sessions.

Historical scale correction substantially improves marginal
second-moment normalisation at both forecast horizons.

The corrected second moments are approximately 0.9854 and
0.9504 for the one-minute and fifteen-minute horizons,
respectively.

Neither corrected mean nor second moment differs from its
reference target under the principal simultaneous bootstrap
confidence intervals.

#### Distributional departures from Gaussianity

Both forecast horizons exhibit fewer exceedances at the
Gaussian 90% reference boundaries and more exceedances at
the Gaussian 99% reference boundaries than nominally expected.

The observed extreme exceedance probabilities are approximately
1.713% and 1.596%, compared with the Gaussian reference of 1%.

These contrasts remain statistically supported across session
block lengths of one, five and ten.

The marginal distributions consequently exhibit evidence
consistent with heavier extreme tails and greater central
concentration relative to the Gaussian reference.

#### Directional asymmetry

Negative empirical skewness is observed at both horizons,
with a larger magnitude at the fifteen-minute horizon.

At the Gaussian 99% reference boundaries, the fifteen-minute
sample contains 556 lower exceedances and 204 upper exceedances.

Directional imbalance at the Gaussian 90% reference threshold
is statistically supported across all considered block lengths.

These findings motivate the investigation of asymmetric
innovation distributions. They do not independently establish
the superiority of a particular asymmetric parametric family.

#### Conditional dispersion stability

Despite satisfactory pooled second-moment normalisation,
the one-minute innovations exhibit substantial dispersion
differences across forecast-time volatility conditions.

The observed second moments in the low, medium and high
volatility groups are approximately 1.1210, 0.9598 and 0.8753.

The high-minus-low second-moment contrast is approximately
-0.2457, with a principal simultaneous 95% confidence interval
of [-0.3353, -0.1561].

This contrast remains statistically supported across all
considered session block lengths.

Conditional scale misspecification must therefore be considered
before attributing volatility-dependent distributional variation
to changes in innovation shape.

The corresponding fifteen-minute conditional contrasts
remain inconclusive.

#### Temporal distributional variation

Trailing-session and monthly diagnostics reveal substantial
descriptive variation in distributional moments, particularly
at the fifteen-minute horizon.

However, the tested calendar-period contrasts do not provide
conclusive evidence of persistent distributional changes.

These contrasts do not directly test parameter instability
or changes in higher moments.

Consequently, descriptive variation motivates adaptive
parameter estimation experiments but does not establish
the necessity of dynamic distribution-family selection.

#### Serial dependence

The strong dependence between adjacent fifteen-minute
innovations declines substantially once forecast outcomes
no longer overlap.

Signed and magnitude correlations are comparatively small
at non-overlapping lags.

Extreme Gaussian reference exceedances remain elevated
across all fifteen non-overlapping sampling offsets.

These findings reduce the likelihood that the observed
marginal tail behaviour is solely an artifact of a particular
overlapping outcome sampling convention.

Small measured correlations do not establish statistical
independence.

#### Implications for subsequent experiments

The evidence supports retaining non-Gaussian predictive
distributions as principal research candidates.

Subsequent experiments should distinguish:

1. Conditional scale correction from distributional shape.
2. Fixed-family estimation from dynamic parameter adaptation.
3. Symmetric from asymmetric innovation distributions.
4. Expanding estimation from shorter-memory and regularised
   estimation policies.
5. Parameter adaptation from distribution-family selection.
6. Individual distributions from predictive combinations.

Additional complexity must be evaluated through proper
predictive scoring and chronological calibration rather than
marginal goodness of fit alone.

The diagnostic results remain exploratory development evidence.

No chronological validation or protected holdout observations
have been accessed in this investigation.

## Adaptive parameter estimation

### 5.6 Empirical findings and implications

The controlled experiment evaluates ten predictive constructions
across 978,360 forecasts derived from matched development origins.

#### Conditional scale correction

The volatility-conditional scale construction achieves the lowest
one-minute mean CRPS among the evaluated candidates.

Its mean CRPS is approximately 5.672138, compared with 5.675450
for the reference expanding Student's t distribution.

The paired improvement is approximately 0.003312 index points,
with a simultaneous 95% confidence interval of
[0.000753, 0.005870] under the principal ten-session bootstrap.

The improvement remains statistically supported across all three
considered session-block lengths.

The conditional construction also produces lower mean negative
log-likelihood, pinball loss and central interval scores at the
one-minute horizon.

The low- and high-volatility innovation second moments change
from approximately 1.1210 and 0.8753 under the reference model
to 0.9759 and 0.9764 under conditional scale correction.

The medium-volatility second moment deteriorates modestly.

The estimated volatility coefficient remains negative throughout
all 186 one-minute estimation sessions.

These findings support retaining conditional scale correction as
a validation candidate. The absolute predictive-score improvement
remains small, and practical significance requires further
evaluation.

#### Historical estimation memory

The rolling forty-session scale correction provides a small
but statistically supported one-minute CRPS improvement.

In contrast, none of the shorter-memory or exponentially weighted
Student's t shape estimators demonstrates statistically supported
predictive improvement at either forecast horizon.

Shorter estimation memories produce greater variability in
degrees-of-freedom estimates without corresponding improvements
in proper predictive scoring.

All fitted Student's t degrees of freedom exceed four during
the evaluated period.

The expanding shape estimator is consequently retained as the
principal distributional parameter estimation policy for
subsequent controlled comparisons.

#### Fifteen-minute predictive performance

The empirical distribution achieves the lowest mean
fifteen-minute CRPS.

However, its improvement relative to the reference Student's t
construction remains statistically inconclusive.

None of the alternative scale or shape estimation policies
demonstrates statistically supported fifteen-minute CRPS
improvement.

The empirical predictive distribution produces four outcomes
outside its historical support at the one-minute horizon and
twenty-four at the fifteen-minute horizon.

This finite-support limitation motivates consideration of
predictive combinations containing continuous distributional
components.

#### Implications for distribution selection

The results support separating fast conditional scale adaptation
from slower distributional shape estimation.

Subsequent experiments retain the established Gaussian,
Student's t and empirical distributions while investigating
asymmetric constructions and predictive combinations.

Additional estimation-memory configurations are not promoted
without evidence of incremental predictive value.

All reported findings remain exploratory development evidence.

Chronological validation is required before selecting a final
predictive distribution or promoting any additional complexity.

## Asymmetric distributions and mixtures

### 6.4 Empirical findings and implications

The distribution-family experiment evaluates 489,180
predictive observations across five matched constructions.

The Gaussian, symmetric Student's t and empirical reference
scores are successfully reproduced using the generalised
distribution implementation.

#### Asymmetric innovation distributions

The two-piece Student's t distribution achieves mean CRPS
values of approximately 5.674110 and 21.862462 at the
one-minute and fifteen-minute horizons, respectively.

Relative to the symmetric Student's t benchmark, the
one-minute CRPS improvement is approximately 0.001339
index points.

The principal simultaneous 95% confidence interval is
[0.000222, 0.002457].

The improvement remains statistically supported across
all considered session-block lengths.

The corresponding fifteen-minute improvement is
approximately 0.017833 index points, but its simultaneous
confidence interval includes zero.

The estimated asymmetry parameter remains below unity
throughout all evaluated sessions at both horizons.

Median parameter estimates are approximately 0.9380 and
0.8802 for the one-minute and fifteen-minute horizons.

No asymmetry estimate reaches the imposed parameter bounds.

These findings are consistent with the directional
asymmetry identified in the preceding innovation diagnostics.

#### Directional calibration and predictive support

The asymmetric construction improves directional
extreme-tail calibration relative to the symmetric
Student's t distribution.

At the fifteen-minute horizon, the observed lower and
upper extreme exceedance frequencies change from
approximately 0.6090% and 0.2226% to 0.4578% and 0.3108%,
respectively.

Residual directional calibration errors remain.

The empirical distribution achieves competitive predictive
scores and more balanced extreme-tail frequencies.

However, its finite historical support excludes four
realised one-minute outcomes and twenty-four realised
fifteen-minute outcomes.

The asymmetric Student's t construction retains continuous
density and unbounded predictive support.

Differences in CRPS between the asymmetric and empirical
distributions remain inconclusive under the principal
simultaneous bootstrap configuration.

#### Static predictive combinations

The equal-weight Gaussian, Student's t and empirical
mixture achieves mean CRPS values of approximately
5.678329 and 21.896214.

Its predictive performance deteriorates relative to both
the symmetric Student's t and empirical benchmarks.

These differences remain statistically supported across
all considered session-block lengths.

Although the mixture produces competitive extreme interval
scores, it does not improve overall predictive accuracy.

The findings do not establish the inferiority of predictive
mixtures generally.

They demonstrate that indiscriminate equal weighting of
the considered components is not supported by the present
development experiment.

#### Numerical verification

The original reference predictive scores are reproduced
within the specified numerical tolerances.

Maximum estimated pairwise-distance quadrature errors
remain below 2e-9 at both forecast horizons.

Mixture quantiles are obtained through generalised CDF
inversion, including discrete probability atoms.

Ordinary continuous likelihood scores are not assigned
to distributions containing empirical probability mass.

#### Implications for dynamic distribution selection

The symmetric Student's t, asymmetric Student's t and
empirical distributions constitute principal candidates
for subsequent controlled selection and weighting experiments.

The Gaussian construction remains an established comparator.

The previous conditional scale correction is retained
as a separate predictive benchmark.

The next experiment investigates whether constrained
distribution selection or adaptive predictive weighting
adds value relative to individual distributional
constructions.

Additional distribution families are not introduced
without supporting empirical evidence.

All findings remain exploratory development evidence.
Chronological validation is required before promoting
a final predictive specification.

## Dynamic selection and weighting

### 7.5 Empirical findings and implications

The dynamic distribution experiment evaluates 691,164
predictive observations across nine matched constructions.

After the additional forty-session predictive performance
readiness period, each horizon contains 146 evaluation
sessions.

All historical performance windows precede the corresponding
forecast origins.

#### Hard distribution selection

At the one-minute horizon, the constrained selector changes
distribution family once and subsequently retains the
empirical distribution for 145 of 146 evaluation sessions.

Its predictive performance is consequently almost identical
to that of the individual empirical construction.

At the fifteen-minute horizon, five completed distribution
switches occur.

The symmetric Student's t, empirical and asymmetric
Student's t distributions are selected during 21, 69
and 56 sessions, respectively.

The greater selection variability does not produce
statistically supported improvements over the individual
distribution benchmarks at this horizon.

The present evidence therefore does not establish the
necessity of hard distribution selection.

#### Adaptive predictive weighting

At the one-minute horizon, the mean predictive weights
assigned to the symmetric Student's t, empirical and
asymmetric Student's t distributions are approximately
0.2628, 0.3733 and 0.3639.

At the fifteen-minute horizon, the corresponding mean
weights are approximately 0.2038, 0.3861 and 0.4102.

The fifteen-minute mixture exhibits greater historical
weight variation.

Mean effective component counts are approximately
2.918 and 2.502 at the one-minute and fifteen-minute
horizons, respectively.

Mean session-to-session weight turnover is approximately
0.0065 and 0.0332.

Adaptive weighting achieves statistically supported
one-minute CRPS improvement relative to the symmetric
Student's t benchmark.

However, its improvement relative to the static C/D/E
mixture remains inconclusive at both horizons.

#### Comparative predictive performance

The conditional-scale Student's t construction achieves
the lowest one-minute mean CRPS of approximately 4.999209.

The adaptive predictive mixture achieves the lowest
fifteen-minute mean CRPS of approximately 19.034736.

The corresponding static C/D/E mixture and empirical
distribution achieve fifteen-minute mean CRPS values
of approximately 19.035957 and 19.036388.

The fifteen-minute adaptive mixture comparisons remain
statistically inconclusive under the principal simultaneous
bootstrap configuration.

The observed ranking does not establish predictive
superiority or equivalence.

#### Calibration and predictive support

At the fifteen-minute horizon, the adaptive mixture
produces lower and upper extreme exceedance frequencies
of approximately 0.4789% and 0.1873%.

The lower tail approaches its nominal target, while
upper-tail overcoverage remains present.

The empirical distribution retains more balanced
directional extreme-tail calibration and competitive
interval scores.

However, thirteen realised fifteen-minute outcomes
fall outside its predictive support.

The static and adaptive mixtures retain unbounded
predictive support over the evaluated period.

#### Implications for model selection

The development evidence favours a parsimonious
distributional candidate set.

Conditional scale correction, asymmetric innovation
distributions and predictive mixtures remain relevant
alternatives for chronological validation.

Hard distribution selection does not demonstrate
sufficient incremental value to justify promotion as
a preferred construction.

Adaptive weighting remains a candidate rather than
an established improvement over static weighting.

The final predictive specification must be selected
using chronological predictive accuracy, calibration,
sharpness, stability and computational robustness.

No additional distribution families or estimation
hyperparameter searches are introduced.

All findings remain exploratory development evidence.

Chronological validation and protected holdout data
have not been accessed.

## Chronological evaluation and recommendation

### 9.2 Chronological evaluation findings

The chronological evaluation comprises 711,678 matched
predictive forecasts across eleven constructions and two
forecast horizons.

The validation partition contains 123 complete sessions,
33,210 one-minute forecast origins and 31,488 fifteen-minute
forecast origins per candidate.

The original naive, seasonal Gaussian, corrected Gaussian,
Student's t and empirical predictive scores are reproduced
within the specified numerical tolerances.

Historical innovation samples, seasonal moments, predictive
performance histories and distribution selector states are
carried forward from the development period.

All chronological alignment and mathematical verification
assertions pass.

#### Conditional scale correction

The volatility-conditional Student's t construction achieves
the lowest one-minute mean CRPS of approximately 7.470998.

Its paired improvement relative to the reference symmetric
Student's t is approximately 0.005072 index points,
equivalent to a relative improvement of 0.0678%.

The principal simultaneous 95% confidence interval is
[-0.003405, 0.013549].

The improvement therefore remains inconclusive under
the principal ten-session bootstrap configuration.

At the fifteen-minute horizon, conditional scale correction
achieves a mean CRPS of approximately 28.202450, compared
with 28.240228 for the reference construction.

The corresponding paired improvement is approximately
0.037779 index points, equivalent to 0.1338%.

The principal simultaneous confidence interval is
[0.004557, 0.071001].

The improvement remains statistically supported across all
three considered session-block lengths and satisfies the
predeclared practical score-led recommendation criterion.

Conditional scale correction also produces lower mean
90% and 99% interval scores at both horizons relative
to the reference construction.

Mean extreme-interval widths decrease rather than increase.

These results support conditional dispersion estimation
as a relevant improvement to the independent predictive
distribution.

#### Asymmetric and empirical distributions

The empirical and asymmetric Student's t constructions
remain competitive at the fifteen-minute horizon.

Their mean CRPS values are approximately 28.195400
and 28.196811, respectively.

Neither establishes statistically supported superiority
over the reference symmetric Student's t under the
principal simultaneous comparison configuration.

The fitted asymmetry parameters remain below unity
throughout the validation period, consistent with the
directional asymmetry observed during development.

Nevertheless, asymmetry does not satisfy the frozen
incremental model-promotion criteria.

No empirical out-of-support outcomes occur during the
validation period.

This does not eliminate the mathematical finite-support
limitation of empirical predictive distributions.

#### Dynamic selection and predictive weighting

The hard distribution selector changes family twice
at the one-minute horizon and three times at the
fifteen-minute horizon.

The adaptive mixture achieves mean CRPS values of
approximately 7.475777 and 28.197609.

Its predictive performance remains competitive, but
statistically supported incremental superiority over
the static mixture and simpler credible constructions
is not established.

Neither dynamic family selection nor adaptive mixture
weighting satisfies the frozen model-promotion criteria.

The distribution selection mechanism is retained as a
research construction rather than promoted as the
preferred predictive policy.

#### Probability calibration

The reference Student's t construction satisfies the
pointwise full-window practical calibration tolerance
for eight of nine probability events at one minute.

The conditional-scale construction satisfies six of
nine events at this horizon.

At fifteen minutes, calibration uncertainty remains
substantial across the considered predictive families.

Conditional scale correction does not eliminate every
material calibration deficiency.

No candidate satisfies the frozen calibration-led
recommendation criterion.

These findings prevent certification of all nominal
probability labels as reliably calibrated.

Conditional calibration, directional tail frequencies
and dependence-aware uncertainty remain relevant to
subsequent probability research.

### 9.3 Provisional research recommendation

The evidence supports retaining a parsimonious predictive
distributional framework with distinct conditional scale
and historical shape-estimation timescales.

At the one-minute horizon, the reference expanding
Student's t construction remains the provisional research
preference under the frozen parsimony procedure.

The volatility-conditional scale alternative remains
promising, but its principal predictive superiority
comparison is inconclusive.

At the fifteen-minute horizon, the volatility-conditional
Student's t construction satisfies the frozen score-led
recommendation criterion relative to the reference model.

It is therefore the provisional predictive research
preference at this horizon, subject to calibration
restrictions and conditional robustness review.

The asymmetric distribution, empirical distribution and
predictive mixture implementations remain available as
research alternatives.

Additional distributional complexity is not promoted
without supporting incremental evidence.

The chronological validation partition was previously
examined during preceding research.

The results therefore do not constitute completely
independent confirmatory validation.

The protected retrospective holdout remains unexamined.

No retrospective hyperparameter adjustments are made.

The research recommendation does not establish trading
profitability, operational readiness or authorisation
for live deployment.

## Reproducibility and supporting artifacts

The January-June 2026 partition was previously examined in the preceding research. The protected retrospective holdout remains unexamined.

The full conditional calibration tables accompany this report. Pointwise calibration intervals do not constitute joint probability-label certification.

- [Frozen specification](frozen_specification.json)

- [Predictive scores](validation_predictive_scores.csv)

- [Paired comparisons](validation_principal_comparisons.csv)

- [Complete calibration](validation_complete_calibration.csv)

- [Recommendation criteria](validation_recommendation_criteria.csv)

- [Publication figures](../../research_figures/dynamic_distribution/)

- [Research metadata](research_metadata.json)
