# Adaptive VWAP · From observed prices to probability forecasts

[Project](../README.md) · [Research notebooks](../notebooks/README.md#mathematical-research) · [Model history](history.md) · [Practical tutorials](tutorials/README.md)

**A gap can close even if price barely moves.** The reference can move towards price, the bands can widen, or price can retrace. Each explanation has different implications for a researcher studying mean reversion. In one historical contact study, the mean distance to the local centre fell by **6.2528 points** over a minute. Only **0.1218 points** came from signed price retracement. The [decomposition](#did-price-actually-retrace) shows how to tell the effects apart.

This guide follows one observation through the US100.cash model. The definitions describe the current implementation. The evidence comes from specific historical studies, each with its own sample and information rules. The display provides market information. No strategy has established independently validated profitability.

| Question | Object to inspect | Where to look |
|---|---|---|
| Where is the bid close relative to the session reference? | Signed displacement from anchored VWAP | [Structural geometry](#structural-geometry) |
| Where is the midpoint relative to recent local observations? | Earlier empirical residual quantiles or the labelled Gaussian fallback | [Local occupancy](#local-occupancy) |
| Where might the bid finish? | A distribution at a specified expiry | [Terminal forecasts](#terminal-forecasts) |
| Could both barriers be reached, and which came first? | A distribution over ordered paths | [First passage](#first-passage) |
| What could a particular account have realised? | Chronological decisions, fills and liquidation | [Execution and inventory](#execution-and-inventory) |

For a practical introduction, [read one heatmap row](tutorials/06_reading_the_probability_heatmap.md) and [compare it with the overlay](tutorials/07_understanding_the_overlay.md). For review, go directly to [empirical findings](#empirical-findings) or [reproduction boundaries](#reproduction-boundaries).

## Information and clocks

Let $\mathcal F_t$ denote the observations admitted by the relevant clock and the parameter releases already effective when a decision is made. The distinction matters even at a single timestamp. A contact needs a boundary visible before the observation. A forecast issued after a minute completes may use that completed minute. Judging a forecast later requires additional observations whose availability was unknown at issue.

| New York time | Event |
|---|---|
| 07:30 | Context begins. The structural and local estimators build state on different clocks. |
| 09:00 bar open | The first anchored minute begins. Its completed high, low and close are still unknown. |
| 09:01 | The 09:00 bar completes. The VWAP sums restart with this bar. The warmed squared displacement persists. |
| 09:30 to before 14:00 | The [provisional display](../scripts/adaptive_publication.py) accepts current publications only inside this window and subject to approval and freshness checks. A late start can reconstruct earlier state. |
| 09:30–13:54 inclusive | Full decision window in the ordinary S simulation. Narrowing it retains earlier context and exit observations. |
| 07:30–15:00 | Historical acquisition window. The ordinary simulator checks 449 ordered M1 opens through 14:58 and separate quote coverage for liquidation. |

The later end of the historical window allows time for exits. For example, a 13:54 S decision can have a 14:54 expiry even though the provisional display window has ended. Individual forecasting studies further restrict origins so labels can mature before their cutoffs. The model uses New York civil time and native timestamps. Changing a display time zone leaves the schedule intact. See [session clock](../src/adaptive_clock.py), [simulation validation](../scripts/strategy_simulation.py) and [operational timing](tutorials/05_running_the_live_model.md).

## Structural geometry

For a completed bid minute $i$, write $H_i,L_i,C_i$ for its high, low and close, and $v_i$ for its tick volume. Set

$$
u_i=\frac{H_i+L_i+C_i}{3},\qquad w_i=\max(v_i,1),\qquad
W_i=\sum_{j=a}^i w_j,\qquad V_i=\frac{\sum_{j=a}^i w_j u_j}{W_i}.
$$

Here $a$ is the start of the current accumulation. The weighting uses broker tick activity and a representative bar price. It cannot identify the share volume traded at each price on a central exchange.

Separating the newest observation from the numerator gives a useful explanation for the changing speed of the reference. Within one accumulation,

$$
V_i-V_{i-1}=\frac{w_i}{W_i}(u_i-V_{i-1}).
$$

The same price innovation moves VWAP less as accumulated weight grows. At reset the first typical price receives the full weight. The width has its own memory. With $r_i=C_i-V_i$ and $\rho_s=2^{-1/15}$,

$$
Q_0=r_0^2,\qquad Q_i=\rho_s Q_{i-1}+(1-\rho_s)r_i^2,\qquad
D_i=\max(\sqrt{Q_i},10^{-10}).
$$

Index zero here is the first context observation. After 15 completed updates the weight on the previous squared state is $\rho_s^{15}=1/2$. Resetting the VWAP sums leaves this memory intact. The implementation applies the numerical floor **after** taking the square root. This detail matters when reconciling the code with shorthand in the earlier [architecture study, `15.2](../notebooks/research/reference_geometry/adaptive_architecture_research.ipynb).

The signed displacement is $z_i=r_i/D_i$. The six steps are $B_{k,i}=V_i+kD_i$ for $k=\pm1,\pm2,\pm3$. They stay fixed between completed-minute updates. The RMS measures displacement around a moving reference. Its multiples carry no automatic Gaussian coverage or bounce probability.

### Separating translation and expansion

For a positive $k$, write $U=V+kD$ and $L=V-kD$. Adding and subtracting their changes recovers both movements exactly.

$$
\Delta V=\frac{\Delta U+\Delta L}{2},\qquad
\Delta D=\frac{\Delta U-\Delta L}{2k}.
$$

**Illustrative arithmetic.** If upper green rises 7 points and lower green rises 1 point, the centre rises 4 and the width increases 3. Both levels rose even though the envelope expanded. Interpreting the upper line alone would overstate the movement of the centre.

[StructuralState and LocalState](../src/adaptive_geometry.py) · [Reference estimation](../notebooks/research/reference_geometry/reference_estimation_research.ipynb) · [Interpreting market information](tutorials/09_interpreting_market_information.md)

## Local occupancy

The local estimator uses a native bid and ask midpoint $M_j$ at an admissible five-second cutoff. The last admissible quote may be at that cutoff. Within a continuous segment, the first midpoint seeds a centre $G$ and subsequent observations update it by

$$
G_j=(1-K)G_{j-1}+KM_j,\qquad K=\frac{5}{60+5}=\frac1{13}.
$$

In the long-run geometric weighting, the observation $m$ steps back has weight $K(1-K)^m$. Its weighted mean age is $5(1-K)/K=60$ seconds. This is a **mean age**. The five-second cadence and the 60-second half-life of the next calculation have different roles.

The centre requires 300 seconds of uninterrupted support. Measure the innovation against the **previous ready centre**, $e_j=M_j-G_{j-1}$. Seed the squared width with the mean of the first 60 consecutive eligible $e_j^2$. Subsequently,

$$
d_j^2=\rho_\ell d_{j-1}^2+(1-\rho_\ell)e_j^2,\qquad
\rho_\ell=2^{-5/60}.
$$

Using the just-updated centre instead would multiply each innovation by $1-K$ and mechanically shrink the scale. A support break restarts local readiness independently of the minute estimator. The model needs a positive local width before displaying either shape.

### From residuals to ghost levels

Let $Z$ denote a historical midpoint displacement standardised using the prior visible local state. For an effective release $r$, let $c_r$ be its empirical RMS and $q_{p,r}$ the empirical inverse-CDF quantile of $Z/c_r$. Then

$$
L_{p,j}=G_j+d_j c_r q_{p,r},\qquad p\in\{0.005,0.05,0.15,0.85,0.95,0.995\}.
$$

**EMP** uses the latest eligible earlier-trained release. The paired quantiles describe nominal central occupancy of 70%, 90% and 99%. The two sides may differ in distance from the centre. **GAUSS** uses $\Phi^{-1}(p)$ in place of $c_r q_{p,r}$ when the state is ready but the empirical release is absent. Missing state leaves the levels unavailable.

The dotted segment shows a snapshot. Its length does not set a forecast expiry. A midpoint near an upper ghost can coexist with a bid below structural VWAP because the reference, price convention and memory differ. Counting the two displays as independent votes would double-count shared market observations.

[Occupancy release logic](../src/adaptive_occupancy.py) · [Prior-visible geometry and calibration](../notebooks/research/reference_geometry/adaptive_boundary_research.ipynb) · [Earlier Gaussian construction](history.md#the-original-gaussian-ghost)

## Terminal forecasts

For a scheduled issue $t$, let $S_t$ be the last admissible bid strictly before the origin and $Y_h$ the corresponding bid strictly before expiry $t+h$. The forecast estimates $F_{t,h}(x)=\Pr(Y_h\le x\mid\mathcal F_t)$. The M1, M5 and M15 labels correspond to 60, 300 and 900 seconds from issue. The display retains that identity as time passes.

### A common sample of paths

For each earlier complete, reconciled path $i$ in the effective release, normalise every endpoint by that origin's positive M1 predictive scale $a_i$. With $N$ equally weighted paths,

$$
X_i(h)=\frac{Y_{i,h}-S_i}{a_i},\qquad
\widehat F^P_{t,h}(x)=\frac1N\sum_{i=1}^N
\mathbf 1\!\left\{X_i(h)\le\frac{x-S_t}{a_t}\right\}.
$$

The current origin and scale translate the empirical scenarios back into bid points. Each row retains the same historical path across horizons. A joint query counts rows satisfying all its conditions. Multiplying marginal probabilities would impose an independence assumption that the paths do not supply. Finite samples also produce probability atoms and may assign zero mass to a bin that later contains an outcome.

M1 and M5 use these endpoint distributions. **Common-path M15** keeps the 900-second endpoint from the same rows. Use it whenever the question depends on joint path information.

### A dedicated M15 distribution

**Fine direct** models the second moment of the 900-second bid change with a symmetric Student distribution centred at the origin bid. Let $a^F_t$ be the M15 base scale, $b_t$ the naive M15 scale and $P_{60},P_5$ the prior 900-second variation on the minute and five-second grids. The features and released variance are

$$
x_t=\left(\log b_t,\ \log\frac{P_{60}}{(a^F_t)^2},\ \log\frac{P_5}{P_{60}}\right),
\qquad v_t=(a^F_t)^2\exp(\alpha_r+\beta_r^\top\widetilde x_t).
$$

The release supplies the centring, clipping, coefficients and degrees of freedom. For a standard Student variable $T_\nu$ with $\nu>2$, the variance is $\nu/(\nu-2)$. Multiplying by $\sqrt{v_t(\nu-2)/\nu}$ therefore gives variance $v_t$. Writing $F_\nu$ for its standard CDF,

$$
F^F_{t,900}(x)=F_{\nu_r}\!\left(\frac{x-S_t}{\sqrt{v_t}}\sqrt{\frac{\nu_r}{\nu_r-2}}\right).
$$

**Standalone router** uses Fine direct when ready, otherwise the common-path M15 marginal when ready, otherwise unavailable. Only information known at issue determines this choice. A later missing label cannot trigger a retrospective switch. A narrower symmetric distribution concentrates mass around the origin without introducing a directional drift.

[Feature construction](../src/adaptive_terminal_state.py) · [Terminal routing](../src/adaptive_terminal.py) · [Dynamic distribution study](../notebooks/research/distributions/dynamic_distribution_research.ipynb)

### Reading a bin and conserving probability

For ordered edges $b_0<\cdots<b_m$, an interior cell $(b_{j-1},b_j]$ has mass $F(b_j)-F(b_{j-1})$. This convention allocates a bid exactly on a shared edge once, even for the empirical law. The telescoping sum gives

$$
F(b_0)+\sum_{j=1}^m [F(b_j)-F(b_{j-1})]+1-F(b_m)=1.
$$

The outer terms are the tails. Cropping a view leaves them in the distribution. Changing the bin width changes the displayed mass. Freezing the six structural prices at issue similarly partitions the terminal law into seven zones. A question about the future *moving* levels would require modelling those levels too.

**Activity** measures a different quantity. On its specified grid, realised variation is a sum of squared price increments, $RV=\sum_j(\Delta P_j)^2$. The movement scale is $\sqrt{\widehat{\mathbb E}_t[RV]}$ in points. A comparison to a positive baseline variation $B$ is $100(\sqrt{\widehat{\mathbb E}_t[RV]/B}-1)$ percent. M1 and M5 activity use one-second midpoints, M15 uses minute bid closes. Outward and return movements both add to variation even when the terminal change is zero.

[Price partitions](../src/price_probability.py) · [Activity display](../src/adaptive_snapshot.py) · [Conditional volatility](../notebooks/research/volatility_and_dynamics/conditional_volatility_research.ipynb)

## First passage

A terminal bid below an upper barrier is consistent with two very different paths. One stayed below throughout. The other crossed the barrier and returned. Even knowing both the high and low may leave the order of crossings unidentified.

The common-path research fixes $L=S_t-da_t$ and $U=S_t+da_t$ at issue, with $d$ in $\{0.5,1,2,3\}$ on the path scale. These analytical levels differ from the moving green, orange and red steps. For recorded paths let $A_h$ and $B_h$ indicate a lower and upper reach respectively. Both can occur. First causes instead form an exclusive partition with survival $S_0(h)$.

$$
S_0(h)+I_{\mathrm{upper}}(h)+I_{\mathrm{lower}}(h)+I_{\mathrm{ambiguous}}(h)=1.
$$

Here each $I$ is the probability of that first cause before the cutoff. Since the chance of any hit is $1-S_0(h)$, inclusion and exclusion give

$$
\Pr(A_h\cap B_h)=\Pr(A_h)+\Pr(B_h)-[1-S_0(h)].
$$

**Illustrative arithmetic.** Suppose lower reach is 35%, upper reach 40% and survival 35%. The chance of touching either is 65% and the chance of touching both is 10%. These three numbers alone cannot tell us which side came first on those paths.

The [path query implementation](../src/adaptive_path_query.py) keeps first events strictly before 15, 30, 45, 60, 300 or 900 seconds. It exposes two-sided marginal reach at 60 and 900 seconds. A first-cause count at 300 seconds misses later opposite-side hits. Equal-time ambiguity stays visible. These are recorded-path results subject to quote support. An unobserved continuous path between quotes is unidentified.

For a fixed level, reach can only increase with elapsed time while terminal mass can fall again. Whenever the terminal observation is part of the path, the terminal upper-tail event $Y_h\ge U$ implies upper reach. Such inequalities are necessary for compatibility, but they cannot reconstruct dependence. See [joint path compatibility](#can-the-two-m15-laws-be-interchanged) and [sequential boundary research](../notebooks/research/first_passage/sequential_boundary_research.ipynb).

## Execution and inventory

In ordinary [Strategy Lab](../notebooks/backtesting/strategy_lab.ipynb), **S - Directional green hold** uses the completed structural state and the intervening native bid path. The [episode logic](../scripts/entry_contact.py) checks the approach from outside green, a contact with the prior level and a fresh close back on the approach side in that first contact minute. A delayed reclaim is a different state. The episode rules handle interruptions and rearming. Repeated candles near green do not automatically create fresh opportunities.

The ordinary simulation offers 29/58 or 36/72 nominal stop/target points, a 60-minute expiry from decision, 250 ms execution latency, half a point of adverse slippage per leg and zero commission. For a resolved unit position with quoted executable prices before slippage,

$$
\Pi_{\mathrm{long}}=B_{\mathrm{out}}-A_{\mathrm{in}}-2s,\qquad
\Pi_{\mathrm{short}}=B_{\mathrm{in}}-A_{\mathrm{out}}-2s,\qquad s=0.5.
$$

Here $A$ is ask and $B$ is bid. The spread already enters through the quote sides. If using the simulator's adjusted fills, take their signed difference directly. A trigger price need not equal a liquidation price. Keep unknown fills or exits distinct from a known no-fill and a settled zero.

**Every eligible signal** evaluates each qualifying proposal in isolation. The chronological account admits one position at a time and can reserve inventory while an order is pending. If a second valid signal occurs during a position, its isolated result remains informative, but it contributes nothing to the occupied account. An unresolved earlier fill can make subsequent availability unknown. Known account totals cover complete dates. Summing overlapping isolated returns would ignore shared exposure and the sequence of losses.

[Execution model](../src/strategy_execution.py) · [Simulation logic](../scripts/strategy_simulation.py) · [Worked example with a second signal](tutorials/04_understanding_backtest_results.md#follow-a-second-qualifying-entry) · [First-passage and inventory studies](../notebooks/research/first_passage/first_passage_research.ipynb)

## Empirical findings

The following comparisons use the recorded development results. Each answers a different question. A single sample size or a single accuracy percentage would obscure those differences.

### Did price actually retrace?

For the side $s=+1$ at an upper contact or $s=-1$ at a lower contact, define the signed distance $g_t=s(M_t-G_t)$. Holding that side fixed,

$$
g_t-g_{t+h}=s(M_t-M_{t+h})+s(G_{t+h}-G_t).
$$

The first term measures price retracement and the second centre motion. A gap to a boundary also includes a change in its offset from the centre.

At the local empirical 90% diagnostic, the [observed contact study, `6](../notebooks/research/reference_geometry/adaptive_boundary_research.ipynb) pooled **29,384** supported 60-second outcomes across both sides. Mean signed price retracement was **0.1218** points and mean centre motion **6.1310** points. Together they account for **6.2528** points of mean contraction. Counting apparent returns towards a moving centre would attribute much of the centre's own movement to the market. These are pooled contact observations before trading costs.

![At 30, 60 and 300 seconds, the local centre gap contracts much more than the price retraces.](../artifacts/research_figures/adaptive_boundary/raw_contact_excursion_decomposition.png)

**How much of the gap did price close?** In the lower left panel, the orange circles show signed price retracement for the empirical local levels. The crosses show the reduction in distance to the centre. Their vertical separation measures the contribution from centre motion. The lower right panel shows path extremes. It cannot tell us which extreme came first.

### What changed when the ghost became local?

In the [matched midpoint comparison, `2](../notebooks/research/reference_geometry/adaptive_boundary_research.ipynb), the original minute Gaussian was translated to the midpoint convention. There were 185,952 common observations over 184 scoring sessions. At nominal 90% occupancy the two constructions gave the following results.

| Geometry | Observed coverage | Mean width in points | Mean interval score in points |
|---|---:|---:|---:|
| Original Gaussian, translated | 91.8323% | 202.3552 | 219.6316 |
| Five-second local Gaussian, 60 s mean age and 60 s residual half-life | 90.7799% | 22.2916 | 26.5812 |

![Six geometries compared on the same midpoints. The first and fifth have similar coverage but very different widths and interval scores.](../artifacts/research_figures/adaptive_boundary/matched_geometry_comparison.png)

**Read across the three panels.** Compare the first bar in each panel with the fifth. The two observed coverage rates lie close to the 90% guide, yet the original Gaussian covers a much wider range. The score in the final panel charges for that width as well as for observations outside the interval.

For endpoints $l,u$ and observation $y$, the interval score at miscoverage $\alpha$ adds a penalty for misses to the width.

$$
\mathrm{IS}_\alpha=(u-l)+\frac{2}{\alpha}\big[(l-y)_++(y-u)_+\big].
$$

Here $x_+=\max(x,0)$. Lower is better. The local interval was much narrower at similar observed coverage. The paired score difference was −193.0503 points with a simultaneous ten-session block 95% interval of [−229.7378, −156.3629]. This comparison changes the geometry.

A **different** comparison held the local geometry fixed and varied the residual shape. The study judged prior snapshots at 15-second evaluation cutoffs, distinct from the five-second estimator cadence. In the [shape summary](../artifacts/research_tables/adaptive_boundary/occupancy_shape_summary.csv), select `Local shape 5s`, level 90. Across 196,720 observations the raw Gaussian covered 90.7010% and the empirical law 89.9741%. The empirical lower and upper exceedance rates were 5.0473% and 4.9786%. The more balanced tails are descriptive. The direct empirical versus raw Gaussian score contrast was outside the predeclared comparison family. Neither experiment estimates a future bounce probability.

### Did availability routing improve the M15 forecast?

The [terminal study, `13](../notebooks/research/reference_geometry/adaptive_architecture_research.ipynb) compared distributions on matching resolved outcomes across 184 scoring sessions from 3 April to 31 December 2025. The continuous ranked probability score integrates squared CDF error across price thresholds.

$$
\mathrm{CRPS}(F,y)=\int_{\mathbb R}\big(F(x)-\mathbf 1\{y\le x\}\big)^2\,dx.
$$

The units are bid price points. Lower scores reward a distribution that puts mass near the realised outcome without becoming unjustifiably concentrated. The reported difference is the mean paired loss of the router minus that of the empirical common path, weighted by observation count.

| Quote support | Paired outcomes | Router CRPS | Common path CRPS | Difference | Simultaneous interval, 10-session blocks |
|---|---:|---:|---:|---:|---:|
| Primary, 5 s | 46,520 | 21.4397 | 21.5164 | −0.0767 | [−0.1212, −0.0321] |
| Strict, 2 s | 34,033 | 25.6977 | 25.7835 | −0.0858 | [−0.1403, −0.0314] |

The primary reduction was **0.3563%** relative to the benchmark. Eight months favoured the router. The primary and strict populations differ, so compare models within a row. Consecutive 15-minute forecasts overlap. The study resampled paired sessions in blocks, retained the calendar and examined multiple block lengths. Such intervals address dependence under the study design. They cannot undo repeated model selection on development history.

![Monthly M15 route availability, paired forecast score differences and the distribution of realised outcomes across forecast probability deciles.](../artifacts/research_figures/prospective_probability/m15_causal_routing_evidence.png)

**Why do the monthly results vary?** The left panel shows how often the model needed a fallback or had no forecast to issue. In the middle panel, values below zero favour the router. June illustrates why an average gain need not hold every month. On the right, the probability integral transform (PIT) locates each outcome within its forecast distribution, with randomisation at probability atoms. A calibrated distribution should place about 10% of observations in each decile overall. Even a flat histogram can conceal errors within a particular route.

**Follow the denominator.** Of 46,920 scheduled primary origins, 46,309 issued Fine and 607 used fallback. Four were unavailable. Of 46,916 issues, 396 lacked a resolved label, leaving 46,520 paired scores. Only 582 fallback forecasts were scored. On those, the empirical fallback versus same-history Gaussian CRPS interval [−0.8273, 0.2306] includes zero. The overall result supports the standalone route on this population. The fallback-only comparison remains inconclusive.

[Issuance and label support](../artifacts/research_tables/prospective_probability/m15_route_support.csv) · [Mean losses](../artifacts/research_tables/prospective_probability/m15_route_scores.csv) · [Paired intervals](../artifacts/research_tables/prospective_probability/m15_route_intervals.csv) · [Decision criteria and result](../artifacts/research_tables/prospective_probability/m15_route_screen.csv)

### Can the two M15 laws be interchanged?

The [compatibility study, `10](../notebooks/research/first_passage/stochastic_boundary_research.ipynb) checked four barrier distances for 46,916 primary and 46,865 strict forecasts. These overlap across conventions. The [summary](../artifacts/research_tables/stochastic_boundary/routed_path_compatibility_summary.csv) records zero violations of the tested reach and survival inequalities. Yet at distance one the primary mean total variation between the terminal zone distributions was about 0.0326.

For discrete zone masses $p,q$, total variation is $\tfrac12\sum_j|p_j-q_j|$. Summing joint cells into zones cannot increase this distance, by the triangle inequality. A nonzero difference in a marginal therefore implies a difference in any joint law that would produce it. Passing the bounds leaves dependence unidentified. This is why the common path keeps its own M15 endpoint.

### Did a better risk model justify taking a position?

A separate [conditional payoff study, ``30–32](../notebooks/research/execution_and_payoffs/conditional_payoff_research.ipynb) asked whether a volatility adjustment improved a scheduled 15-minute decision. Its joint policy J used a volatility-adjusted payoff law. Its benchmark here stayed flat. The comparison used native quotes, 250 ms latency, 0.5 points of adverse slippage per leg and zero commission.

In the [primary diagnostics](../artifacts/research_tables/conditional_payoff/scale15_primary.csv), row `scale15_J-flat`, 59 of 60 discovery dates were complete, one was unknown and only 25 were informative. Mean incremental value was **−20.2856 points per complete date** and the median was zero. The design required at least 40 informative dates and both simultaneous lower bounds above zero against cash. This policy failed those requirements.

![Policy comparisons against cash and one another. The mean for J versus flat and both lower bounds lie below the zero hurdle.](../artifacts/research_figures/conditional_payoff/scale15.png)

**Read the third row on the left.** The black dot is the mean for J against staying flat. The coloured lines extend from the mean to the simultaneous lower bounds obtained with five-date and ten-date blocks. The purple mark is the required hurdle. Both lower bounds must clear it. The right panel asks a separate question about differences between policies. A policy can beat an alternative while still losing against cash.

This experiment evaluated its own decision rule. It provides no estimate of the return of the heatmap, the ordinary S simulation or discretionary V5. The [structural benchmark](../notebooks/research/execution_and_payoffs/structural_strategy_benchmark_research.ipynb), [ghost opportunities](../notebooks/research/entry_discovery/ghost_opportunity_research.ipynb) and [sequential timing studies](../notebooks/research/entry_discovery/sequential_entry_research.ipynb) document other information sets and opportunity populations. A favourable forecast comparison alone does not identify a viable entry, exit or sizing policy.

## Reproduction boundaries

**Identify the population before comparing numbers.** Calendar labels refer to the study that defined them.

| Population | Interpretation |
|---|---|
| Ordinary history, 2022–2024 | 740 admitted dates. The quarantines on 18 March 2022 and 25 May 2023 remain in force. A date being eligible does not guarantee provider coverage. |
| 2025 geometry and terminal development | The cited 244-session development design used 60 initial sessions and 184 scoring sessions. Releases use earlier eligible history. This remains previously studied data. |
| 2025 entry programme | The [entry calendar](../artifacts/research_tables/strategy_research/entry_calendar.csv) separates 20 dates without profiles, 111 discovery, two engineering dates on 3–4 June, 55 selection and 56 evaluation. Selection and evaluation remain closed to discovery. |
| 2026 | Earlier [chronological regime work](../notebooks/research/market_regimes/market_regime_chronological_evaluation.ipynb) reports previously examined January–June results. Preserve all current restrictions, including protected July–November observations. The frozen prospective candidate takes no new fit or validation from 2026. |

To audit a claim, first identify its study, target, quote side, support convention, scoring dates and comparator. Match the table's row labels and denominator. Distinguish a scheduled origin from an issued forecast and an issued forecast from a subsequently identified outcome. Preserve missing labels, observed zero-probability failures and separate sensitivity populations. Contact, survival and filled-position results condition on different risk sets.

For reproduction, follow the [source and freeze register](../notebooks/README.md#original-source-and-reproduction). The organised notebooks are reading editions where marked. Exact historical work can require the original path, revision, cell fingerprints, release, authorised observations and cache identity. The [specialist setup guide](offline_setup.md) covers the separate registered workflow. Public code and aggregate tables do not confer access to the underlying market files.

The [frozen release policy](../src/adaptive_release_policy.py) and [prospective candidate](../src/adaptive_prospective.py) preserve earlier parameter lineage. A date passing a software check cannot grant approval. Independent installation, acquisition, simulation, indicator rendering, connected monitoring and prospective predictive validation require separate evidence. Technical compatibility with another feed leaves its predictive performance unverified.

[Explore the notebook index](../notebooks/README.md) · [Trace the model's history](history.md) · [Read the practical guides](tutorials/README.md)
