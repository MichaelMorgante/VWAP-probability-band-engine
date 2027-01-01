# Adaptive VWAP Probability Bands

**Michael Morgante** · Intraday quantitative research and discretionary trading · US100.cash

[Mathematics and evidence](docs/research.md) · [Research notebooks](notebooks/README.md#mathematical-research) · [Model history](docs/history.md) · [Windows setup](#windows-setup) · [Practical guides](docs/tutorials/README.md)

After a rally, price pulls back to the first green band above VWAP, touches it and closes back above it. **Has the pullback ended?** If I buy at the ask, will the bid reach my target before my stop? What do I give up by waiting for another close?

I built this model to study how US100.cash trades around its volume-weighted average price (VWAP). The MetaTrader 5 overlay compares session and local price behaviour. A heatmap forecasts the bid distribution one, five and fifteen minutes ahead. Strategy Lab tests trading rules against historical quotes.

One observation changed how I read my own charts. In a study of local band contacts, the average gap between price and the centre closed by **6.25 points** in a minute. Only **0.12 points** came from price retracing. Most of what looked like mean reversion was the estimator catching up with the market.

[Try the synthetic demo](#windows-setup) · Connected monitoring requires separate approval. The notebooks send no orders.

## Research questions

- **Mean reversion or continuation?** What information does displacement contain once we separate price movement, movement of the reference and changes in band width?
- **Which timescale matters?** Can a market be extended relative to the morning's activity and locally balanced at the same time? Does that disagreement change what happens next?
- **What can we forecast?** Can we distinguish a volatile round trip from a sustained move? How well do forecast distributions describe the centre and the tails?
- **What can we trade?** When does better information change the value of entering, waiting, exiting or staying flat? If I take this trade, which later opportunity might I miss?

![July rally and October sell-off with the original VWAP bands above and two faster local estimators below](artifacts/research_figures/adaptive_boundary/historical_adaptive_boundary_examples.png)

*Two preselected windows from the [2025 boundary study](notebooks/research/reference_geometry/adaptive_boundary_research.ipynb).* Around 10:00 New York time on 9 July, price looks extended above VWAP yet close to its local centre. During the 31 October decline, the faster centre (blue, 60-second mean age) follows price sooner than the slower one (orange, 300 seconds). The upper panels use bids and the lower panels use midpoints on separate scales.

[Reference and bands](#from-an-execution-benchmark-to-a-moving-boundary) · [Volatility](#forecasting-intraday-activity) · [Distributions](#where-could-the-bid-finish) · [First passage](#which-level-was-reached-first) · [Strategy research](#strategy-research-philosophy) · [Strategy Lab](#strategy-lab-and-the-cost-of-taking-a-trade)

## From an execution benchmark to a moving boundary

In lectures on stochastic control and algorithmic trading at King's College London, I encountered VWAP as a benchmark for execution quality. I wanted to reverse the question. **What does the market do after it moves away from the benchmark?**

For a trader executing a large buy order, trading below VWAP can be a favourable outcome. For a trader deciding whether to buy *now*, the same observation admits competing explanations. The market may have temporarily overshot, or new information may have made the prices that dominated the morning irrelevant. Distance from a historical average alone cannot distinguish those cases.

### What does the reference remember?

For price $S_t$ and cumulative traded volume $A_t$ with $A_0=0$ and $A_T>0$, the time-weighted average price (TWAP) gives each instant equal weight. VWAP gives more weight to periods of heavy trading.

$$
\mathrm{TWAP}_T=\frac{1}{T}\int_0^T S_t\thinspace dt,\qquad
\mathrm{VWAP}_T=\frac{1}{A_T}\int_0^T S_t\thinspace dA_t.
$$

On the broker feed I observe completed one-minute bid candles and tick counts. For each candle take the typical price $u_i=(H_i+L_i+C_i)/3$ from its high, low and close. The engine uses $w_i=\max(v_i,1)$, where tick volume $v_i$ measures activity. The feed does not identify exchange trade sizes at each price.

Number the minutes within an accumulation from one. The equal-time comparator and the implemented structural reference are

$$
\mathrm{TWAP}_n=\frac1n\sum_{i=1}^n u_i,\qquad
V_n=\frac{\sum_{i=1}^n w_i u_i}{\sum_{i=1}^n w_i}.
$$

Write $W_n=\sum_{i=1}^n w_i$. Within that accumulation the update has a useful interpretation.

$$
V_n-V_{n-1}=\frac{w_n}{W_n}(u_n-V_{n-1}).
$$

The fraction $w_n/W_n$ is the weight given to the new information. For the same price surprise, a candle carrying 10% of the accumulated weight moves VWAP ten times as far as one carrying 1%. This helps explain why the reference may barely move during a late rally.

The [session clock](docs/research.md#information-and-clocks) starts building context at 07:30 New York time. The candle opening at 09:00 resets the VWAP sums when it completes at 09:01. The width keeps its earlier memory. One minute can reset the centre without determining the whole scale.

### Structural displacement and the six solid bands

I measure the closing gap in units of its exponentially weighted root mean square. The first squared residual seeds $Q$. Each subsequent completed minute gives

$$
Q_n=\rho Q_{n-1}+(1-\rho)(C_n-V_n)^2,\qquad \rho=2^{-1/15},
$$

$$
\sigma_n=\max(\sqrt{Q_n},10^{-10}),\qquad
z_n=\frac{C_n-V_n}{\sigma_n},\qquad B_n^\pm(k)=V_n\pm k\sigma_n.
$$

The solid green, orange and red pairs correspond to $k=1,2,3$. Each publication stands until the next completed minute. The 15-minute half-life applies to **squared gaps from VWAP**. A persistent trend can widen the structure even when each successive price change is small.

Suppose price returns from above orange to the green–orange corridor. I can attribute the change in its normalised position exactly.

$$
\Delta z_n=
\frac{\Delta C_n-\Delta V_n-z_{n-1}\Delta\sigma_n}{\sigma_n}.
$$

The bid can fall, the reference can rise, or the width can expand. All three can lower a positive displacement. There is a further dependence hidden in the update. Away from the numerical floor, substituting $C_n-V_n=z_n\sigma_n$ into the recursion gives

$$
\frac{\sigma_n}{\sigma_{n-1}}
=\sqrt{\frac{\rho}{1-(1-\rho)z_n^2}}.
$$

So a large absolute closing displacement and widening on that same update partly tell the same story. Treating them as independent confirmations would count the same observation twice. This identity helped redirect the [entry research](notebooks/research/entry_discovery/adaptive_entry_discovery.ipynb) towards **how price arrived** at its current position.

### Why the ghost bands needed a different centre

The [original Gaussian ghosts](docs/history.md#the-original-gaussian-ghost) used the last 20 eligible one-minute closing gaps against the previously visible VWAP. A normal quantile converted their RMS into a band distance. That construction let me vary the nominal coverage while keeping the structural reference. It also inherited the reference's lag.

The adaptive ghost bands estimate a separate local centre. At a supported five-second observation, let $M_j$ be the bid–ask midpoint. The new centre and the innovation used to estimate local width are

$$
G_j=G_{j-1}+K(M_j-G_{j-1}),\quad K=\frac1{13},
\qquad e_j=M_j-G_{j-1}.
$$

The weight on a midpoint $m$ steps old is proportional to $(1-K)^m$. Under regular sampling the mean observation age is $5(1-K)/K=60$ seconds. Measuring the gap against the just-updated centre would shrink every innovation by the factor $1-K$ before estimating dispersion.

The centre requires 300 seconds of uninterrupted support. The first 60 consecutive eligible squared innovations seed the local width. Thereafter,

$$
d_j^2=\rho_\ell d_{j-1}^2+(1-\rho_\ell)e_j^2,\qquad \rho_\ell=2^{-5/60}.
$$

The five-second update interval, the centre’s 60-second mean age and the 60-second half-life of squared innovations control different aspects of the [local estimate](src/adaptive_geometry.py). An interruption can restart local readiness while the completed-minute estimator retains its own state.

### From Gaussian spacing to empirical occupancy

Let $Z$ denote an earlier midpoint gap standardised by the local scale visible before that observation. For an eligible calibration release $r$, let $c_r$ be the RMS of those residuals and $q_{p,r}$ the empirical inverse-CDF quantile of $Z/c_r$. The empirical level is

$$
L_{p,j}=G_j+d_j c_r q_{p,r}.
$$

The **EMP** pairs span the 15th–85th (green), 5th–95th (orange) and 0.5th–99.5th (red) percentiles, giving nominal central occupancies of 70%, 90% and 99%. The two sides can be asymmetric. If the earlier empirical release is missing but the local state is ready, **GAUSS** substitutes the standard normal quantile $\Phi^{-1}(p)$. Without a ready state the levels are unavailable.

Why worry about the centre if two models both cover roughly 90% of observations? The [matched comparison](docs/research.md#what-changed-when-the-ghost-became-local) held the midpoint convention fixed across 185,952 observations from 184 development sessions. Both rows below use Gaussian spacing to isolate the change in geometry.

| Nominal 90% range | Observed coverage | Mean width in points | Mean interval score |
|---|---:|---:|---:|
| Original construction translated to midpoint | 91.83% | 202.36 | 219.63 |
| Local Gaussian, 60 s mean age and 60 s scale half-life | 90.78% | 22.29 | 26.58 |

The interval score charges for width and penalises misses. A wide range can cover nearly everything and tell a trader very little about local conditions. Narrow historical occupancy alone says little about the next minute.

### Did price actually reverse?

Fix the side $s=+1$ for an upper contact or $s=-1$ for a lower contact. For signed distance $g_t=s(M_t-G_t)$,

$$
g_t-g_{t+h}=s(M_t-M_{t+h})+s(G_{t+h}-G_t).
$$

Across [29,384 supported 60-second outcomes](docs/research.md#did-price-actually-retrace) following contacts with the empirical local 90% levels, the mean contraction of **6.2528 points** comprised **0.1218** of price retracement and **6.1310** of centre motion. Only the price component could be traded, before costs.

The two timescales often disagree. A separate [historical study](notebooks/research/entry_discovery/adaptive_entry_discovery.ipynb) recorded opposing structural and local displacement signs in 81,930 of 193,237 eligible states across 740 dates. A pullback within a rising session can put the midpoint below its recent centre while the bid remains above VWAP. These repeated observations measure disagreement, leaving its predictive value open.

## Forecasting intraday activity

Imagine two five-minute paths with identical opening and closing bids. One hardly moves. The other rallies, crosses a stop and returns. The same closing price can conceal very different risks.

For increments $r_j$ on a specified observation grid, define future realised variation $\mathrm{RV}_{t,h}$ by summing squared increments over the horizon. On that same grid,

$$
\mathrm{RV}_{t,h}=\sum_j r_j^2,\qquad
\left(\sum_j r_j\right)^2=\mathrm{RV}_{t,h}+2\sum_{i<j}r_i r_j.
$$

Opposing moves can cancel in the second expression. **Activity** reports $`\sqrt{\widehat{\mathbb E}_t[\mathrm{RV}_{t,h}]}`$ in index points. It gives neither direction nor an interval with specified coverage.

### Separating time of day from a change in volatility

A burst of trading near the New York open needs a different comparison from the same burst at lunchtime. The [conditional volatility study](notebooks/research/volatility_and_dynamics/conditional_volatility_research.ipynb) estimates typical squared increments from earlier completed sessions by time of day. For the local midpoint models, denote the seasonal expectation for increment $j$ by $a_j$ and set

$$
u_j=\frac{r_j}{\sqrt{a_j}},\qquad
A^+_{t,h}=\sum_{j\text{ in future window}}a_j.
$$

The entire seasonal sum is known at issue.

**One minute.** The model uses an exponentially weighted average of squared standardised one-second midpoint changes. With a 60-second half-life,

$$
q_j=\lambda q_{j-1}+(1-\lambda)u_j^2,\qquad
\lambda=2^{-1/60},\qquad \widehat v_{t,60}=q_j A^+_{t,60}.
$$

**Five minutes.** A heterogeneous autoregressive model for realised variation (HAR-RV) combines trailing windows of $W=60,300,900$ seconds. The same one-minute move can carry different information after a quiet quarter-hour and after sustained turbulence.

Here $u_j$ uses the five-second seasonal profile, while $A^+_{t,300}$ sums one-second seasonal estimates for the target. The forecast is

$$
X_{t,W}=\log\left(\frac{1+\sum_{i=0}^{W/5-1}u_{j-i}^2}{1+W/5}\right),
\qquad
\widehat v_{t,300}=A^+_{t,300}\exp\left(c+\sum_W b_W\widetilde X_{t,W}\right).
$$

The added unit represents one observation at the seasonal level. It keeps the logarithm defined in a quiet window. The tilde denotes standardisation fitted on earlier data. The exponential link keeps the forecast positive. Both local horizons predict **one-second midpoint variation**.

**Fifteen minutes.** A separate estimator uses seasonally adjusted changes in completed one-minute bid closes, with a 15-minute variance half-life. Its activity forecasts use spaced quarter-hour origins. The structural width also has a 15-minute half-life, but it measures the gap from VWAP. Neither quantity can simply replace the scale of a fifteen-minute terminal distribution.

![One-minute and five-minute variation forecasts alongside later realised midpoint variation on 9 July and 31 October 2025](artifacts/research_figures/conditional_volatility/retained_variance_forecast_examples.png)

*The two sessions from the opening figure, now viewed through volatility.* The lower panels show how the fast estimate responds after a shock compared with the slower estimates. Grey records future variation against the time the forecast was issued. Its value became known only at expiry. A spike in the grey line can therefore appear before the shock itself on this axis.

### Which memory worked best?

For positive forecast $v$ and realised variation $Y$, the variance loss used here is $\ell(v,Y)=\log v+Y/v$ (QLIKE). Differentiating its conditional expectation gives $(v-\mathbb E_t[Y])/v^2$. The minimum targets the conditional **mean** of variation. A forecast can improve this loss even if it rarely predicts the correct side of a threshold.

| Horizon | Matched observations | HAR minus fast exponential average | Simultaneous 95% interval, ten-session blocks |
|---|---:|---:|---:|
| 30 seconds | 195,213 | +0.003286 | [0.000828, 0.005743] |
| 60 seconds | 194,797 | +0.000975 | [−0.001841, 0.003791] |
| 300 seconds | 191,477 | −0.008143 | [−0.013609, −0.002677] |

Lower loss wins. The [paired results](artifacts/research_tables/conditional_volatility/conditional_variance_paired_intervals.csv) favoured the fast estimator at 30 seconds, were inconclusive at one minute and favoured HAR at five minutes. Thirty seconds was a research comparison. The displayed price forecasts use one, five and fifteen minutes.

I also tested whether allowing negative and positive shocks to affect future variance differently helped. The asymmetric GJR specification improved on symmetric GARCH in these comparisons. Neither displaced the simple one-second exponential benchmark on the primary loss. Both remain research controls.

A separate [transition diagnostic](artifacts/research_tables/conditional_volatility/forecast_transition_groups.csv) makes the distinction between a mean and an event concrete. It compared future variation with the preceding five minutes after adjusting for the change in seasonality. Among 51,682 five-minute HAR forecasts above 1.25 times that baseline, the mean forecast ratio was **1.421**. The realised mean was **1.227** and the median **1.063**. Only **29.7%** of outcomes exceeded 1.25. This group had elevated average risk, yet a trader betting on expansion every time would have misunderstood the forecast.

## Where could the bid finish?

At a scheduled issue $t$, let $S_t$ be the last admissible bid strictly before issue, $Y_h$ the last admissible bid strictly before expiry, and $\mathcal F_t$ the information available when the forecast is made. The target is a conditional distribution

$$
F_{t,h}(x)=\Pr(Y_h\le x\mid\mathcal F_t).
$$

This changes the question from where previous prices tended to sit around an estimator to where a future bid could finish. The engine uses two approaches because an accurate forecast for one expiry and a coherent forecast across several expiries impose different requirements.

### One empirical distribution over paths

For each earlier, complete, reconciled path $i$, normalise the bid displacement at each horizon by that origin's positive one-minute predictive scale $a_i$. With $N$ equally weighted paths in the effective release,

$$
X_i(h)=\frac{Y_{i,h}-S_i}{a_i},\qquad
\widehat F^P_{t,h}(x)=\frac1N\sum_{i=1}^N
\mathbf1\negthinspace\left\lbrace X_i(h)\le\frac{x-S_t}{a_t}\right\rbrace.
$$

The current bid and scale translate these scenarios back into points. The one- and five-minute forecasts use these empirical endpoints. Each historical row retains its identity across horizons.

Suppose I want the probability that price finishes above the issue bid after one minute but below it after five. I count paths satisfying **both** conditions. Multiplying the two marginal probabilities would assume independence. Resampling the two endpoints separately would lose the very reversals I wanted to measure.

### A dedicated fifteen-minute distribution

For the standalone M15 question, the **Fine direct** model estimates the second moment of the fifteen-minute bid change. Write $P_{60}$ and $P_5$ for variation over the same preceding 900 seconds on minute and five-second grids. A reversal inside one minute can contribute heavily to $P_5$ while barely registering in $P_{60}$.

With base scale $a_t^F$, simpler benchmark scale $b_t$ and earlier calibration release $r$, the [model](docs/research.md#a-dedicated-m15-distribution) uses

$$
x_t=\left(\log b_t,\ \log\frac{P_{60}}{(a_t^F)^2},\ \log\frac{P_5}{P_{60}}\right),
\qquad v_t=(a_t^F)^2\exp(\alpha_r+\beta_r^\top\widetilde x_t).
$$

The release fixes the centring, clipping, fitted coefficients and degrees of freedom. For a Student variable $T_\nu$ with $\nu>2$, the variance is $\nu/(\nu-2)$. To give the bid change variance $v_t$, the model uses

$$
Y_{900}=S_t+\sqrt{v_t\thinspace \frac{\nu_r-2}{\nu_r}}\thinspace T_{\nu_r}.
$$

At equal variance the Student law assigns more probability to sufficiently extreme terminal moves than a Gaussian. The law remains symmetric around the issue bid. A narrowing distribution can make the central cells brighter without adding any upward or downward drift.

The standalone M15 forecast uses Fine direct when ready, otherwise the common empirical endpoint when available. If neither is ready, the row is unavailable. This choice is fixed at issue. Questions involving joint paths keep the path model's own fifteen-minute endpoint.

### How much probability lies between the bands?

Freeze the structural levels at issue. In the [analytical study](notebooks/research/probability/probability_zone_research.ipynb), the illustrative forecast is centred on the bid close $C_t$ with scale $s_{t,h}$. Express the reference offset and structural width in forecast units as $D=(V_t-C_t)/s_{t,h}$ and $R=\sigma_t/s_{t,h}$. With standardised Student cumulative distribution function $G_\nu$,

$$
\Pr(V_t-k\sigma_t\lt Y_h\le V_t+k\sigma_t\mid\mathcal F_t)
=G_\nu(D+kR)-G_\nu(D-kR).
$$

![Conditional terminal probability inside green, orange and red pairs as relative displacement and relative width vary](artifacts/research_figures/boundary_probability/structural_probability_surfaces.png)

*Analytical example with a representative 15-minute shape,* $\nu=6.195$. Read down the centre of the green panel. Price stays at VWAP, so $z_t=0$ throughout. Greater forecast dispersion reduces $R$ for a fixed width. The chance of finishing inside green falls even though the structural reading is unchanged.

More generally, $z_t=-D/R$. A single structural reading fixes a ratio, leaving many possible combinations of offset and width in forecast units. This is why I keep structural distance and prospective probability separate on the display.

### Reading the heatmap

The [probability heatmap](docs/tutorials/06_reading_the_probability_heatmap.md) applies the same subtraction to absolute bid prices. A cell covering $(a,b]$ has mass $F_{t,h}(b)-F_{t,h}(a)$. Adjacent cells allocate an observation on a shared edge exactly once. The visible cells and the two tails sum to one. Changing the bin width changes the mass per cell.

At 10:06 New York time, a five-minute forecast issued at 10:00 has expired. The fifteen-minute row issued at 10:00 still targets 10:15. A fresh fifteen-minute row targets 10:21. Compare their issue times, remaining horizons and price intervals before interpreting a change in brightness. Adjacent bright rows share much of the same market history.

### Did the finer observations improve forecasting?

The continuous ranked probability score compares a forecast CDF $F$ with the step function at the observed bid $y$.

$$
\mathrm{CRPS}(F,y)=\int_{\mathbb R}\left(F(x)-\mathbf1\lbrace y\le x\rbrace\right)^2\thinspace dx.
$$

Its units here are bid points. Lower scores reward concentrating probability near the outcome while penalising misplaced confidence.

The [distribution study](notebooks/research/distributions/dynamic_distribution_research.ipynb) asked whether intraminute variation added information. Across 45,938 matched origins, adding the fine-grid information lowered mean CRPS from 21.4753 to 21.3924. All nine release months favoured the finer model. Its advantage over an alternative that transferred a calibrated variation forecast into terminal dispersion remained inconclusive.

A [second comparison](docs/research.md#did-availability-routing-improve-the-m15-forecast) evaluated the actual choice between the standalone M15 forecast with fallback and the common path. On 46,520 paired outcomes across 184 development sessions, mean CRPS fell from **21.5164 to 21.4397**. The simultaneous ten-session block interval for the difference was **[−0.1212, −0.0321]**. The improvement was modest. Different availability requirements prevent direct comparison of score levels across experiments.

Calibration asks whether events assigned a probability near $p$ occur about a fraction $p$ of the time. I also examine where realised bids fall within their forecast distributions, randomising within jumps of an empirical CDF. An evenly populated histogram overall can still hide poor calibration during volatile periods or on the fallback route. Average score improvements alone leave extreme-tail accuracy open.

## Which level was reached first?

A bid can hit a target, fall through a stop and finish between them. Even a candle that records both extremes can leave their order unknown. For recorded bid $B$ and fixed barriers $L<U$, define

$$
\tau_U=\inf\lbrace u>0:B_{t+u}\ge U\rbrace,\qquad
\tau_L=\inf\lbrace u>0:B_{t+u}\le L\rbrace.
$$

Upper first requires $\tau_U<\tau_L$ and $\tau_U<h$. These are competing risks. If the recorded ordering cannot resolve a tie, that probability stays visible. Together the cumulative first-event probabilities and the probability of surviving without a hit satisfy

$$
I_U(h)+I_L(h)+I_{\mathrm{amb}}(h)+S_0(h)=1.
$$

![Upper-first, lower-first, ambiguous and surviving probability at four frozen barrier distances for the July 2025 release](artifacts/research_figures/prospective_probability/common_path_first_event_incidence.png)

*The [1 July 2025 release](artifacts/research_tables/prospective_probability/common_path_first_event_incidence.csv).* Read the red area vertically at 60 seconds. With barriers one predictive scale either side of the issue bid, the model assigned **42.49%** probability to neither being reached before 60 seconds. At three scales this rose to **97.71%**. Distances use the common M1 path scale, distinct from the solid VWAP bands. The six time cutoffs are unevenly spaced.

A path can eventually reach both sides. If $r_U$ and $r_L$ are the marginal probabilities of reaching each side, inclusion and exclusion give

$$
\Pr(\text{both reached})=r_U+r_L-(1-S_0).
$$

The [path model](docs/research.md#first-passage) retains marginal reaches at 60 and 900 seconds. Five-minute first-event counts cannot recover later touches of the opposite side. Missing quote support is another issue altogether. A gap in the record cannot establish survival.

### Is a band special once we account for distance?

For a fixed one-sided barrier at distance $d$ under zero-drift Brownian motion with accumulated variance $v(h)$, the reflection principle gives a useful control,

$$
\Pr(\tau_d\le h)=2\Phi\left(-d/\sqrt{v(h)}\right).
$$

The factor of two captures paths that crossed and returned. A [separate boundary study](notebooks/research/first_passage/sequential_boundary_research.ipynb) selected the nearest levels strictly above and below price. It compared this continuous benchmark with observed quote paths, scaling distance by variation over the preceding 300 seconds.

Across 46,313 matched structural bid origins, five-minute Brier loss (mean squared reach probability error across the two sides) fell from **0.215062** for the pooled frequency to **0.118213** for Brownian persistence and **0.117751** for empirical paths. Most of the gain came from knowing distance and recent variation. The small additional empirical gain survived the paired comparison. For five-minute structural terminal zones, however, the empirical law assigned zero probability to two realised outcomes. Its log loss was infinite. I retain those failures because silently flooring the probabilities would change the model being evaluated.

Moving boundaries change the event itself. Across 192,388 local Gaussian midpoint origins, five-minute upper reach rose from 78.93% with levels frozen to 90.19% with levels evolving. In only 1.02% of all origins did a level update itself produce the first upper reach. Earlier updates can bring the level closer before a quote crosses it. Future levels belong in the outcome reconstruction, never in the information at entry.

### Why keep two fifteen-minute distributions?

Any bid finishing above a frozen upper barrier must have reached it. The [compatibility study](docs/research.md#can-the-two-m15-laws-be-interchanged) found no violations of the tested reach and survival inequalities across 46,916 primary forecasts and four distances. Yet at one scale the mean total variation between the two three-zone endpoint distributions was about 0.0326.

If joint tables $J,J'$ have terminal marginals $p,q$, summing over the other coordinates and applying the triangle inequality gives

$$
\mathrm{TV}(J,J')\ge\mathrm{TV}(p,q)=\tfrac12\sum_i|p_i-q_i|.
$$

Changing a terminal marginal therefore changes the joint law. Passing bounds does not tell us how to redistribute the path probabilities. The engine keeps the original joint table intact.

## Does a better forecast justify holding a trade?

In a [separate study over 184 sessions in 2025](notebooks/research/entry_discovery/sequential_entry_research.ipynb), I looked at simulated positions **15 seconds after a touch of the local centre or a ghost band**. Given a confirmed fill, an open position and a ready forecast, should I liquidate now or hold until the original target, stop or 60-second expiry?

For each outcome $j$ (target, stop or neither), let $m_j$ be the earlier mean advantage of holding over liquidating in units of the initial scale $s$. The rule estimated

$$
\widehat C_{15}=s\sum_j \widehat p_j(\mathcal F_{15})\thinspace m_j
$$

and liquidated when $\widehat C_{15}\le0$. Holding the class means fixed across forecasts isolates the contribution of the event probabilities. It also limits the rule. Two stops can have different liquidation prices, even at identical estimated stop probabilities.

| Adding local geometry to price information | Result under stressed execution |
|---|---|
| [Forecast of the remaining event](artifacts/research_tables/sequential_entry/ghost_timing_forecast_summary.csv) | Joint log loss fell by **1.938% for longs** and **1.923% for shorts**. |
| [Decision to hold or liquidate](artifacts/research_tables/sequential_entry/ghost_held_liquidation_screen.csv) | All **12** prespecified economic comparisons were inconclusive. [All five policies](artifacts/research_tables/sequential_entry/ghost_held_liquidation_scores.csv) averaged negative net points on both sides among paired known outcomes. |

The test assumed 250 ms latency, half a point of adverse slippage per leg and a half-point round-trip fee. The improved probabilities gave no clear economic advantage. These overlapping positions answer a question about managing existing risk. They cannot be added into an account return or used to justify the initial entry.

## Strategy research philosophy

**Which losses did a filter avoid, and which good trades did it block?** A higher win rate can be an expensive improvement if the filter removes the handful of trades that previously paid for the losing runs.

My [original VWAP model](docs/history.md) classified subsequent behaviour around displacement zones as mean reversion, continuation or neutral under specified rules. Bar-by-bar replay let me inspect what was visible before each decision. The [early overlays](docs/history.md#from-bands-to-a-replayable-observation) and Gaussian ghosts record that stage of the project.

I kept the [automated backtests](notebooks/README.md#automated-vwap) as separate experiments. V1 formalised a continuation setup. V2 added trend health. V3 asked whether a second close improved confirmation. V4 and V4.5 explored routing between rules as conditions changed. The [V5 modular engine](notebooks/backtesting/automated/automated_vwap_v5_modular_engine.ipynb) let me examine skipped signals, risk controls, exits and how much of the result came from letting winners run. Its historical results belong to its own execution assumptions.

### Would I discover this trade without the green line?

[Independent entry research](notebooks/research/entry_discovery/entry_discovery.ipynb) starts from observable market states, including times when price touches no boundary. One idea was to distinguish a rise **followed by widening** from widening **followed by a rise**. Both can end at the same price and width.

Take 61 consecutive five-second midpoint and local width observations. For positive variation $q=\sum_{j=1}^{60}(\Delta M_j)^2$ and positive widths, set $x_j=(M_j-M_0)/\sqrt q$ and $y_j=\log(d_j/d_0)$. The signed area between the path and its closing chord is

$$
A=\frac12\sum_{j=1}^{60}(y_{j-1}x_j-x_{j-1}y_j).
$$

A rise followed by widening gives negative area in the simple two-leg case. Reversing that sequence gives positive area. I tested whether the component left after projecting out existing predictors improved forecasts of executable long and short payoffs.

The [area experiment](notebooks/research/entry_discovery/historical_entry_research.ipynb) changed 15,307 of 185,202 usable scheduled decisions across 709 forward development dates. On 649 mutually complete dates, average time in positions rose by about 19 minutes per date and net performance **fell by 3.870 points per date** relative to the same model without area. Sixty paired dates remained unknown. None of the [seven economic comparisons](artifacts/research_tables/historical_entry/area_economics.csv) passed. The statistic captured something different about the path. That was insufficient reason to trade it.

## Strategy Lab and the cost of taking a trade

[Strategy Lab](notebooks/backtesting/strategy_lab.ipynb) carries forward the historical simulation work with a narrower ordinary rule set. **S - Directional green hold** returns to the opening example. A qualifying approach from outside green touches the previously visible first structural level and closes back on the approach side in that first contact minute. Upper green gives the long case and lower green its mirror. The episode must rearm before another opportunity qualifies. Three adjacent candles touching green can represent one entry.

This structural rule runs independently of the heatmap. The full decision window is 09:30–13:54 New York time, inclusive. Earlier data establish context and later quotes allow liquidation.

### From a signal to a payoff

The ordinary simulation offers 29/58 or 36/72 point stop/target distances and a 60-minute expiry from decision. It uses ordered historical bid and ask quotes, 250 ms assumed latency per order, half a point of adverse slippage per leg and zero commission. With $A$ denoting ask, $B$ bid and $\delta=0.5$, for resolved unit trades using executable quotes before slippage,

$$
\Pi_{\mathrm{long}}=B_{\mathrm{out}}-A_{\mathrm{in}}-2\delta,\qquad
\Pi_{\mathrm{short}}=B_{\mathrm{in}}-A_{\mathrm{out}}-2\delta.
$$

The spread already enters through the quote sides. A trigger submits an exit whose eventual fill can differ from the trigger price. A known stop followed by missing liquidation quotes can leave the cause identified and the payoff unknown.

**Every eligible signal** evaluates qualified opportunities in isolation. The chronological account allows one position and can reserve capacity for a pending order. A [second genuine signal](docs/tutorials/04_understanding_backtest_results.md#follow-a-second-qualifying-entry) during the first trade remains visible in the isolated results. Adding both outcomes to equity would assume simultaneous exposure. An unknown account date breaks the reported equity segment, so the largest observed segment drawdown cannot establish continuous drawdown across missing dates.

### Was it worth waiting for another close?

A separate 2022–2024 [corridor recovery experiment](artifacts/research_tables/historical_entry/confirmation_attribution.csv) compared immediate entry $I$, unconditional one-minute delay where supported $D$, and a second confirming close $C$. All three kept the first recovery's original deadline. The later entries had 59 minutes left. Writing $P$ for net account points per date separates the cost of delay, including repricing and reduced holding time, from the effect of filtering.

$$
P^C-P^I=(P^D-P^I)+(P^C-P^D).
$$

With 29/58 brackets across 690 complete paired dates, delay cost **1.352 points per date**. Filtering and changed inventory added **1.824**, leaving **+0.472**. Fifty dates remained unknown. Both [simultaneous lower bounds](artifacts/research_tables/historical_entry/structural_screen.csv) were negative. The wider bracket reversed the sign of the estimated improvement. The result gave no basis for adopting confirmation.

### What did the occupied account miss?

An exploratory S filter required the five previous closes to lie in their respective directional green–orange corridors. With 29/58 exits on 718 common complete dates, the [account comparison](artifacts/research_tables/historical_entry/s_quality_daily.csv) improved by 1,224.61 points relative to broad S.

| Source of the difference | Trades | Net contribution in points |
|---|---:|---:|
| Later trades freed by earlier decisions | 319 | +690.16 |
| Trades declined directly, in aggregate | 1,160 | +366.45 |
| Other broad-account trades displaced by changed exposure | 25 | +168.00 |

**About 56% of the improvement came from trades that became available later.** Yet the filtered account averaged **−0.2742 points per common date against cash** and [failed the joint test](artifacts/research_tables/historical_entry/s_quality_screen.csv). This retrospective attribution motivates studying the value of waiting. The filter is a research comparison outside the ordinary controls.

## How I judge the evidence

The 2025 geometry and forecast work used 60 initial sessions and 184 chronological scoring sessions. Earlier completed sessions supplied the applicable profiles and fitted releases. Issuing a forecast, later observing its outcome and obtaining an executable fill have different data requirements. Restricting the score to resolved outcomes can change the population. A stricter two-second quote-support check can exclude periods present under the primary five-second convention.

Overlapping forecasts share price paths. I compare models on common observations and resample paired sessions in blocks, keeping within-day dependence intact. The historical confirmation study drew 4,000 circular resamples per block length (five and ten dates). The maximum standardised error across the declared comparisons determined simultaneous lower bounds. Both lower bounds had to exceed zero against cash or 1.5 points per date for incremental gains, with at least 40 complete and 40 informative dates. Repeated model selection on familiar history still risks overfitting.

For reproduction, follow the [study populations and access restrictions](docs/research.md#reproduction-boundaries) and [original source register](notebooks/README.md#original-source-and-reproduction). Exact revisions, cell identities, authorised observations and calibration releases matter. The separate entry programme keeps selection and evaluation dates closed to discovery. Protected July–November 2026 observations remain excluded. No independently validated profitable strategy has been established.

## Future research

How much is another observation worth when the trade may disappear? I want to study optimal stopping and stochastic control for entry, exit and dynamic risk management. A possible finite-horizon Bellman equation is

$$
V_t(x,q)=\max_{a\in\mathcal A(x,q)}
\mathbb E_t\negthinspace\left[r_t(x,q,a)+V_{t+1}(X_{t+1},Q_{t+1})\right].
$$

Here $x$ describes observable market conditions, $q$ includes inventory and pending commitments, and $r_t$ accounts for immediate net reward. Waiting preserves the option to enter. Holding consumes capacity. I would estimate continuation values numerically on earlier paths and test the resulting policy on later dates, charging execution costs and enforcing terminal liquidation.

A continuous-time extension would require defensible Markov dynamics. For an undiscounted stopping problem with immediate liquidation value $g$, no running reward and a controlled diffusion with generator $\mathcal L^a$, a candidate Hamilton–Jacobi–Bellman obstacle problem is

$$
\max\left\lbrace g-V,\ \partial_t V+\sup_a\mathcal L^a V\right\rbrace=0,
\qquad V(T,\cdot)=g(T,\cdot).
$$

The stopping region has $V=g$. Whether a diffusion can represent discrete quotes, spread changes and delayed fills well enough to justify this approximation remains open.

Planned Strategy Lab work includes saved strategies, configurable entries and risk management, concurrent positions, strategy comparisons, Monte Carlo analysis and chronological walk-forward evaluation.

## Windows setup

With [permission to use the model](LICENSE), start offline and leave MT5 closed. Install 64-bit Python 3.11 or 3.12 on Windows x64 and VS Code with its Python and Jupyter extensions.

Choose **Code → Download ZIP** on this branch, extract it and open the folder containing `requirements-inspection.txt` in VS Code. In a new PowerShell terminal run the setup once, substituting `-3.12` for Python 3.12.

~~~powershell
py -3.11 -m scripts.adaptive_runtime --setup-notebook
~~~

After **Setup complete**, open [Live Trading](notebooks/live/live_trading.ipynb), select the project's `.venv` kernel and **Run All**. In section 2 choose **Development diagnostics → Offline demo**. Press **Start model** in section 4 and inspect the synthetic heatmap in section 5. Press **Stop** and wait for **STOPPED**.

| Task | Guides |
|---|---|
| Set up or recover | [Installation](docs/tutorials/01_installation.md) · [Configuration and calibration](docs/offline_setup.md) · [Troubleshooting](docs/tutorials/08_troubleshooting.md) |
| Prepare historical sessions | [Data Fetcher](notebooks/data/data_fetcher.ipynb) · [Matching M1 candles with bid/ask ticks](docs/tutorials/02_downloading_historical_data.md) |
| Test a trading hypothesis | [Run Strategy Lab](docs/tutorials/03_running_a_backtest.md) · [Interpret the results](docs/tutorials/04_understanding_backtest_results.md) |
| Read the model | [Live Trading](docs/tutorials/05_running_the_live_model.md) · [Heatmap](docs/tutorials/06_reading_the_probability_heatmap.md) · [MT5 overlay](docs/tutorials/07_understanding_the_overlay.md) · [Market context](docs/tutorials/09_interpreting_market_information.md) |

The historical calendar admits 740 dates in 2022–2024. Downloads require supported FTMO timestamp conventions and available history. Market data stay local.

If Live is **LOCKED**, stay offline. Instrument, observation, timestamp and calibration checks apply. Independent operational acceptance remains open. Predictive performance across providers is unverified.

## License

Copyright © 2026 Michael Morgante. **All Rights Reserved.** Use or redistribution requires a [prior written licence agreement](LICENSE).
