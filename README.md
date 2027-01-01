# Adaptive VWAP Probability Band Engine

**Michael Morgante** · Intraday quantitative research on US100.cash · Python, Jupyter and MetaTrader 5

[Windows setup](#windows-setup) · [Practical tutorials](docs/tutorials/README.md) · [Mathematics](docs/research.md) · [Empirical findings](docs/research.md#empirical-findings) · [45 notebooks](notebooks/README.md) · [Model history](docs/history.md)

**When price comes back inside a band, how much did the market actually reverse?** A moving reference can close most of the gap itself. This project separates the movement of price from the movement of the bands, estimates distributions for future bid prices and tests what a trader could have executed on historical quotes.

The engine combines a session VWAP, a faster local estimator, a probability heatmap and a historical simulator. The offline demonstration uses synthetic prices. Connected monitoring requires separate approval. The notebooks send no orders, and the research has established no independently validated profitable strategy.

## Start here

| I want to… | Open | First useful result |
|---|---|---|
| See the model without an MT5 account | [Live Trading](notebooks/live/live_trading.ipynb) · [Offline demo](docs/tutorials/05_running_the_live_model.md#first-run-offline) | Select an M15 forecast and read its issue time, expiry and bid price intervals. |
| Prepare my own historical data | [Data Fetcher](notebooks/data/data_fetcher.ipynb) · [Data guide](docs/tutorials/02_downloading_historical_data.md) | Verify a matching day of M1 candles and ordered bid/ask quotes. |
| Run a historical simulation | [Strategy Lab](notebooks/backtesting/strategy_lab.ipynb) · [One-day walkthrough](docs/tutorials/03_running_a_backtest.md) | Compare every eligible opportunity with the orders a one-position account could submit. |
| Review the scientific work | [Research guide](docs/research.md) · [Notebook index](notebooks/README.md#mathematical-research) | Follow a definition through its implementation, comparison population and recorded results. |

**First installation?** Read the [licence](LICENSE) and use the [Windows setup below](#windows-setup). For authorised users, the offline demo needs neither Git nor market data. GitHub displays notebook previews. Run the interactive controls locally in VS Code.

## What changed when the bands became local?

Two intervals can contain roughly the same fraction of observations while describing very different price ranges. On **185,952 matched midpoint observations across 184 sessions**, the original Gaussian construction covered 91.83% at the nominal 90% level with a mean width of 202.36 points. A faster local Gaussian covered 90.78% with a mean width of 22.29 points.

![Six historical band constructions compared on common midpoint observations. The first and fifth show similar coverage with very different widths and interval scores.](artifacts/research_figures/adaptive_boundary/matched_geometry_comparison.png)

*Historical research on 2025 development data.* Compare the first and fifth bars in each panel. The original minute geometry was translated to a common midpoint convention. The right panel penalises both excessive width and misses. This experiment measures where observations fell relative to previously visible levels. It says nothing by itself about the chance of a bounce.

[Study and matched comparison](notebooks/research/reference_geometry/adaptive_boundary_research.ipynb) · [Interval score and uncertainty](docs/research.md#what-changed-when-the-ghost-became-local) · [How the original Gaussian ghost worked](docs/history.md#the-original-gaussian-ghost)

## From a benchmark to a forecast

The project grew out of the treatment of TWAP and VWAP in stochastic control and algorithmic trading at King's College London. In continuous time, write $S_t$ for price and $v_t$ for the rate of trading volume. Time weighting gives every instant the same importance. Volume weighting gives more weight to periods with greater activity.

$$
\mathrm{TWAP}_T=\frac{1}{T}\int_0^T S_t\,dt,\qquad
\mathrm{VWAP}_T=\frac{\int_0^T S_t v_t\,dt}{\int_0^T v_t\,dt}.
$$

The implementation works in discrete time with broker observations. It uses **tick volume** as an activity measure. This distinction matters when comparing the result with an execution benchmark computed from exchange trade sizes.

### 1. Structural bands on completed minutes

For each completed M1 bid candle, form the typical price $u_i=(H_i+L_i+C_i)/3$ and weight $w_i=\max(v_i,1)$, where $v_i$ now denotes the candle's tick volume. With $a$ the start of the current accumulation,

$$
V_i=\frac{\sum_{j=a}^{i}w_j u_j}{\sum_{j=a}^{i}w_j},\qquad
V_i-V_{i-1}=\frac{w_i}{\sum_{j=a}^{i}w_j}(u_i-V_{i-1}).
$$

The second identity holds within an accumulation. It explains why an identical price innovation moves the reference less after a busy morning. The engine measures the scale of displacement from this evolving reference with a separate recursion.

$$
Q_i=\rho Q_{i-1}+(1-\rho)(C_i-V_i)^2,\qquad
\rho=2^{-1/15},\qquad D_i=\max(\sqrt{Q_i},10^{-10}).
$$

The first squared residual seeds $Q$. After 15 minute updates, half the weight of the earlier squared state remains. The blue reference and the six solid levels $V_i\pm kD_i$ for $k=1,2,3$ update in steps. Green, orange and red denote distance in units of this running RMS. A green touch carries no fixed reversal probability.

| New York time | What happens |
|---|---|
| 07:30 | Earlier observations begin building context. |
| 09:00 bar open | The first minute of the new VWAP accumulation begins. |
| 09:01 | The anchor candle completes. The VWAP sums restart with this candle while the warmed width retains its memory. |
| 09:30 to before 14:00 | Approved provisional display window, subject to source, freshness and activation checks. |
| 09:30–13:54 inclusive | Full entry window for the ordinary historical simulation. Later quotes allow positions to exit. |

[Structural estimator](src/adaptive_geometry.py) · [Session clocks](docs/research.md#information-and-clocks) · [Read the overlay](docs/tutorials/07_understanding_the_overlay.md)

### 2. Local ghost levels on a five-second clock

The local state uses the midpoint $M_j=(\mathrm{bid}_j+\mathrm{ask}_j)/2$. The centre $G_j$ responds on a shorter clock, and the innovation $e_j$ uses the previously available centre.

$$
G_j=G_{j-1}+\frac{1}{13}(M_j-G_{j-1}),\qquad
e_j=M_j-G_{j-1}.
$$

The centre has a 60-second mean observation age under regular sampling. After warm-up and seeding, the local residual RMS $d_j$ uses a 60-second half-life. Interruptions in quote support restart local readiness. The completed-minute estimator has its own state.

When ready, the local levels take the form $G_j+d_j m_{p,r}$. **EMP** uses the empirical residual multipliers from an eligible earlier release $r$. **GAUSS** identifies a raw Gaussian fallback if that release is missing. Without a ready state the levels are unavailable.

| Ghost pair | Lower and upper quantiles | Nominal central occupancy |
|---|---|---:|
| Green | 15th and 85th | 70% |
| Orange | 5th and 95th | 90% |
| Red | 0.5th and 99.5th | 99% |

**Return to the opening question.** Across 29,384 supported historical outcomes following contacts with the empirical local 90% levels, the mean signed gap to the centre contracted by **6.2528 points** over 60 seconds. Price retraced by **0.1218** points on average. Movement of the centre accounted for the remaining **6.1310** points. Measuring the gap alone would have attributed most of that apparent recovery to the wrong source.

[Price and centre decomposition](docs/research.md#did-price-actually-retrace) · [Occupancy calibration](src/adaptive_occupancy.py) · [Interpret expansion and disagreement](docs/tutorials/09_interpreting_market_information.md)

### 3. Probability of a future bid price

A heatmap row fixes the issue time $t$, the available information $\mathcal F_t$ and the expiry $t+h$. Let $Y_h$ denote the last admissible bid strictly before expiry. For an interval $(a,b]$ the displayed probability is

$$
\Pr(a<Y_h\le b\mid\mathcal F_t)=F_{t,h}(b)-F_{t,h}(a).
$$

Interior bins and the two tails sum to one. Changing the visible price range leaves the underlying forecast intact. A five-point bin and a ten-point bin can have different brightness simply because they cover different ranges.

| Horizon | Distribution used |
|---|---|
| M1 and M5 | Endpoints of the same sample of earlier, reconciled and rescaled bid paths. |
| M15 · Standalone router | A dedicated Student distribution when ready, otherwise the empirical path endpoint when available. If neither is ready, the row is unavailable. |
| M15 · Common-path | The 15-minute endpoint from those same paths. This preserves their dependence for joint questions. |

**Example.** At 10:06 New York time, the M5 forecast issued at 10:00 has expired. The M15 issued at 10:00 still targets 10:15. A fresh M15 at 10:06 targets 10:21. These forecasts overlap, so a sequence of bright rows should not be counted as independent confirmations.

The activity readout measures the square root of forecast realised variation. A price can move a long way and return to its starting point, producing high activity and almost no terminal displacement.

[Read a heatmap](docs/tutorials/06_reading_the_probability_heatmap.md) · [Distribution derivations](docs/research.md#terminal-forecasts) · [Terminal routing](src/adaptive_terminal.py)

### 4. Touch, first passage and execution

A bid can cross an upper barrier, fall through a lower one and finish between them. The endpoint lies inside the interval. Both barriers were reached. The upper one came first. A candle showing only the high and low may leave that order unknowable.

The [ordered path model](src/adaptive_path_query.py) keeps separate probabilities for upper first, lower first, ambiguous first and survival without a hit. These exhaust the first-event outcomes. Marginal probabilities of hitting each side can overlap. The [first-passage research](notebooks/research/first_passage/first_passage_research.ipynb) examines the further conditions required to turn an event into an executable payoff.

## What the evidence supports

| Research question | Recorded finding | Interpretation |
|---|---|---|
| Did the standalone M15 route improve the distributional forecast? | On 46,520 paired outcomes, mean continuous ranked probability score fell from 21.5164 to 21.4397 bid points, a 0.3563% reduction. | A modest improvement on the 2025 development population. Lower scores are better. This percentage is a loss reduction, not a return. |
| How sensitive was that estimate to dependence? | The paired difference was −0.0767 points. The simultaneous interval using ten-session blocks was [−0.1212, −0.0321]. | Resampling sessions together accounts for clustering under the study design. Repeated model selection still limits generalisation. |
| Did a separate volatility-adjusted policy justify taking risk? | In the comparison of policy J with cash, 59 of 60 discovery dates were complete, one remained unknown and only 25 were informative. The mean difference was −20.2856 points per complete date. | The policy failed its economic criteria. This was a separate research experiment with its own rules and population. |

The M15 comparison used [matched losses](artifacts/research_tables/prospective_probability/m15_route_scores.csv) and [paired intervals](artifacts/research_tables/prospective_probability/m15_route_intervals.csv). Only information available at issue could select the route. Of 46,916 primary issues, 396 lacked a resolved outcome. Keeping [issuance and outcome support](artifacts/research_tables/prospective_probability/m15_route_support.csv) separate prevents later missing labels from deciding which model would have been used.

The [conditional payoff study](notebooks/research/execution_and_payoffs/conditional_payoff_research.ipynb) reports the account test in [its own diagnostics](artifacts/research_tables/conditional_payoff/scale15_primary.csv). Forecast quality, direction, barrier order and realised account value require separate tests.

## Running a historical backtest

Strategy Lab is the current starting point for historical simulation. Its ordinary **S - Directional green hold** rule tests a structural approach, contact with the prior green level and a qualifying close in the contact minute. Several candles near a band can form a single episode. The rule uses the structural observations independently of heatmap colour.

1. **Choose a data source.** Use [Data Fetcher](docs/tutorials/02_downloading_historical_data.md) for shared history. If you already have compatible [paired UTC files](docs/tutorials/03_running_a_backtest.md#route-b-paired-csv-files), go straight to Strategy Lab.
2. **Choose one verified date.** In [Strategy Lab](notebooks/backtesting/strategy_lab.ipynb), select the project kernel and **Run All**. Choose **Shared history** or **Paired CSV folder...** under **Dataset**, then **Load dates**. Set **From** and **Through** to the same date.
3. **Run the baseline.** Choose **S - Directional green hold**, **36 / 72 points**, **Both** and the full **09:30–13:54** entry window. Select **Run backtest**. The other available bracket is **29 / 58 points**.
4. **Read the report.** Start with complete, unavailable and flat dates. Compare the account with **Every eligible signal**. Check filled, unfilled and unknown outcomes before interpreting points or drawdown.

The simulator uses historical bid/ask quotes, 250 ms execution latency, 0.5 points of adverse slippage per leg, zero commission and a 60-minute expiry from the decision. The spread enters through the quoted sides. A trigger price and a fill price can differ.

**What happens to a second signal?** If a position is open at 09:52, a genuinely new eligible proposal at 09:52 receives its own isolated evaluation. The one-position account records it as blocked by occupancy. Adding isolated points together would ignore simultaneous exposure and the order of realised losses. [Follow the worked example](docs/tutorials/04_understanding_backtest_results.md#follow-a-second-qualifying-entry).

Use the first session to check the workflow. If you change a bracket or window after inspecting results, count those dates as development data. Record the alternatives tried, freeze the rule and assessment criteria before a separately authorised independent evaluation, and preserve unsuccessful runs.

[Simulation implementation](scripts/strategy_simulation.py) · [Execution assumptions](src/strategy_execution.py) · [Reading results](docs/tutorials/04_understanding_backtest_results.md) · [Twelve registered research presets and their prerequisites](docs/offline_setup.md#optional-registered-research)

## Research notebooks and reproduction

The [notebook index](notebooks/README.md) organises all 45 notebooks by purpose and subject. For a technical review, start with the question closest to your own work.

| Area | Suggested reading |
|---|---|
| Reference estimation and sampling | [Reference motion](notebooks/research/reference_geometry/reference_estimation_research.ipynb) · [High-frequency observations](notebooks/research/volatility_and_dynamics/high_frequency_research.ipynb) |
| Conditional distributions | [Dynamic distributions](notebooks/research/distributions/dynamic_distribution_research.ipynb) · [Conditional volatility](notebooks/research/volatility_and_dynamics/conditional_volatility_research.ipynb) · [Probability zones](notebooks/research/probability/probability_zone_research.ipynb) |
| Path dependence and calibration | [Stochastic boundaries](notebooks/research/first_passage/stochastic_boundary_research.ipynb) · [Chronological regime evaluation](notebooks/research/market_regimes/market_regime_chronological_evaluation.ipynb) |
| Decisions and execution | [Entry discovery](notebooks/research/entry_discovery/entry_discovery.ipynb) · [Structural benchmark](notebooks/research/execution_and_payoffs/structural_strategy_benchmark_research.ipynb) |
| Integrated model | [Architecture and research decisions](notebooks/research/reference_geometry/adaptive_architecture_research.ipynb) · [Implementation and evidence guide](docs/research.md) |

The 2025 development studies have different populations. The geometry and forecast comparisons above used 60 initial sessions and 184 scoring sessions. The entry programme has its own discovery, engineering, selection and evaluation partitions. Selection and evaluation remain closed to discovery. Prior work examined part of 2026. Preserve all current restrictions, including the protected July–November 2026 observations.

Read the [population and access notes](docs/research.md#reproduction-boundaries) and [original source register](notebooks/README.md#original-source-and-reproduction) before attempting reproduction. A relocated notebook can explain a study while its numerical run still requires a specific earlier revision, file path, cell fingerprint, release and authorised archive. Keep those original identities and caches intact.

## Earlier models and screenshots

The project began with session references, displacement zones and bar-by-bar replay. The [original Gaussian ghost](docs/history.md#the-original-gaussian-ghost) used 20 eligible minute gaps around the structural reference. Today's local Gaussian fallback uses a different clock, centre and residual scale.

[Automated VWAP V1–V5](notebooks/README.md#automated-vwap) explored continuation rules, trend filters, confirmation, routing and exit management. The [V5 modular engine](notebooks/backtesting/automated/automated_vwap_v5_modular_engine.ipynb) retains its configuration experiments and skipped-signal diagnostics. Strategy Lab is the intended successor for historical simulation. Its ordinary workflow covers a narrower rule set.

<details>
<summary>Historical MT5 overlays · volume spike and full-band views</summary>

The earlier interface put zone, trend-health and probability labels alongside the session reference. These images document that interface. See the [current overlay guide](docs/tutorials/07_understanding_the_overlay.md) for the present controls and legend.

![Historical MT5 chart with an intraday volume spike, session reference and older trend-health panel](docs/images/mt5-live-overlay-volume-spike.png)

![Historical full-band MT5 view showing the wider envelope around the session reference](docs/images/mt5-full-bands-view.png)

</details>

<details>
<summary>Historical V5 Base 2 experiment · comparison and risk diagnostics</summary>

Read the comparison and risk tables together. The original units of initial risk depend on the historical strategy, management settings and data. These images document an earlier experiment. They cannot establish performance of the adaptive engine or the current Strategy Lab account.

![Historical V5 Base 2 comparison across datasets](docs/images/comparison_table_2_safe.PNG)

![Historical V5 Base 2 losing runs and drawdown diagnostics for the corresponding datasets](docs/images/comparison_table_2_risk.PNG)

</details>

[Model history](docs/history.md) · [Earlier research and configuration notes at their original revision](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/1484b65b877b542b793197e911eb874f6585e52b/README.md)

## Windows setup

The following steps are for users with permission under the [project licence](LICENSE). Start with the synthetic demonstration. Leave MT5 closed. You can verify the installation and explore the interface without a broker account, personal archive or calibrated release.

### 1. Open the complete project

1. Install **64-bit CPython 3.11 or 3.12** on Windows x64. Install **Visual Studio Code** and its **Python** and **Jupyter** extensions.
2. On the GitHub revision containing this guide choose **Code → Download ZIP**. Use **Extract All** in a short, writable location such as `C:\Projects\VWAP`. If you already have the complete checkout, use its existing folder.
3. In VS Code choose **File → Open Folder**. Open the inner folder containing `README.md`, `src`, `scripts`, `notebooks` and `requirements-inspection.txt` together. Opening a single notebook inside the ZIP will leave its dependencies unavailable.
4. Choose **Terminal → New Terminal** and select PowerShell. Check the folder and installed Python versions.

~~~powershell
Test-Path .\requirements-inspection.txt
py -0p
~~~

The first command should print `True`. If it prints `False`, check whether the extracted folder contains another project folder. The second command should list the Python version you intend to use.

### 2. Install the notebook environment once

For a fresh copy with Python 3.11 run

~~~powershell
py -3.11 -m scripts.adaptive_runtime --setup-notebook
~~~

For Python 3.12 use this command instead

~~~powershell
py -3.12 -m scripts.adaptive_runtime --setup-notebook
~~~

Run only the command matching your installed version. The installer creates `.venv` inside the project, installs the notebook dependencies and checks imports, time zones, writable storage and the project inventory. It needs access to a package index or configured local wheels. Wait for **Setup complete**. Manual environment activation and PowerShell policy changes are unnecessary.

If this copy already has a working `.venv`, skip installation. If the first install was interrupted, use [existing installation recovery](docs/offline_setup.md#existing-installation-and-troubleshooting). Keep research dependencies separate.

### 3. Select the kernel and see the first heatmap

1. Open [`notebooks/live/live_trading.ipynb`](notebooks/live/live_trading.ipynb). Choose **Select Kernel → Python Environments** and select the interpreter ending in this project's `.venv\Scripts\python.exe`. If needed, choose **Select Another Kernel** first.
2. Click **Run All** once. Inspect **Installation details and calibration availability** in section 1. The Live control can show **LOCKED** while the offline demonstration remains available.
3. In section 2 expand **Development diagnostics**. Choose **Offline demo**. Confirm that the interface identifies the prices as invented.
4. Skip the MT5 instructions in section 3. In section 4 leave **Demo NY** on **Automatic** and **Isolated offline MT5 preview** off. Click **Start model**.
5. Look for **RUNNING**, a synthetic source label and forecast rows in section 5. Choose **M15**, then **M5**. Check how the expiry changes. Expand **Details / Activity, history, routes and tails** to inspect a price interval.
6. Press **Stop** once and wait for **STOPPED** before closing the kernel. On your next visit open the same folder, select the same kernel and use **Run All**.

[Installation walkthrough](docs/tutorials/01_installation.md) · [Demo controls and late starts](docs/tutorials/05_running_the_live_model.md) · [Troubleshooting](docs/tutorials/08_troubleshooting.md)

### 4. Prepare history only if you want to backtest

Market files stay local. The admitted historical calendar contains **740 eligible sessions across 2022–2024**. The quarantines on 18 March 2022 and 25 May 2023 remain in force. Availability on a particular server can vary.

Open [Data Fetcher](notebooks/data/data_fetcher.ipynb) and select **Run All** to prepare the controls offline. For existing shared history choose the external tick folder and **Check coverage**. For a separately authorised MT5 download, the historical acquisition route requires the supported FTMO timestamp convention. **Download missing** can request both candles and ticks and reuse compatible files. For one complete day look for **1 / 1 validated pairs** and **Issues: 0**.

- **Ticks** use the external folder you select. Keep each source separate.
- **M1 candles** use Git-ignored local storage under `data/strategy_lab/US100.cash/NY/M1/`.
- **Compatible paired UTC files** can go directly into Strategy Lab. Select **Paired CSV folder...** before entering the folder that contains `dataset.json`.

See [storage, recovery and coverage](docs/tutorials/02_downloading_historical_data.md) and [the backtest walkthrough](docs/tutorials/03_running_a_backtest.md). Keep raw quotes, local preferences, credentials and runtime journals out of Git.

### 5. Connected monitoring requires separate approval

The [canonical MT5 indicator](mql5/VWAP_Adaptive.mq5) displays published state on the US100.cash M1 chart. The live notebook supports automatic source identification, manual terminal selection and persistent local preferences. The actual instrument, quote stream, bid candles, timestamp convention and calibration must pass their checks. Predictive performance across providers remains unverified.

The frozen prospective candidate remains subject to temporary activation controls. A working demo, a recognised terminal or a complete ZIP cannot authorise monitoring. If the interface shows **LOCKED**, stay offline. For an approved installation follow the [indicator setup](docs/offline_setup.md#mt5-indicator) and [operating guide](docs/offline_setup.md#4-operating-after-approval). A stale or unacknowledged display is unavailable.

If a calibration file is missing or contains only a Git LFS pointer, consult [ZIP and calibration checks](docs/offline_setup.md#zip-and-calibration-status). The synthetic demo can operate independently. Calibrated use requires the matching authorised release and successful integrity checks.

## Limitations and future work

Independent Windows installation, historical acquisition, simulation, indicator rendering and connected monitoring require separate acceptance evidence. A successful technical test cannot establish predictive or economic performance. Historical labels depend on observation quality, spread and execution assumptions. Consecutive forecasts and trading opportunities can share much of the same price path.

Future research includes independent entry discovery, additional structural and ghost mechanisms, optimal stopping and stochastic control. Planned Strategy Lab work includes a wider interface redesign, saved configurations, configurable risk and management, concurrent positions, strategy comparisons, Monte Carlo analysis and walk-forward evaluation. These remain future objectives.

## License

Copyright © 2026 Michael Morgante. **All Rights Reserved.** The [LICENSE](LICENSE) sets out the prior written licence requirement and how to request permission. Repository visibility does not grant permission to use or redistribute the code.
