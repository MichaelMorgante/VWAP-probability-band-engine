# How the VWAP model evolved

[Project](../README.md) · [Mathematics and evidence](research.md) · [All notebooks](../notebooks/README.md) · [Tutorials](tutorials/README.md)

The original overlay made a visual question easy to ask. **What happens when price reaches a band?** Trying to answer it exposed several different questions. Was the band already visible? Did price return, or did the reference catch up? Could an order have filled? Would the account have been free to take it?

The older notebooks preserve the experiments that gave rise to these distinctions. For a first run today, open [Live Trading in offline mode](tutorials/05_running_the_live_model.md#first-run-offline) or [Strategy Lab](tutorials/03_running_a_backtest.md). To inspect the original modular backtester, go directly to [Automated VWAP V5](../notebooks/backtesting/automated/automated_vwap_v5_modular_engine.ipynb).

## From bands to a replayable observation

The [early probability-band study](../notebooks/backtesting/historical/backtest_research.ipynb) organised price around VWAP and time-weighted references. It related displacement zones and market context to later mean-reversion, continuation and neutral labels. Each label depended on the experiment's horizon, reference and event definition. An old panel's mean-reversion percentage therefore answers a different question from the probability in a current heatmap cell.

[Python replay](../notebooks/backtesting/historical/replay_python.ipynb) and the [live-engine parity study](../notebooks/backtesting/historical/live_engine_parity_backtest.ipynb) address reconstruction. To ask whether a candle touched a level that a user could have seen, compare it with the level published before that observation. Using the same candle's close to set the tested boundary can let the outcome move the target.

The earlier [overlay with a volume spike](images/mt5-live-overlay-volume-spike.png) and [full-band view](images/mt5-full-bands-view.png) show historical interfaces. Their panels, labels and colours belong to those versions. For the current indicator see the [overlay guide](tutorials/07_understanding_the_overlay.md).

## The original Gaussian ghost

The [V2 ghost study](../notebooks/research/reference_geometry/ghost_band_research.ipynb) explored a second set of levels alongside the solid steps. It is distinct from the automated V2 strategy below. The earlier minute construction measured completed bid closes against the previously visible VWAP. Once 20 eligible gaps had accumulated after the anchor, it used

$$
d_j^{\mathrm{old}}=\sqrt{\frac1{20}\sum_{i=j-19}^{j}(C_i-V_{i-1})^2},
\qquad L_{p,j}^{\mathrm{old}}=V_j+d_j^{\mathrm{old}}\Phi^{-1}(p).
$$

The anchor candle itself was excluded from the new gap history. The gap used the previous reference, while the new snapshot was centred on the updated VWAP. The [comparison study, `2](../notebooks/research/reference_geometry/adaptive_boundary_research.ipynb) preserves the construction and explains how bid-based and midpoint-based versions were compared.

The present ghost has its own midpoint centre, five-second clock and residual scale. Its **GAUSS** fallback shares the use of normal quantiles with the early construction. It does not recreate the original minute estimator. **EMP** uses earlier empirical residual quantiles. Read the [matched comparison](research.md#what-changed-when-the-ghost-became-local) before comparing coverage across versions.

## Turning a discretionary idea into a rule

The [execution research notebook](../notebooks/backtesting/automated/automated_execution_research.ipynb) asks how to translate a visual continuation setup into repeatable decisions. The table follows the development sequence. Each version needs to be judged under its own assumptions.

| Notebook | Question explored |
|---|---|
| [V1](../notebooks/backtesting/automated/automated_vwap_v1.ipynb) | Can a green reclaim or rejection define a repeatable continuation baseline? |
| [V2](../notebooks/backtesting/automated/automated_vwap_v2.ipynb) | How does adding Adaptive Trend Health change which baseline signals qualify? |
| [V3](../notebooks/backtesting/automated/automated_vwap_v3.ipynb) | What changes if confirmation requires a second close? |
| [V4](../notebooks/backtesting/automated/automated_vwap_v4.ipynb) | Can a regime selector route between continuation modules? |
| [V4.5](../notebooks/backtesting/automated/automated_vwap_v4_5.ipynb) | What changes if the selector also applies conditional trend-health filtering? |
| [V5 modular engine](../notebooks/backtesting/automated/automated_vwap_v5_modular_engine.ipynb) | How do module selection, routing, exits and runner settings interact, and which signals were skipped? |

V5's experiment logs and blocked-signal analysis are useful when reconstructing earlier decisions. The historical [Base 2 comparison](images/comparison_table_2_safe.PNG) and [risk diagnostics](images/comparison_table_2_risk.PNG) belong to that work. A result expressed in units of initial risk depends on the original stop, sizing, data, costs and management rules. Comparing it directly with the present simulator's net points would mix units and execution assumptions.

### Why Strategy Lab reports two views

Consider a second valid opportunity while the account is occupied. Discarding it loses information about the entry rule. Adding its hypothetical return to account equity assumes that the additional exposure could have been taken.

[Strategy Lab](../notebooks/backtesting/strategy_lab.ipynb) is the current starting point for simulation and the intended successor to the V5 workflow. It records isolated eligible opportunities alongside a one-position account. The [worked example](tutorials/04_understanding_backtest_results.md#follow-a-second-qualifying-entry) traces a blocked second signal. The ordinary route implements the structural S hold and two brackets. It does not reproduce every V5 module, discretionary decision or exit manager. Twelve registered presets have [separate prerequisites](offline_setup.md#optional-registered-research).

## How the research questions separated

| Question | What changed in the research | Where to read |
|---|---|---|
| How quickly should a reference respond? | Separate centre movement, residual scale and price movement. Check the age and cadence of the observed quotes. | [Reference estimation](../notebooks/research/reference_geometry/reference_estimation_research.ipynb) and [high-frequency sampling](../notebooks/research/volatility_and_dynamics/high_frequency_research.ipynb) |
| Does recent volatility describe future dispersion? | Compare realised variation on defined grids with the dispersion of a future endpoint. A round trip can be large on one measure and zero on the other. | [Conditional volatility](../notebooks/research/volatility_and_dynamics/conditional_volatility_research.ipynb) and [dynamic distributions](../notebooks/research/distributions/dynamic_distribution_research.ipynb) |
| Can probability be assigned to a price range? | Freeze the issue and expiry, then map a terminal distribution into disjoint intervals and tails. | [Price zones](../notebooks/research/probability/probability_zone_research.ipynb) and [architecture synthesis](../notebooks/research/reference_geometry/adaptive_architecture_research.ipynb) |
| Does an observed state change the next event? | Compare conditional responses on chronological populations. Distinguish a reach, a first cause and a terminal zone. | [Market regimes](../notebooks/research/market_regimes/market_regime_chronological_evaluation.ipynb) and [stochastic boundaries](../notebooks/research/first_passage/stochastic_boundary_research.ipynb) |
| Does information improve an executable decision? | Charge for execution, include abstention and follow occupied inventory. Compare against cash as well as competing policies. | [Entry discovery](../notebooks/research/entry_discovery/entry_discovery.ipynb), [first passage](../notebooks/research/first_passage/first_passage_research.ipynb) and [conditional payoffs](../notebooks/research/execution_and_payoffs/conditional_payoff_research.ipynb) |

These studies contain controls, unsuccessful candidates and proposals alongside retained components. The [empirical findings](research.md#empirical-findings) give examples of all three kinds of evidence. Some research notebooks describe the display as future work because they predate its integration. Use the current guides for controls and availability.

## What users can run today

- **[Data Fetcher](tutorials/02_downloading_historical_data.md)** prepares eligible 2022–2024 sessions with separate source caches. Ticks use a chosen external folder. M1 candles stay in Git-ignored local storage. The MT5 download route retains its supported FTMO timestamp convention. Market files are absent from the repository.
- **[Strategy Lab](tutorials/03_running_a_backtest.md)** accepts compatible shared history or paired UTC files. Ordinary simulations use historical quotes and a defined decision clock. The output describes the selected scenario and dates.
- **[Live Trading](tutorials/05_running_the_live_model.md)** provides an offline synthetic demonstration and a separately controlled monitoring workflow with a probability heatmap and the [canonical MT5 indicator](../mql5/VWAP_Adaptive.mq5). Automatic source identification and saved local preferences coexist with manual settings. Instrument, observation, timestamp and calibration checks remain essential. The notebook sends no orders.

Operational acceptance remains open. Independent Windows setup, acquisition and simulation tests answer different questions from indicator rendering and approved connected monitoring. Temporary activation controls remain in place. Source recognition cannot establish cross-provider predictive performance.

## What remains open

Future research includes independent entry discovery, additional structural and ghost mechanisms, and the value of waiting or exiting under explicit costs. Some historical studies already test bounded decisions at fixed review times. A general optimal stopping or stochastic control policy remains an open problem.

Planned Strategy Lab work includes a wider interface redesign, saved configurations, configurable risk and management, strategy comparisons, concurrent positions, Monte Carlo analysis and walk-forward evaluation. A concurrent account would need explicit exposure and inventory rules. Resampling would need to preserve the dependence between opportunities that share market paths. None of these plans establishes a profitable strategy.

## Reading a historical result responsibly

Use the [notebook index](../notebooks/README.md#historical-models-and-backtests) to find each original experiment. The [source register](../notebooks/README.md#original-source-and-reproduction) distinguishes the pre-organisation tree, historical freezes, numerical revisions and later exposition. For example, the structural benchmark identifies a particular V5 source revision. The current V5 reading copy alone cannot establish that revision's identity.

Preserve the original data permissions, quarantines, evaluation partitions, caches and research outputs. A historical notebook may depend on an older environment or authorised local inputs. Opening the text is sufficient to follow the history. For a fresh installation use the [current Windows guide](tutorials/01_installation.md).
