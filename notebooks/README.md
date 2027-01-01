# Notebook guide

[Project overview](../README.md) · [Practical tutorials](../docs/tutorials/README.md) · [Windows setup and recovery](../docs/offline_setup.md)

[Mathematics](../docs/research.md) | [Empirical findings](../docs/research.md#empirical-findings) | [Model history](../docs/history.md)

## Start here

Open the complete project folder in VS Code and select the project kernel. For an offline first look, open Live Trading and select the synthetic demonstration. Market files are local and are not included in the download.

| Task | Notebook | What to expect |
|---|---|---|
| Prepare historical data | [Data Fetcher](data/data_fetcher.ipynb) | Review storage and coverage. MT5 acquisition requires the supported FTMO clock convention and an admitted date. |
| Simulate a historical session | [Strategy Lab](backtesting/strategy_lab.ipynb) | Use compatible paired UTC files or prepared history. Registered research presets have separate prerequisites. |
| Inspect the model and heatmap | [Live Trading](live/live_trading.ipynb) | Explore the offline display. Connected monitoring remains gated and requires separate approval. |

## Mathematical research

These notebooks preserve the investigations behind the model. Start with the question of interest. Historical occupancy, terminal probability, first passage and realised trading outcomes measure different events. Simulation results alone do not establish a profitable strategy.

Read the studies on GitHub. Reproducing a registered run requires its authorised revision, original paths, environment, permissions and inputs. Some checks intentionally depend on earlier source versions. Do not run all research notebooks in the organised tree.

### Reference estimation and boundary geometry

- [Causal reference estimation and filtering](research/reference_geometry/reference_estimation_research.ipynb)
- [Ghost bands](research/reference_geometry/ghost_band_research.ipynb)
- [Historical geometry and seasonal clocks](research/reference_geometry/historical_geometry_research.ipynb)
- [Information across timescales](research/reference_geometry/geometry_cross_timescale_research.ipynb)
- [Adaptive boundary geometry](research/reference_geometry/adaptive_boundary_research.ipynb)
- [Multi-resolution model architecture](research/reference_geometry/adaptive_architecture_research.ipynb)

### Volatility and intraday dynamics

- [High-frequency econometrics](research/volatility_and_dynamics/high_frequency_research.ipynb)
- [Conditional volatility and predictive dispersion](research/volatility_and_dynamics/conditional_volatility_research.ipynb)
- [Local stochastic dynamics](research/volatility_and_dynamics/local_stochastic_dynamics_research.ipynb)

### Statistical foundations and conditional distributions

- [Statistical model foundations](research/distributions/statistical_model_research.ipynb)
- [Adaptive conditional distributions](research/distributions/adaptive_distribution_research.ipynb)
- [Dynamic conditional distributions](research/distributions/dynamic_distribution_research.ipynb)

### Probability zones and forecast inspection

- [Probability zones and boundary interactions](research/probability/probability_zone_research.ipynb)
- [Chronological evaluation of zones](research/probability/probability_zone_evaluation.ipynb)
- [Historical forecast diagnostics](research/probability/adaptive_probability_inspection.ipynb)

### Stochastic boundaries and first passage

- [Sequential boundary events](research/first_passage/sequential_boundary_research.ipynb)
- [First passage and executable opportunity value](research/first_passage/first_passage_research.ipynb)
- [Conditional boundary dynamics](research/first_passage/stochastic_boundary_research.ipynb)
- [Chronological boundary evaluation (reading copy)](research/first_passage/stochastic_boundary_evaluation.ipynb)

### Market regimes and chronological evaluation

- [Market state and trend dynamics](research/market_regimes/market_regime_research.ipynb)
- [Chronological evaluation of observable state (reading copy)](research/market_regimes/market_regime_chronological_evaluation.ipynb)

### Entry discovery and timing

- [Conditional opportunities](research/entry_discovery/entry_discovery.ipynb)
- [Historical entry and path dependence](research/entry_discovery/historical_entry_research.ipynb)
- [Adaptive entry discovery](research/entry_discovery/adaptive_entry_discovery.ipynb)
- [Ghost geometry and economic information](research/entry_discovery/ghost_opportunity_research.ipynb)
- [Sequential information and entry timing](research/entry_discovery/sequential_entry_research.ipynb)

### Execution and conditional payoffs

- [Decisions under native quote timing](research/execution_and_payoffs/strategy_research.ipynb)
- [Structural strategy benchmark](research/execution_and_payoffs/structural_strategy_benchmark_research.ipynb)
- [Historical path support](research/execution_and_payoffs/historical_path_support.ipynb)
- [Conditional payoffs and local geometry](research/execution_and_payoffs/conditional_payoff_research.ipynb)

## Historical models and backtests

Strategy Lab is the current simulation entry point. These earlier implementations preserve their original assumptions and may require historical files or a separate environment.

### Automated VWAP

- [Execution research](backtesting/automated/automated_execution_research.ipynb)
- [V1](backtesting/automated/automated_vwap_v1.ipynb)
- [V2](backtesting/automated/automated_vwap_v2.ipynb)
- [V3](backtesting/automated/automated_vwap_v3.ipynb)
- [V4](backtesting/automated/automated_vwap_v4.ipynb)
- [V4.5](backtesting/automated/automated_vwap_v4_5.ipynb)
- [V5 modular engine](backtesting/automated/automated_vwap_v5_modular_engine.ipynb)

### Replay and earlier engines

- [Intraday probability bands](backtesting/historical/backtest_research.ipynb)
- [Python replay](backtesting/historical/replay_python.ipynb)
- [Live engine parity backtest](backtesting/historical/live_engine_parity_backtest.ipynb)
- [Algorithmic VWAP sigma engine](backtesting/historical/algorithmic_vwap_sigma_engine.ipynb)
- [Sigma engine test notebook](backtesting/historical/test_algo_vwap_sigma_engine.ipynb)

## Original source and reproduction

The links below distinguish the files just before reorganisation from earlier freezes and numerical runs. The organised copies are for reading. Retain each registered source identity, cache and approval as originally recorded.

| Study | Source before the move | Reproduction notes |
|---|---|---|
| Statistical model | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/statistical_model_research.ipynb) | The current self-read changes the all-cell digest. The recorded experiment metadata belongs to the original source. |
| Adaptive distribution | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/adaptive_distribution_research.ipynb) | Keep the [53-cell validation freeze](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/d2e3c55b70a48c52a039a53edf971f3cfcae2184/notebooks/adaptive_distribution_research.ipynb) and the original figure-export rules. |
| Dynamic distribution | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/dynamic_distribution_research.ipynb) | The [45-cell freeze](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/d053b357cb2b9dbc708790ebcad29ab3f038927d/notebooks/dynamic_distribution_research.ipynb) precedes the later report and bridge. The working bridge signature changes in cell 56. |
| Conditional boundary dynamics | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/stochastic_boundary_research.ipynb) | The path change in cell 120 gives a different working signature. Never reuse an earlier cache key for changed code. |
| Boundary evaluation | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/stochastic_boundary_evaluation.ipynb) | Distinguish the [initial freeze](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/70b322eaa5112c5bdacb54c9fd673ce3cd5df169/notebooks/stochastic_boundary_evaluation.ipynb) from the [numerical revision](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/5233aa457e56e236c785176deab3de15dc581758/notebooks/stochastic_boundary_evaluation.ipynb). Relocated figures preserve the 4-, 18- and 27-cell checks. The 39-cell fingerprint belongs to the original edition. |
| Market regimes | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/market_regime_research.ipynb) | Earlier provenance binds the [regime development source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/2b7d7063e6a2a071742642cc877e63688b2b1cd0/notebooks/market_regime_research.ipynb) and [boundary development source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/adc1c008d99557a25fafc5482224b5bc2dc1cc66/notebooks/stochastic_boundary_research.ipynb). |
| Regime evaluation | [Pre-move source](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0f4423d69d460f2b5cd1e08ca2ccf881cd04455e/notebooks/market_regime_chronological_evaluation.ipynb) | The [four-cell freeze](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/f05f5e28d774e81835f5cce65857edd0cf030176/notebooks/market_regime_chronological_evaluation.ipynb) predates the 30-cell exposition. The [protocol](../src/market_state_evaluation_protocol.py) retains its historical path contract. |

Probability zone research cell 82 retrieves an [older bridge](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/24e02facec8c7b38f3be2a7543c8778d7ae61458/notebooks/dynamic_distribution_research.ipynb) that opens the original boundary path. That chain and its dependent stages require the original checkout. The structural benchmark likewise retrieves a [specific V5 revision](https://github.com/MichaelMorgante/VWAP-probability-band-engine/blob/0eb97a18e355bdb4ad526eb5a0c84cc85ca6518a/notebooks/automated_vwap_v5_modular_engine.ipynb). A source link does not grant access to protected observations.
