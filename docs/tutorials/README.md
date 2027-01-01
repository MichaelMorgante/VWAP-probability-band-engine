# Practical tutorials

[Project overview](../../README.md) · [Notebook guide](../../notebooks/README.md) · [Setup and recovery](../offline_setup.md)

**First visit?** [Install the project](01_installation.md), then [start the offline demo](05_running_the_live_model.md#first-run-offline). You can see the probability heatmap without a broker account, market files or a calibrated release.

## Choose a task

| I want to… | Open | What I need |
|---|---|---|
| See the model on screen | [Live Trading](../../notebooks/live/live_trading.ipynb) | The project kernel and **Offline demo** |
| Check data I already have | [Data Fetcher](../../notebooks/data/data_fetcher.ipynb) | The saved external tick folder and matching M1 candles |
| Obtain missing history | [Data Fetcher](../../notebooks/data/data_fetcher.ipynb) | Permission to obtain the data, a compatible running FTMO terminal and an eligible date |
| Test a single session | [Strategy Lab](../../notebooks/backtesting/strategy_lab.ipynb) | One validated day of shared history or compatible paired UTC files |
| Understand a forecast | [Heatmap guide](06_reading_the_probability_heatmap.md) | A synthetic example or a separately authorised session |

A historical backtest does not need the live worker. The live notebook does not select historical market dates. GitHub previews the notebooks. Run their interactive controls locally in VS Code.

## Guides in order

| Guide | First useful result |
|---|---|
| [01 · Installation](01_installation.md) | The project kernel displays working controls. |
| [02 · Historical data](02_downloading_historical_data.md) | One New York session passes the candle and tick checks. |
| [03 · A first backtest](03_running_a_backtest.md) | A complete account report appears for the selected day. |
| [04 · Backtest results](04_understanding_backtest_results.md) | You can reconcile signals with the trades that entered the account. |
| [05 · Live Trading and the offline demo](05_running_the_live_model.md) | The synthetic display runs and stops cleanly. |
| [06 · Probability heatmap](06_reading_the_probability_heatmap.md) | You can read one issue, its expiry, price intervals and tails. |
| [07 · MT5 overlay](07_understanding_the_overlay.md) | You can distinguish the structural steps from local snapshots. |
| [08 · Troubleshooting](08_troubleshooting.md) | You can identify which stage needs attention. |
| [09 · Interpreting market information](09_interpreting_market_information.md) | You can describe disagreement, dispersion and uncertainty without inferring a trade. |

**For a first historical run**, follow 02 → 03 → 04. Already have a compatible folder of daily UTC CSV pairs? Start at [03, paired CSV route](03_running_a_backtest.md#route-b-paired-csv-files).

Connected monitoring requires separate approval. Technical compatibility does not establish forecast performance on another feed. The repository does not establish a profitable trading strategy.
