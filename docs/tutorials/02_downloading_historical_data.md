# 02 · Prepare one historical session

[All tutorials](README.md) · [Open Data Fetcher](../../notebooks/data/data_fetcher.ipynb) · [Installation](01_installation.md)

**Goal** — verify one complete New York session before requesting a longer period. Strategy Lab uses two records of the same market. The one-minute bid candles and tick volumes reconstruct the model. The ordered bid and ask quotes let it follow prices between candles and simulate execution.

Use authorised observations only. The project download contains no personal market history. You need only the days you intend to test.

## Choose your starting point

| What you have | Next step |
|---|---|
| A previous Data Fetcher download | Select its external parent folder, save it and check coverage. MT5 can stay closed. |
| Validated annual M1 files and compatible ticks | Follow [Import existing candles](#import-existing-candles), then check coverage. |
| A folder with dataset.json and dated pairs of m1.csv and ticks.csv | Go straight to [Strategy Lab, paired CSV files](03_running_a_backtest.md#route-b-paired-csv-files). |
| No files for the day | Follow the example below if you have permission and a compatible FTMO history source. |

## Example selection

Open `notebooks/data/data_fetcher.ipynb` in the complete project. Select the project kernel and click **Run All**. This prepares the controls offline. The live model and chart indicator are unnecessary.

| Control | Example |
|---|---|
| Symbol | US100.cash |
| Session | NY 07:30–15:00 |
| Year | 2024 |
| From and Through | 2024-07-05 in both fields |
| Tick folder | An existing empty folder outside the project, for example `D:\Trading Data\VWAP` |
| M1 source | Leave blank for a new download |
| Terminal | Automatic if only the intended terminal is running |

5 July is an example of an eligible date. Your server may no longer supply it. Choose another complete eligible day if necessary. The controls cover **740 eligible sessions in 2022–2024**. The two excluded dates, 18 March 2022 and 25 May 2023, stay excluded. Later years are outside this workflow.

## Obtain missing observations

1. Use **Browse...** beside **Tick folder**. Select the parent folder once, then press **Save folder**. Strategy Lab reads this preference. For a previous download choose the folder containing the metadata and dated directories, rather than a single date.
2. For an authorised download, sign in to the intended FTMO MT5 terminal. Historical acquisition requires the supported FTMO server clock convention. Use **Manual** and the running installation's `terminal64.exe` if Automatic cannot identify a single terminal.
3. Click **Download missing**. The same operation requests missing candles and ticks for your selection. It can reuse compatible local files. A valid complete pair requires no further download.
4. Keep the terminal and account unchanged until completion. If you need to pause, interrupt the kernel. Start again with the same folder and dates to reuse completed, valid sessions.
5. Click **Check coverage**. Read the reported count and issues. For one complete day the success criteria are **1 / 1 validated pairs** and **Issues: 0**. These are expected checks, not a claim about the example date on your server.

### Where the files go

- **Ticks** go into your external folder. A new Data Fetcher archive contains metadata and day folders. Keep a separate external folder for each source.
- **M1 candles** stay in Git-ignored local storage under `data/strategy_lab/US100.cash/NY/M1/`. Different sources have separate caches. A fresh project extraction will not automatically contain another copy's candles.
- **Saved folder** is a local preference. Moving a folder requires saving the new location and reloading dates in Strategy Lab. Saving a path copies no market data.

## Import existing candles

Keep MT5 closed. Select the dates and the matching tick folder. Under **M1 source** paste the directory containing the validated annual files. For 2024 the expected name is `us100_cash_m1_utc_2024.csv`, either directly in that directory or in a subfolder named `us100_cash_m1_utc_2024`. Press **Import existing M1**, then **Check coverage**. The original CSV remains in place. Candles alone cannot establish tick coverage.

## If a pair fails

Read the first affected date. An unavailable broker history, missing member or incompatible clock needs its own remedy. Never fill gaps, shift timestamps, mix providers or overwrite an existing supplied archive to force a match. For a different provider use compatible native UTC pairs with accurate metadata. A successful local check does not grant research admission or redistribution rights.

**Next** · Open [03 · Run a backtest](03_running_a_backtest.md), select **Shared history** and press **Load dates**. You can close MT5.
