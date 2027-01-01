# 03 · Run your first backtest

[All tutorials](README.md) · [Open Strategy Lab](../../notebooks/backtesting/strategy_lab.ipynb) · [Prepare history](02_downloading_historical_data.md)

**Goal** — run one complete New York day and find the account result and the individual signal results. The ordinary simulator works offline. You need the [project environment](01_installation.md) and a compatible candle and tick pair. You can leave MT5 closed and the optional registered research controls unopened.

In VS Code open `notebooks/backtesting/strategy_lab.ipynb`. Select the project's kernel, press **Run All** and wait for the **Dataset** control. Choose one route.

## Route A. Shared history

1. Choose **Shared history** if you used Data Fetcher.
2. Check **Tick folder**. If it has moved, select the correct external parent folder and press **Save folder**.
3. Press **Load dates**. This refreshes an already-open notebook after a download or a change in the saved folder.
4. Wait for dates to appear. An available date still needs to pass the file checks when the simulation runs.

## Route B. Paired CSV files

**First select Paired CSV folder... in Dataset.** Shared history reads the saved archive. Typing a CSV path while Shared history is selected leaves the wrong data source active.

Enter the full parent directory in **Folder** and click **Load dates**. The folder must contain `dataset.json` and a directory per supported date, for example `2024-07-05/m1.csv` and `2024-07-05/ticks.csv`. You can also select a recognised dataset already under `data/strategy_lab/`.

<details>
<summary>Paired file format and source metadata</summary>

Use UTF-8, native observations and integer UTC milliseconds. The day folder is named by New York session date. Preserve the order of ticks that share a timestamp. Leave native gaps intact.

| File | Column header in order | Coverage |
|---|---|---|
| `m1.csv` | `open_ms,open,high,low,close,tick_volume` | 449 native bid minutes opening at 07:30 through 14:58 New York |
| `ticks.csv` | `time_msc,bid,ask` | From 07:30 up to, but excluding, 15:00 New York |

For the original FTMO-Server source, the supported legacy metadata is shown below. Use it only when it accurately identifies your observations.

```json
{"symbol":"US100.cash","server":"FTMO-Server","clock":"UTC_ms","order":"native","bars":"bid_M1_open"}
```

For another compatible source, replace the example company and both server fields with the actual values. Preserve the required symbol and quote specification. No MT5 clock conversion is applied to this UTC route.

```json
{
  "symbol": "US100.cash",
  "server": "Example-01",
  "clock": "UTC_ms",
  "order": "native",
  "bars": "bid_M1_open",
  "source": {
    "broker_company": "Example Markets",
    "broker_server": "Example-01",
    "symbol": "US100.cash",
    "symbol_digits": 2,
    "symbol_point": 0.01
  }
}
```

Both routes use the same eligible 2022–2024 calendar. Keep the full session, including context and exit coverage. Never synthesise missing quotes or edit metadata to make an incompatible feed pass. Technical compatibility alone cannot establish predictive accuracy on a different feed.

</details>

## Set up one day

If you followed the example in guide 02, use 5 July 2024 only if coverage passed. Otherwise choose any one verified date.

| Control | First run | Meaning |
|---|---|---|
| From / Through | Same verified date | Exactly one session |
| Entry | S - Directional green hold | The implemented structural contact and hold rule |
| SL / TP | 36 / 72 points | Nominal stop and target distances |
| Direction | Both | Consider long and short proposals |
| Entry NY | 09:30–13:54 | Full eligible decision window, inclusive |

Click **Run backtest**. Wait for **Complete. Run again to apply changed controls.** Check the date, rule and time range above the result. A completed day can have zero eligible opportunities. A stopped or missing result is a different outcome.

### What the simulation does

The S rule tracks a qualifying approach and contact with the first structural band and checks for a hold at the completed minute. Simply counting candles touching green will give a different answer. The rule uses structural observations. It does not trade from the probability heatmap.

The simulator works forward through the day. The entry window limits new decisions while retaining earlier context and subsequent exits. It models one position at a time, historical bid and ask, 250 ms execution latency, 0.5 points of adverse slippage per leg, zero commission and a 60-minute expiry measured from the decision. There is no additional manual reaction delay. Actual fills can differ from the nominal bracket.

### Make one controlled comparison

Keep the same day, window and direction. Record the first result locally. Switch **SL / TP** to **29 / 58 points** and press **Run backtest** again. Compare **All eligible**, **Submitted** and **Blocked · occupied**. A different exit time can change which later opportunities fit into the account. A one-day comparison is a workflow check, not strategy validation.

For a time-window comparison instead, keep the bracket fixed and change only **Entry NY**. For a longer range, verify every included eligible session. The simulator does not silently skip a missing eligible date.

**Next** · [04 · Read the report](04_understanding_backtest_results.md). If the button stays disabled, [check the selected dataset](08_troubleshooting.md#strategy-lab).
