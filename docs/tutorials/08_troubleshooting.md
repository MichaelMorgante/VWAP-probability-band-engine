# 08 · Troubleshooting

[All tutorials](README.md) · [Setup and recovery](../offline_setup.md)

Start at the first step that did not behave as expected. Keep your data and journals intact. A fresh download does not contain your observations. Never use a screenshot of account information or raw paths as a public bug report.

## Installation and kernel

| Symptom | What to check | Successful check |
|---|---|---|
| PowerShell cannot find the setup module | Open the inner project folder containing `scripts` and `requirements-inspection.txt`. Run the [installer](01_installation.md) from there. | Setup complete |
| The installer reports that .venv exists | Keep the existing environment. Follow [existing installation recovery](../offline_setup.md#existing-installation-and-troubleshooting) if the first install was interrupted. | The notebook import check finishes. |
| The page only shows source text | GitHub shows a preview. Open the local notebook in VS Code with Python and Jupyter installed. | A kernel selector and Run All appear. |
| Widgets or modules are missing | Select this copy's `.venv` kernel. Restart the kernel and run all cells in order. | The controls appear below the code cells. |
| Another project copy is loaded | Stop the worker, restart the kernel and open the correct project folder. Do not add a different checkout to the Python path. | Setup accepts modules from the same copy. |
| Calibration is incomplete or a file is pointer-sized | See [ZIP and calibration status](../offline_setup.md#zip-and-calibration-status). Obtain the correct approved release if required. Never rename a pointer, mix versions or bypass a checksum. | Offline demo can operate independently. Calibrated use has its own checks. |

## Data Fetcher

**The requested date is missing.** Check Year first. Only supported New York dates from 2022–2024 are selectable. A calendar entry does not guarantee that the broker retains its history.

**No M1 or tick history.** Check the selected running FTMO installation and historical clock compatibility. For candles, check broker availability and MT5's Max bars in chart setting. A missing tick history cannot be recovered from candles. Use another complete eligible session if necessary.

**I imported M1 but coverage failed.** Choose the parent tick folder for the same provider and date, save it and check coverage again. Read the first issue. M1 and ticks must agree on session coverage and native bid prices. Preserve any conflicting originals.

**The download stopped.** Keep completed files. Reopen the same source, select the same folder and interval and use **Download missing** again when authorised. If storage cannot create hard links, use a supported writable local volume such as NTFS. A separate source needs its own external folder. A supplied read-only archive must stay read-only.

[Return to the data walkthrough](02_downloading_historical_data.md)

## Strategy Lab

| Symptom | Check first |
|---|---|
| Run backtest is disabled | **Shared history** needs a saved tick folder and matching local candles. Click **Load dates** after a download. |
| It asks for a tick folder even though I have CSV files | Select **Paired CSV folder...** under Dataset first. Enter the directory containing `dataset.json`, then click **Load dates**. |
| The first date loads but the range fails | A date directory can exist before full validation. Check every eligible session between From and Through. Try one verified day at both ends. |
| No eligible opportunities | Read the selected entry, direction and New York window. A completed run with no qualifying entry is valid. |
| The trade count is lower than the signal count | Compare Submitted, Blocked · occupied, Blocked · unknown and No fill. The account permits one position. |
| Registered research reports missing checkpoints | For an ordinary S simulation use the top panel. The optional twelve presets require the original permissions and matching research inputs. |
| A helper fingerprint differs | Check for mixed project versions or modified files. Preserve local work and use one intact approved version. Never edit the expected fingerprint. |

[Run a single date](03_running_a_backtest.md) · [Read the result](04_understanding_backtest_results.md)

## Live Trading and heatmap

- **LOCKED** means connected monitoring is unavailable. For a demonstration choose **Development diagnostics → Offline demo** in section 2. Leave the isolated MT5 preview off.
- **STARTING** or **WAITING** means startup, catch-up or a clock condition may still be in progress. Read the text in section 4. Repeated Start clicks do not accelerate the worker.
- **No active rows** can mean the selected horizon has no ready unexpired distribution. Check the session clock and **Issued history** in Details. Grey is unavailable. Check tails if the price range is narrow.
- **CONNECTED but chart unconfirmed** means the worker and the chart need separate checks. For an authorised session verify the intended terminal, symbol, M1 chart, indicator message and batch. Do not rely on a stale frame.
- **STOPPING** means shutdown is still in progress. Wait for **STOPPED** before restarting the kernel.
- **ERROR, disconnect or journal conflict** requires investigation. Preserve the journal. Verify installation, saved terminal, source and clocks. Reconnect manually only within the applicable approval. Never delete the journal to force startup.

## What to include in a support request

Supply the notebook name, selected mode, operating system, Python version, last successful step, expected behaviour and first sanitised error. For a display issue include only a cleared synthetic example. Keep identifiers, balances, terminal paths, credentials, private observations and local settings out of screenshots, notebook outputs and commits.

[Restart the offline example](05_running_the_live_model.md#first-run-offline)
