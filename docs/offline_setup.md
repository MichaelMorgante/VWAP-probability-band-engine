# Adaptive VWAP | Windows quick start

Use the complete repository. The operational model needs no Git, research branch or personal cache. Live monitoring and its terminal preflight remain locked pending separate approval. Historical downloads are independent. Open the intended FTMO terminal, run notebooks/data/data_fetcher.ipynb, select admitted dates and an external tick folder, then press **Download missing**. Run All alone stays offline.

## 1. Prepare the project

Install 64-bit CPython 3.11 or 3.12 and VS Code with the Python and Jupyter extensions. On the GitHub revision containing this guide choose **Code > Download ZIP**, then **Extract All** into a short writable path. If you already have that revision, use its existing folder. Do not download individual notebooks. Open the inner folder containing `src`, `scripts`, `notebooks` and `requirements-inspection.txt` in VS Code. Open a PowerShell terminal there.

## 2. Install once

For a fresh download with 64-bit Python 3.11, run this command in the project folder.

~~~powershell
py -3.11 -m scripts.adaptive_runtime --setup-notebook
~~~

For Python 3.12 use `-3.12`. The command creates `.venv`, installs the packages in `requirements-inspection.txt` and runs the dependency and offline notebook checks. It requires a package index or configured local wheels. It leaves an existing `.venv` alone. There is no activation command or PowerShell policy change. Keep research packages in a separate environment.

Wait for **Setup complete**. The installer checks notebook imports, time zones, writable storage and project file listings. It runs no market session. If section 1 flags files, expand Installation details for their names. A pointer-sized LFS file needs the matching release object. Inventory alone cannot verify calibration or grant access. Keep connected operation locked. The optional offline demo can run without calibration assets.

## MT5 indicator

Only after separate permission for the selected installation, open its data folder from MT5 and copy `mql5/VWAP_Adaptive.mq5` to MQL5/Indicators. Compile that copy in MetaEditor with F7. Resolve warnings or errors before attaching it once to the US100.cash M1 chart. For approved read-only use, keep the default adaptive_overlay.frame file, FullSessionHistory on, SyntheticNotebook and AllowArchivePreview off. AllowProvisionalShadow is for explicitly approved sessions only. The indicator cannot authorise a connection. Keep any old operational indicators off that chart.

## 3. Open the notebook

Open notebooks/live/live_trading.ipynb with the project .venv kernel and Run All. Section 2 opens on Live. New installations use Automatic. Older saved paths or expected offsets reopen in Manual. Run All, changing settings and Save defaults perform no MT5 discovery or connection. Keep credentials out of the notebook.

**Automatic** uses one running terminal in your Windows session. After monitoring approval, open the intended installation, Run All and press Start model. The worker verifies terminal identity and measures broker time on each start. If several terminals are running, choose one explicitly. A saved terminal must match.

**Manual** opens Advanced settings. Select the running installation by its full terminal64.exe path. A blank field keeps a saved path. Broker time can stay automatic or specify an expected UTC offset. A disagreement stops startup. If Automatic finds multiple installations, select the correct path in section 4 and confirm to save Manual with automatic broker time. Two instances of the same path cannot be distinguished safely. Close duplicates first. If a saved installation is absent, the worker refuses to substitute another. To change it, select Manual or use Forget and save before fresh discovery.

**Save defaults** remembers the mode, path, manual offset preference, display zone, horizon and bin width. Automatic ignores a saved manual offset. The display zone never changes the New York session. Live monitoring identifies the actual MT5 company and server and checks native US100.cash, USD profit currency, bid chart, two digits and 0.01 point. It verifies clock offset, quote ordering, native tick volume and completed bid bars. The frozen calibration comes from FTMO observations. Predictive accuracy on another feed is unverified.

**Historical downloads** use the supported FTMO historical clock only. For other compatible observations, use paired UTC CSVs in Strategy Lab. Use a separate external tick folder for each source. Download missing pairs for the selected source. Alternate sources have separate candle caches under M1/sources. Historical conversion requires the established FTMO New York seasonal clock convention. Free Trial, Challenge, Verification and funded accounts must meet the same source checks.

Preferences are local plain text under the runtime directory. They grant no permissions. Never commit settings, notebook outputs or journals. Setup from a clean download does not require a pre-existing runtime directory. An older Windows installation needs the updated inspection requirements once before authorised use.

## 4. Operating after approval

Open the approved MT5 terminal and chart first. Press Start model. Separate local approval, the existing frozen release checks and a compatible MT5 feed are required. Live never falls back to invented prices. A provisional feed is not evidence of completeness. If locked, wait for monitoring approval.

Keep the selected installation open throughout startup. The Python bridge can launch the explicitly named program if it exits during initialization. The worker checks the same running process before and after initialization and rejects a changed process. It never asks the bridge to choose a path. A detected disconnect ends the run. Once the intended account reconnects, press Start again. Approval, identity, timestamp verification and journal checks run again before resumed publication. There is no unattended reconnect.

Startup prepares context from 07:30 New York with the existing 09:00 anchor. Publication starts at 09:30. A late start catches up. Resume uses the same day's local provisional journal and verifies its prefix. Check the observation age, estimator status, chart acknowledgement and issuance labels. A missing acknowledgement means the chart is unconfirmed. The heatmap expires rows against the display clock. Stop closes the worker and clears live publications. After interruption use the same settings and Start again. If the prefix, clock, account or model differs, stop and investigate. Never overwrite a disputed journal.

During startup the two catch-up times show the reconstructed cutoff and the current target in New York. A saved session is checked before new observations are accepted. Stop is cooperative. Wait for STOPPED while any in-flight request or local replay finishes. If ERROR appears, resolve the reported issue before restarting.

The quote age at the publication cutoff describes the model input. The age at display includes the publication delay and time spent rendering. The terminal may have newer ticks. A chart acknowledgement covers only the identified batch. A newer batch may briefly be unconfirmed between indicator refreshes. If this persists, check the indicator message on US100.cash M1 and the selected terminal folder. Treat a hidden or unconfirmed chart as unavailable.

Development diagnostics in section 2 contains a separate offline example. Its synthetic clock, preview and rebuild controls apply only to that simulation. Previously issued rows belong to the selected session. This notebook does not select historical market dates. Keep the isolated preview off outside authorised disconnected tests.

### Reading the notebook status

| Status | What to do |
|---|---|
| LOCKED | Live monitoring is unavailable. Saved preferences and the calendar cannot grant approval. |
| STARTING or WAITING | Read the stage in section 4. During catch-up, wait for the current publication. No manual rebuild is needed. |
| CONNECTED | Check the cutoff, quote age, estimator readiness and chart acknowledgement separately. A provisional feed cannot certify completeness. |
| STOPPING | Allow a running request or local replay to finish. |
| STOPPED | The notebook worker has ended. You can close the kernel. |
| ERROR | Read the reported stage. Preserve the journal and investigate before starting again. |

The Stop control below the heatmap and the one beside Start are two views of the same button. Use either once. If you enter a replacement terminal path, clear the Forget checkbox before saving.

A temporary mismatch between the notebook and chart files clears the display while the notebook waits for a valid pair. A publication history conflict means a validated pair failed the consistency check against the session already displayed. The notebook requests shutdown. Keep the journal intact and investigate before restarting.

If a display write fails repeatedly, check the named file for conflicting access and verify write permissions. Avoid editing publication files. Never delete a journal to clear a display error.

## Existing installation and troubleshooting

Open the same project and select the same kernel on later visits. If setup was interrupted, check that `.venv/Scripts/python.exe` exists in this copy. If it is missing, extract a fresh copy into a different folder. If it exists, run these commands individually to finish the install. Stop at the first error.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-inspection.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.adaptive_runtime --notebook
```

- If `py` is unavailable, use the full path to the installed 64-bit Python executable with PowerShell's call operator and omit the launcher version flag.
- For missing widgets, modules or clock data, check the selected kernel, restart it and run all cells in order. If another copy is loaded, close that kernel and open the correct project folder.
- If files are missing, extract the approved package into a fresh folder. Recreate the environment on a different computer. Never copy a virtual environment, journal or personal settings into the package.
- Output defaults to `.vwap-adaptive` under your home folder and is created automatically. For a different writable location set `VWAP_RUNTIME_DIR` outside the project before starting VS Code. Relative paths resolve from the project root. Leave `VWAP_INPUT_DIR` unset. If configured, keep it separate from output. The notebook tolerates a missing archive directory. The standalone diagnostic still checks it strictly. No setting grants access to data.
- For the smaller command-line check alone, install `requirements-offline.txt` in a fresh environment. Run `python -m scripts.adaptive_runtime` with that interpreter. The notebook needs the inspection profile, which includes that core.

## Strategy Lab

For an ordinary historical simulation, open [Strategy Lab](../notebooks/backtesting/strategy_lab.ipynb) with this project's kernel. Press **Run All**. The ordinary S rule needs a complete compatible day of M1 bid candles and ordered bid/ask quotes. It does not need live monitoring, forecast releases or registered research checkpoints.

- **Shared history** reads the saved external tick folder and matching local candles. [Check coverage in Data Fetcher](tutorials/02_downloading_historical_data.md), then return to Strategy Lab and click **Load dates**.
- **Paired CSV folder...** must be selected under Dataset before entering the parent folder containing `dataset.json`. See [paired CSV format](tutorials/03_running_a_backtest.md#route-b-paired-csv-files) and [report interpretation](tutorials/04_understanding_backtest_results.md).

### Optional registered research

Only the separate **Open registered research** workflow needs the authorised research archive and original checkpoints described below. The ordinary simulation remains available without them. The twelve registered presets retain their original admission and provenance requirements.

The default data root is VWAP-research-data alongside the project folder. To use a different location, set the existing VWAP_RESEARCH_DATA_DIR to the absolute data root before opening VS Code and restart the kernel. Keep this folder outside the repository. It must contain historical_extension with the admitted ny_0730_1500_v1 archive, plan and register, its sibling geometry_exploratory_v1 and historical_fixed_paths_v1 folders, and structural_proposals_v1.json. Keep the repository's historical_geometry and historical_entry tables intact.

This notebook checks the reviewed helper contents across LF and CRLF checkouts, the admission plan, and the existing register, provenance, quarantines, 740-session population, proposal and path checks. Use a fresh project kernel with assertions enabled. Changes to the reviewed helper set need provenance review. Formal research reproduction and acquisition scripts retain their original checkout and access controls. No dataset access is granted by changing a path.

## ZIP and calibration status

Section 1 checks file metadata in the extracted folder. For a separately authorised original ZIP, you can also inspect its directory listing from this installation. Substitute the actual ZIP path and keep the quotes.

```powershell
.\.venv\Scripts\python.exe -m scripts.adaptive_assets --check-zip "C:\Example\project.zip"
```

Both checks flag a missing entry or a pointer-sized Parquet or NPZ file. The ZIP command exits unsuccessfully for an incomplete inventory. This blocks calibrated use. Synthetic playback remains independent. Listed only means the entry passed the metadata checks. A larger corrupt file can also pass. The existing manifest, hashes, release identity and model compatibility checks still apply before any authorised calibrated use.

[GitHub's archive settings](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/managing-git-lfs-objects-in-archives-of-your-repository) determine whether the download includes Git LFS objects. Missing files block calibrated use. Calibrated use requires separately authorised matching release objects and successful integrity and compatibility checks. Report missing objects to the maintainer. Never combine releases, rename pointers or change checksums.

## Other platforms

For offline checks on macOS or Linux use a compatible 64-bit Python 3.11 or 3.12. Run each command separately and stop on the first failure.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-inspection.txt
.venv/bin/python -m pip check
.venv/bin/python -m scripts.adaptive_runtime --notebook
```

For 3.12 substitute `python3.12`. Select this environment in VS Code. Windows MT5 operation is outside this check.
