# Adaptive VWAP offline setup

Start with the complete project ZIP extracted to a local folder. The installation check works without Git, MT5, an account, price history or calibration files. It exercises the display on generated observations only. This development build does not supply an approved historical dataset or permission to connect a terminal.

## Windows with PowerShell

Use a new extracted copy and 64-bit CPython 3.11 or 3.12. Open the folder containing `src`, `scripts` and `requirements-offline.txt`. Open a terminal there. For Python 3.12, use `py -3.12` in the first command.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.adaptive_runtime
```

## macOS or Linux

In a fresh extracted folder with a compatible Python interpreter, run

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-offline.txt
.venv/bin/python -m pip check
.venv/bin/python -m scripts.adaptive_runtime
```

Substitute `python3.12` if needed. Package installation requires a package index or a local wheel source. The check itself runs offline. Stop at the first command that fails.

## Expected result

Look for `PASS | SYNTHETIC INSTALLATION CHECK`, 09:07 New York, 14:07 UK, ready bid and midpoint layers and an explicit Gaussian fallback. The fixture ends before scheduled M15 issuance. There is no market forecast. Temporary journal, JSON and frame files are removed after the check.

## Folders

No settings are required. The default writable folder is `.vwap-adaptive` under the current user's home. Use `VWAP_RUNTIME_DIR` for another writable location outside the extracted project. A missing runtime folder is created automatically. The optional `VWAP_INPUT_DIR` must already exist. Keep the two trees separate. Relative paths resolve from the extracted project root. Setting an input folder grants no data permissions.

For example, to use a sibling output folder in the current PowerShell session, run

```powershell
$env:VWAP_RUNTIME_DIR = '..\VWAP output'
.\.venv\Scripts\python.exe -m scripts.adaptive_runtime
```

## Optional notebook environment

Use the same interpreter to install `requirements-inspection.txt` in place of the core list. It includes the offline dependencies. Select that interpreter as the VS Code Jupyter kernel. The optional profile adds plotting, widgets, table styling and Parquet support. The general research requirements are separate.

A successful setup check does not enable historical replay. Leave archive, snapshot and connection controls unused until the relevant inputs and use have been authorised. A ZIP containing Git LFS pointer text in place of binary calibration files is incomplete for calibrated inspection. Obtain the matching approved package. Do not rename pointers, edit checksums or substitute another version.

## Troubleshooting

- If `scripts` cannot be found, open the extracted project folder containing it. Run the module with `-m`.
- If a module or time zone is missing, install the appropriate requirements file using the same interpreter that runs the check.
- For a permission error, point `VWAP_RUNTIME_DIR` to a writable local folder. Leave `VWAP_INPUT_DIR` unset for the synthetic check.
- When moving computers, recreate the virtual environment from the requirements file. Keep private journals and datasets out of the ZIP.

## Synthetic M15 walkthrough

Use the inspection dependencies and select the same Python interpreter as the notebook kernel. From the extracted project root on Windows run

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-inspection.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_portable_demo.py -v
```

On macOS or Linux replace the interpreter path with `.venv/bin/python`. Expect one passing test with no skips. This checks a temporary source-only copy using the installed interpreter. It does not install software inside that copy.

Open `notebooks/live_trading.ipynb` in VS Code. Select the inspection kernel and choose **Run All**. The synthetic heatmap opens automatically. The slider selects the minute after 10:00 New York. Choose **Show demo** after each change. Leave Snapshot unused unless the inputs and installed catalogue are authorised.

- At minute 14, Active shows 15 issues. The unavailable 10:07 row is grey. Select it to see the reason. Latest issue returns to 10:14.
- At minute 15 the 10:00 issue has expired. The 10:01 issue stays active until 10:16. Issued history retains both.
- Switch between Standalone router and Common-path M15. The synthetic standalone example uses Fine direct when ready and empirical fallback at 10:03 and 10:12. Neither channel estimates which price barrier is reached first.
- Try an interval of 2.5 points. Each ready row includes both exterior tails in its total. Grey rows have no distribution.

The demonstration uses invented inputs and example parameters. It needs no external files, Git or terminal connection. Snapshot mode is separate and requires authorised inputs and matching calibration assets. Leave that mode unused for the walkthrough. Close the notebook without saving generated outputs.

## Checking a downloaded ZIP

Synthetic mode works without calibration assets. Keep the original ZIP. After installing the dependencies, run this optional check from the extracted project root in PowerShell.

```powershell
$zip = Read-Host 'Full path of the downloaded ZIP without quotation marks'
.\.venv\Scripts\python.exe -m scripts.adaptive_assets --check-zip "$zip"
```

The check reads ZIP metadata. A pointer-sized file is too small for the expected binary. Missing, ambiguous or unusable entries also block calibrated setup. Listed means only that the entry passed the inventory check. It does not prove that the contents are correct.

If the download is incomplete, stay in Synthetic demo. Obtain a complete, version-matched package from the project maintainer once approved. Extract into a new folder. Do not merge files from other versions or change checksums. An approved installation must still pass the original manifest, hash, model compatibility and release checks. A successful inventory never enables broker access.