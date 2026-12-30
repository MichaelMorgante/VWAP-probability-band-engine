# Adaptive VWAP | Windows quick start

Use the ordinary GitHub repository download for a revision you are authorised to use. No separately assembled application ZIP is needed. The synthetic example needs no Git, MT5, data subscription, calibration package, private paths or credentials. This build has no connected or historical notebook run. Keep isolated preview off.

## 1. Prepare the project

Install 64-bit CPython 3.11 or 3.12 and VS Code with the Python and Jupyter extensions. On the GitHub revision containing this guide choose **Code > Download ZIP**, then **Extract All** into a short writable path. If you already have that revision, use its existing folder. Do not download individual notebooks. Open the inner folder containing `src`, `scripts`, `notebooks` and `requirements-inspection.txt` in VS Code. Open a PowerShell terminal there.

## 2. Install once

Paste this block once in the fresh folder. It installs the notebook dependencies, including the numerical core. Do not install the separate research requirements in this environment. For 3.12 replace `-3.11` with `-3.12`. Installation requires a package index or configured local wheels. The check uses generated observations offline. No script activation or execution policy change is needed.

```powershell
& {
    if (!(Test-Path -LiteralPath '.\requirements-inspection.txt' -PathType Leaf)) { throw 'Open the extracted project root' }
    if (Test-Path -LiteralPath '.\.venv') { throw 'Use a fresh folder or the existing installation below' }
    $ErrorActionPreference = 'Stop'
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Check the installed Python version' }
    $python = '.\.venv\Scripts\python.exe'
    & $python -m pip install -r requirements-inspection.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Check package compatibility' }
    & $python -m scripts.adaptive_runtime --notebook
    if ($LASTEXITCODE -ne 0) { throw 'Offline check failed' }
}
```

Expect `PASS | SYNTHETIC INSTALLATION CHECK` and `Notebook imports ready`. These confirm the short numerical check and notebook imports. Verify the widget display in step 3. The short sample ends at 09:07 New York with a Gaussian fallback before the first operational forecast. The check removes its temporary journal and publications. It does not start the model.

## 3. Open the notebook

Open `notebooks/live_trading.ipynb`. Choose **Select Kernel** and the Python interpreter in this copy's `.venv`. Use **Run All** once.

1. Section 1 should show **SYNTHETIC SETUP**, clock support and a writable runtime. Calibration files can be missing or pointer-sized in this mode. Their status is separate from the synthetic check.
2. In section 2 leave **Synthetic** selected. Section 3 needs no action. Leave isolated preview unchecked.
3. In section 4 expect **STOPPED**. Press **Start model** and wait for **RUNNING**. Auto starts a fresh session at 10:00 NY or resumes the saved synthetic clock. Choose a later time for explicit catch-up.
4. Section 5 updates automatically. Choose M1, M5 or M15. Each row represents a forecast for the bid at expiry. Grey indicates unavailable. Details follows the latest issue. Pick an earlier issue to hold it while visible. Choose Latest issue to follow again. History, routing, intervals and exterior tails are available there.
5. Press **Stop** in section 4 and wait for **STOPPED**. A frozen display is retained. After a restart use **Run All** and **Start model** to resume. **Rebuild session** starts a separate synthetic journal. Use it to repeat the example after 10:16:05 NY.

The operational start is 09:30 New York. A 10:12 example reconstructs the intervening 42 minutes with the earlier estimator context. The London display clock follows daylight saving. Reconstructed and during-replay labels describe synthetic history.

## Existing installation and troubleshooting

Open the same project and select the same kernel on later visits. To repair an interrupted package installation in this copy, run the following commands one at a time. Stop at the first error.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-inspection.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.adaptive_runtime --notebook
```

- If `py` is unavailable, use the full path to the installed 64-bit Python executable with PowerShell's call operator and omit the launcher version flag.
- For missing widgets, modules or clock data, check the selected kernel, restart it and run all cells in order. If another copy is loaded, close that kernel and open the correct project folder.
- If files are missing, extract the approved package into a fresh folder. Recreate the environment on a different computer. Never copy a virtual environment, journal or personal settings into the package.
- Output defaults to `.vwap-adaptive` under your home folder and is created automatically. For a different writable location set `VWAP_RUNTIME_DIR` outside the project before starting VS Code. Relative paths resolve from the project root. Leave `VWAP_INPUT_DIR` unset. If configured, it must exist and be separate from output. No setting grants access to data.
- For the smaller command-line check alone, install `requirements-offline.txt` in a fresh environment. Run `python -m scripts.adaptive_runtime` with that interpreter. The notebook needs the inspection profile, which includes that core.

## Strategy Lab

The operational notebook does not need a research checkout. The existing Strategy Lab reproduces registered historical results. Its first cell verifies the research branch, admission register, geometry metadata, proposals and fixed paths before the interactive controls can run. A GitHub download lacks the checkout metadata and private checkpoints. Installing Git, naming a branch or setting the operational input folder cannot supply those records. The historical archive also inherits a fixed location from the original acquisition workflow. Keep approved reproductions in their original environment.

## ZIP and calibration status

Section 1 checks file metadata in the extracted folder. For a separately authorised original ZIP, you can also inspect its directory listing from this installation. Substitute the actual ZIP path and keep the quotes.

```powershell
.\.venv\Scripts\python.exe -m scripts.adaptive_assets --check-zip "C:\Example\project.zip"
```

Both checks flag a missing entry or a pointer-sized Parquet or NPZ file. The ZIP command exits unsuccessfully for an incomplete inventory. This blocks calibrated use. Synthetic playback remains independent. Listed only means the entry passed the metadata checks. A larger corrupt file can also pass. The existing manifest, hashes, release identity and model compatibility checks still apply before any authorised calibrated use.

[GitHub's archive settings](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/managing-git-lfs-objects-in-archives-of-your-repository) determine whether the download includes Git LFS objects. If the files are absent, use Synthetic. Calibrated use requires separately authorised matching release objects and successful integrity and compatibility checks. Report missing objects to the maintainer. Never combine releases, rename pointers or change checksums.

## Other platforms

For offline checks on macOS or Linux use a compatible 64-bit Python 3.11 or 3.12. Run each command separately and stop on the first failure.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-inspection.txt
.venv/bin/python -m pip check
.venv/bin/python -m scripts.adaptive_runtime --notebook
```

For 3.12 substitute `python3.12`. Select this environment in VS Code. Windows MT5 operation is outside this check.
