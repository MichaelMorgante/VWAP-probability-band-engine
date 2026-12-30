# Adaptive VWAP | Windows quick start

Use the ordinary GitHub repository download for a revision you are authorised to use. No separately assembled application ZIP is needed. The synthetic example needs no Git, MT5, data subscription, calibration package, private paths or credentials. This build has no connected or historical notebook run. Keep isolated preview off.

## 1. Prepare the project

Install 64-bit CPython 3.11 or 3.12 and VS Code with the Python and Jupyter extensions. On the GitHub revision containing this guide choose **Code > Download ZIP**, then **Extract All** into a short writable path. If you already have that revision, use its existing folder. Do not download individual notebooks. Open the inner folder containing `src`, `scripts`, `notebooks` and `requirements-inspection.txt` in VS Code. Open a PowerShell terminal there.

## 2. Install once

For a fresh download with 64-bit Python 3.11, run this command in the project folder.

~~~powershell
py -3.11 -m scripts.adaptive_runtime --setup-notebook
~~~

For Python 3.12 use `-3.12`. The command creates `.venv`, installs the packages in `requirements-inspection.txt` and runs the dependency and offline notebook checks. It requires a package index or configured local wheels. It leaves an existing `.venv` alone. There is no activation command or PowerShell policy change. Keep research packages in a separate environment.

Wait for **Setup complete**. The checks use invented data. Missing calibration assets are reported separately and do not prevent the offline demo. No broker or historical feed is opened.

## 3. Open the notebook

Open `notebooks/live_trading.ipynb`. Choose **Select Kernel** and the interpreter in this project's `.venv`. Use **Run All** once.

1. Section 1 should say **Ready for offline demo**. Installation details include the calibration file inventory. Leave **Offline demo** selected in section 2. Skip the MT5 step.
2. Press **Start model** in section 4. The notebook resumes the saved simulation automatically. There is no start time to enter.
3. Section 5 updates automatically. Choose M1, M5 or M15. Each row gives a distribution for the bid at expiry. Grey rows indicate unavailable forecasts. Use **Details** for history, routes, intervals and tails.
4. Press **Stop** in section 4. The last display freezes. After a restart use **Run All** and **Start model**. Once the demo ends use **Repeat demo** to start a new example and retain the previous journal.

### Remember settings on this PC

While stopped, choose a mode and local time zone in section 2. Choose a horizon and bin width in section 5 while the offline view is available. Return to section 2 and press **Save defaults**. The current choices are stored in desk-settings.json under the local runtime folder. Live can also remember the supported terminal path. Use **Forget saved terminal on save** and save again to remove it. Never enter credentials or commit personal paths or notebook outputs.

On the next Run All, the notebook restores those defaults and waits for you. Saving Live or Historical leaves Start locked. Neither the isolated preview folder nor any approval, login or account details are saved. The demo still uses invented prices. Recovery uses its separate committed journal.

### Optional demo controls

A fresh automatic demo begins at 10:00 New York so there are already several forecast rows. The example ends at 10:16:05. **Demo options** contains test times. For example, 09:38 simulates joining eight minutes after the 09:30 open and 10:12 simulates joining 42 minutes late. Both use the original estimator context. These are simulated clocks only. Leave the isolated chart preview off. Live and Historical are locked in this build.

**Rebuild session** starts a separate demo. Normal restart uses the saved journal. A selected earlier time cannot rewind it. Displayed London time follows daylight saving.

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
