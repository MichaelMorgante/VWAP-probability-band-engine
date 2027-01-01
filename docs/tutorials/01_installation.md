# 01 · Install the project on Windows

[All tutorials](README.md) · [Detailed setup and recovery](../offline_setup.md)

**Goal** — open the notebook controls and verify the installation without connecting to a broker. Allow internet access for the initial package installation. You can keep MT5 closed.

## Prepare one complete copy

1. Install **64-bit CPython 3.11 or 3.12** on Windows x64. Install **VS Code** and its **Python** and **Jupyter** extensions.
2. On the GitHub revision containing this guide, choose **Code → Download ZIP**. Use **Extract All**. Choose a short writable location, for example `C:\Projects\VWAP`. Do not work inside the ZIP.
3. In VS Code choose **File → Open Folder**. Choose the inner directory where you can see `README.md`, `notebooks`, `scripts`, `src` and `requirements-inspection.txt` together. If you only see one more project folder, open that folder.
4. Open **Terminal → New Terminal** and use PowerShell. Check the current location with the command below. It should print `True`.

```powershell
Test-Path .\requirements-inspection.txt
```

## Install once

On a new copy with Python 3.11, run the following command **once**. For Python 3.12 replace `-3.11` with `-3.12`. Use only the version you installed.

```powershell
py -3.11 -m scripts.adaptive_runtime --setup-notebook
```

The installer creates a private Python environment named `.venv` inside this project, installs the notebook packages and runs setup checks. Wait for **Setup complete**. Leave this environment in its original folder. You do not need to activate it manually.

**Already have a working .venv?** Skip the installer and select that environment below. If installation stopped halfway, follow [Existing installation and troubleshooting](../offline_setup.md#existing-installation-and-troubleshooting). Keep your existing environment and data intact.

## Select the kernel

The kernel is the Python process that runs a notebook. A terminal showing `(.venv)` does not guarantee that an open notebook uses the same Python.

1. Open [Live Trading](../../notebooks/live/live_trading.ipynb) in VS Code from `notebooks/live/`.
2. Click the kernel name or **Select Kernel** at the upper right. Choose the interpreter from this project's `.venv\Scripts\python.exe`. If needed, use **Select Another Kernel → Python Environments**.
3. Click **Run All** once. Wait for the setup panel and controls. On your first visit, check **Installation details and calibration availability**.
4. In section 2 expand **Development diagnostics** and choose **Offline demo**. In section 4 press **Start model**. Look for the synthetic status and a populated heatmap in section 5.
5. Press **Stop** once. Wait for **STOPPED** before closing the kernel.

The default Live page can show **LOCKED**. This is an access status. Offline demo uses invented prices and works independently of the calibrated release. Missing calibration objects still block calibrated use. A file listed by the installer must also pass the relevant integrity checks before that use.

## On your next visit

Open the same folder, choose the same kernel in whichever notebook you need and click **Run All**. On another computer, start with a fresh extraction and environment. Market data, personal settings and journals stay local.

**Next** · [Explore the demo controls](05_running_the_live_model.md) or [prepare one historical session](02_downloading_historical_data.md). If no controls appear, see [kernel and setup problems](08_troubleshooting.md#installation-and-kernel).
