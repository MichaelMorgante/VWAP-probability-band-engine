# 05 · Run the offline demo and understand Live

[All tutorials](README.md) · [Open Live Trading](../../notebooks/live/live_trading.ipynb) · [Windows installation](01_installation.md)

**For a first look, keep MT5 closed.** The offline demonstration uses invented prices and a simulated New York clock. It needs neither a historical data download nor a calibrated release. The notebook is for observation and sends no orders.

## First run offline

1. Open the entire project in VS Code, then open `notebooks/live/live_trading.ipynb`. Select this copy's `.venv` kernel.
2. Click **Run All** once. In section 1 look for installation details and writable runtime storage. A **LOCKED** message on Live is compatible with an offline demo.
3. In section 2, **Your MT5 setup**, expand **Development diagnostics**. Switch from **Live** to **Offline demo**. The message should mention invented prices.
4. Skip the indicator instructions in section 3. In section 4 keep **Demo NY** on **Automatic** and **Isolated offline MT5 preview** off. Click **Start model** once.
5. Wait for **RUNNING**, the synthetic label and the active forecast counts. Scroll to section 5. You should see the issue card and the heatmap once rows are available. Choose **M15**, then **M5**. The horizon and expiry on the card should change.
6. Press **Stop** beside Start or below the heatmap. These are two views of the same control. Wait for **STOPPED**. A frozen synthetic frame can remain for inspection.

### Recreate a late start

Automatic resumes the saved demo or starts at 10:00 NY. The example ends at 10:16:05 NY. For a deliberate start, while stopped open **Demo options** and choose **09:38 - eight minutes late** under **Demo NY**. Use **Rebuild session** to rebuild the synthetic example at that time. Use **Repeat demo** if the completed demo offers it. These controls apply only to the example.

Compare rows marked as reconstructed with rows created during replay. Earlier state can be reconstructed at startup without claiming the user received those forecasts in real time. A first visit before the open can show **WAITING**. Switch views only after stopping the current session.

## Connected monitoring requires separate approval

The following is a reference for an authorised read-only installation. A working demo, an eligible calendar date or saved preferences cannot unlock it. If **LOCKED** appears, stay offline. Do not change approval checks or preview settings.

1. Confirm that the authorised copy has matching calibration assets and the approved MT5 installation. Follow [indicator setup](../offline_setup.md#mt5-indicator) for that installation only.
2. Open the intended terminal and the **US100.cash M1** chart. Run all notebook cells and return to **Live**. **Automatic** is the first choice for a single running terminal. **Manual** uses the full path to the running `terminal64.exe` under **Advanced settings**. Broker time can remain automatic. A manually expected offset must agree with the observed offset.
3. Choose your **Local time**, for example `Europe/London`. Use **Save defaults** to keep preferences on this computer. A previously saved terminal is binding. A blank manual path can retain it. Use **Forget saved terminal on save** and save if deliberately removing it. Keep credentials out of the notebook.
4. In section 4, **Start model** checks approval, release compatibility, feed identity and timing. With several installations, confirm the intended one. If two processes use the same path, close the duplicate before starting. Never accept an unrecognised source.
5. Read the startup stage. During catch-up compare the reconstructed cutoff with the current target. Once **CONNECTED**, check quote age, structural and ghost readiness, forecast availability and the chart acknowledgement separately. Treat an unconfirmed chart as unavailable.
6. Press **Stop** and wait for **STOPPED** before closing the kernel. After a disconnect, check the intended connection and restart manually. Preserve the journal if the system reports a conflict.

### Four clocks to keep separate

| New York time or clock | Meaning |
|---|---|
| 07:30 NY | Earlier observations begin building context. |
| 09:00 NY | The VWAP accumulation restarts with the minute opening at 09:00. The running width retains its earlier state. |
| 09:30 NY | The operational display begins publishing the session. A late start can reconstruct earlier state. |
| Local display and broker timestamps | The selected zone changes labels. Broker clock checks govern source conversion. Neither changes the New York schedule. |

Monitoring can identify the actual company and server automatically. Instrument, quote, bid-bar, tick-volume, timestamp and calibration checks still apply. The frozen calibration was developed on FTMO observations. Predictive performance on other providers remains unverified. Historical MT5 acquisition has its own, narrower clock requirements.

**Next** · [Read the heatmap](06_reading_the_probability_heatmap.md) · [Read the overlay](07_understanding_the_overlay.md) · [Resolve a status message](08_troubleshooting.md)
