"""Offline by default. The notebook never initializes a terminal."""
import json
from datetime import timedelta
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd

from scripts import history_store as store
from src.research_data_fetcher import fetch_raw_mt5_candles

LOCK = "Download locked. Separate historical acquisition approval and a reviewed source are required."
ny = store.ny


def approved_source(days):
    # A later authorised adapter must provide a scoped context manager for
    # (connected client, verified source metadata). No user bypass or implicit login.
    raise PermissionError(LOCK)


def missing(folder, days):
    root = store.external(folder)
    if not any(root.iterdir()):
        return None, list(days)
    arch = store.Archive(root)
    pending = []
    for d in days:
        if arch.tick(d).exists() and store.mfile(d).exists():
            arch.load(d)
        else:
            pending.append(d)
    return arch, pending


def download(folder, days, progress):
    store.require(bool(days) and list(days) == sorted(set(days)) and set(days) <= set(store.sim.DAYS),
                  "Choose an approved NY interval")
    root = store.external(folder)
    arch, pending = missing(root, days)
    if not pending:
        return "All requested pairs validated. Nothing to download."
    if arch is not None:
        store.require(arch.plan is None and arch.clock == store.RAW
                      and store.read_json(root/"dataset.json").get("writer") == "NY-v1",
                      "Existing research and supplied datasets are read-only. Choose a separate empty folder.")
    with approved_source(tuple(pending)) as (api, source):
        store.require(source["broker_server"] == store.INFO["server"] and source["broker_company"]
                      and source["symbol"] == store.INFO["symbol"] and source["symbol_digits"] == 2
                      and source["symbol_point"] == .01, "Unsupported source")
        ny.ny.source(api, {"source": source})
        metadata = dict(store.INFO, clock=store.RAW, writer="NY-v1", source=source)
        store.publish(root/"dataset.json", json.dumps(metadata, sort_keys=True).encode())
        arch = store.Archive(root)
        for i, d in enumerate(pending, 1):
            progress(i, len(pending), d)
            ny.ny.source(api, {"source": source})
            lo, hi, _ = ny.clock(d)
            if store.mfile(d).exists():
                bars, identity = store.read_m1(d)
                new_bars = None
            else:
                result = fetch_raw_mt5_candles(api, ny.ny.SYMBOL, lo, hi-timedelta(minutes=1))
                store.require(all(c.status == "returned" for c in result.chunks), f"{d} missing M1 response")
                raw = result.candles
                utc = store.ftmo_us100_utc_from_raw(raw.mt5_time_raw)
                bars = raw[store.sim.BARS].copy()
                bars.insert(0, "open_ms", utc.astype("datetime64[ns, UTC]").astype("int64")//1000000)
                store.bars_ok(d, bars)
                identity = store.sha256(raw.to_csv(index=False).encode()).hexdigest()
                new_bars = store.encode(d, bars, identity)
            f = arch.tick(d)
            payload = None
            if f.exists():
                ticks = arch.ticks(d, identity)
            else:
                # Match ny_history.fetch's inclusive endpoint without writing to its frozen ROOT.
                raw = api.copy_ticks_range(ny.ny.SYMBOL, lo, hi-timedelta(seconds=1), api.COPY_TICKS_ALL)
                ticks = store.native_ticks(d, raw)
                payload = BytesIO()
                np.save(payload, raw, allow_pickle=False)
            store.sim.validate(d, bars, ticks)
            if new_bars is not None:
                store.publish(store.mfile(d), new_bars)
            if payload is not None:
                store.publish(f, payload.getvalue())
            arch.load(d)
    return "Completed and validated all selected sessions."


def storage_controls(on_change=None):
    import ipywidgets as w
    path = w.Text(description="Tick folder", value=store.saved(), placeholder="Full external folder path",
                  layout=w.Layout(width="96%"))
    browse = w.Button(description="Browse...")
    save = w.Button(description="Save folder", button_style="info")
    msg = w.HTML()

    def select(_):
        try:
            import tkinter as tk
            from tkinter.filedialog import askdirectory
            window = tk.Tk()
            try:
                # The native Windows dialog needs a mapped owner for stacking.
                window.title("Select the external tick folder")
                window.geometry("1x1+%d+%d" % (window.winfo_screenwidth()//2,
                                              window.winfo_screenheight()//2))
                window.attributes("-alpha", 0.0)
                window.attributes("-topmost", True)
                window.update_idletasks()
                window.deiconify()
                window.lift()
                window.focus_force()
                window.update()
                name = askdirectory(parent=window, mustexist=True, title="Select the external tick folder")
                if name:
                    path.value = name
            finally:
                window.destroy()
        except Exception:
            msg.value = "Paste the full folder path above and press Save folder."

    def persist(_):
        try:
            folder = store.save(path.value)
            path.value = str(folder)
            msg.value = "Saved on this computer. Reload dates in other open notebooks."
            if on_change:
                on_change()
        except Exception as exc:
            msg.value = escape(str(exc))

    browse.on_click(select)
    save.on_click(persist)
    path.observe(lambda _: setattr(msg, "value", "Press Save folder to share this change."), names="value")
    return path, w.VBox([path, w.HBox([browse, save]), msg])


def panel():
    import ipywidgets as w
    path, box = storage_controls()
    instrument = w.Dropdown(options=["US100.cash"], description="Symbol")
    session = w.Dropdown(options=["NY 07:30-15:00"], description="Session")
    years = w.Dropdown(options=["2022", "2023", "2024", "All"], description="Year")
    start, end = (w.Dropdown(description=t) for t in ("From", "Through"))
    def dates(*_):
        days = [d for d in store.sim.DAYS if years.value == "All" or d.startswith(years.value)]
        start.options = end.options = days
        start.index, end.index = 0, len(days)-1
    dates()
    years.observe(dates, names="value")
    source = w.Text(description="M1 source", placeholder="Full path to validated (only needed for import)",
                    layout=w.Layout(width="96%"))
    ingest = w.Button(description="Import existing M1", button_style="info")
    check = w.Button(description="Check coverage", button_style="success")
    fetch = w.Button(description="Download missing", disabled=True, tooltip=LOCK)
    status = w.HTML()
    bar = w.IntProgress(min=0, max=1, layout=w.Layout(width="96%"))
    details = w.HTML()
    def progress(i, n, d):
        bar.max, bar.value = n, i
        status.value = f"Checking {d} &middot; {i} / {n}"
    def action(button):
        ingest.disabled = check.disabled = True
        details.value = status.value = ""
        bar.value = 0
        try:
            days = store.sim.interval(store.sim.DAYS, start.value, end.value)
            if button is fetch:
                status.value = escape(download(path.value, days, progress))
                return
            if button is ingest:
                archive = None
                if path.value.strip():
                    root = store.external(path.value)
                    if any(root.iterdir()):
                        archive = store.Archive(root)
                issues = store.import_m1(source.value, days, progress, archive)
                label = "M1 sessions available. Check coverage before backtesting."
            else:
                archive = store.Archive(path.value)
                issues = {}
                for i, d in enumerate(days, 1):
                    progress(i, len(days), d)
                    absent = [label for label, f in (("M1",store.mfile(d)), ("ticks",archive.tick(d)))
                              if not f.is_file()]
                    if absent:
                        issues[d] = "Missing " + " and ".join(absent)
                    else:
                        try:
                            archive.load(d)
                        except Exception as exc:
                            issues[d] = str(exc)
                label = "validated pairs. Save the tick folder and open Strategy Lab."
            status.value = f"{len(days)-len(issues)} / {len(days)} {label} Issues: {len(issues)}"
            details.value = '<div style="max-height:200px;overflow:auto">' + "<br>".join(
                escape(f"{d} | {msg}") for d, msg in issues.items()) + "</div>"
        except Exception as exc:
            status.value = "Stopped. " + escape(str(exc) or type(exc).__name__)
        finally:
            ingest.disabled = check.disabled = False
    def invalidate(*_):
        status.value = details.value = ""
        bar.value = 0
    for control in (years, start, end, path, source):
        control.observe(invalidate, names="value")
    for button in (ingest, check, fetch):
        button.on_click(action)
    def wrap(*items):
        return w.HBox(items, layout=w.Layout(flex_flow="row wrap"))
    theme = """<style>
.vwap-fetch {
  color-scheme:dark; background:#0b1220!important; color:#e3edf9!important;
  padding:16px; border:1px solid #26394e; border-radius:10px;
  gap:6px; box-sizing:border-box; width:100%;
  --jp-widgets-label-color:#e3edf9; --jp-widgets-color:#e3edf9;
  --jp-widgets-input-background-color:#152339; --jp-widgets-input-color:#e3edf9;
  --jp-widgets-input-border-color:#365170; --jp-layout-color1:#0b1220;
}
.vwap-fetch .widget-label,.vwap-fetch label,.vwap-fetch .widget-html-content {
  color:#d6e4f3!important;
}
.vwap-fetch input,.vwap-fetch select,.vwap-fetch option,.vwap-fetch button {
  background:#152339!important; color:#edf6ff!important;
  border:1px solid #365170!important; border-radius:5px!important;
}
.vwap-fetch input::placeholder {color:#9ab1ca!important;opacity:1}
.vwap-fetch button {font-weight:600}
.vwap-fetch button.mod-info {background:#155e91!important;border-color:#2176ad!important}
.vwap-fetch button.mod-success {background:#11664f!important;border-color:#21856c!important}
.vwap-fetch button:enabled:hover {filter:brightness(1.24)}
.vwap-fetch button:disabled {background:#1b293a!important;color:#a5b8cb!important;opacity:1!important}
.vwap-fetch :is(input,select,button):focus-visible {outline:2px solid #66d8ff!important}
.vwap-fetch .progress {background:#23364b!important}
.vwap-fetch .progress-bar {background:#47ddba!important}
.vwap-fetch .fetch-lock {color:#afc3d7;font-size:12px}
</style>"""
    panel_box = w.VBox([wrap(instrument, session), wrap(years, start, end), box, source,
                   wrap(ingest, check, fetch), w.HTML(theme + '<div class="fetch-lock">' + escape(LOCK) + '</div>'),
                   bar, status, details])
    panel_box.add_class("vwap-fetch")
    return panel_box
