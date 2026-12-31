"""Run All stays offline. Download missing explicitly requests supported NY history."""
import json
from contextlib import contextmanager
from datetime import timedelta
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd

from scripts import history_store as store
from src.research_data_fetcher import fetch_raw_mt5_candles

ny = store.ny


class ChooseInstallation(RuntimeError):
    def __init__(self, paths):
        self.paths = tuple(paths)
        super().__init__("Multiple terminals. Select Manual, choose the running executable and retry.")


@contextmanager
def historical_source(days, terminal=None):
    """Validate dates before discovery. Bind one running installation for the request."""
    store.require(bool(days) and tuple(sorted(set(days))) == days
                  and set(days) <= set(store.sim.DAYS), "Unsupported historical dates")
    from scripts import run_adaptive_shadow as identity
    from src.research_data_diagnostics import capture_mt5_source

    automatic = terminal is None
    requested = None if automatic else identity.demo_terminal(
        terminal, store.INFO["symbol"], identity.SERVER)
    running = identity._running_terminals()
    if not running:
        raise RuntimeError("Open the intended FTMO terminal before downloading.")
    try:
        path, process = identity._choose_terminal(requested, automatic, running)
    except identity.TerminalChoice as exc:
        raise ChooseInstallation(exc.paths) from exc

    import MetaTrader5 as api
    identity._same_terminal(path, process, automatic)
    try:
        if not api.initialize(str(path), timeout=15000):
            raise RuntimeError("MT5 connection failed. Verify the selected running terminal.")
        identity._same_terminal(path, process, automatic)
        session = identity.require_connection(api, path)
        try:
            store.require_historical_clock(*session[2])
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        symbol = ny.ny.SYMBOL
        fields = ("broker_company","broker_server","symbol","symbol_digits","symbol_point")

        instrument = identity.native_instrument(api)
        from types import SimpleNamespace
        view = SimpleNamespace(account_info=api.account_info, terminal_info=api.terminal_info,
                               symbol_info=lambda _: instrument)
        captured = capture_mt5_source(view, symbol)
        source = {key: captured[key] for key in fields}

        if (source["broker_company"], source["broker_server"]) != session[2]:
            raise RuntimeError("FTMO account source changed during identification.")

        def verify():
            identity._same_terminal(path, process, automatic)
            identity.require_connection(api, path, session)
            ny.ny.source(api, {"source": source})
            identity.native_instrument(api)

        verify()
        yield api, source, verify
    finally:
        api.shutdown()


def missing(folder, days, progress):
    root = store.external(folder)
    if not any(root.iterdir()):
        return None, list(days)
    arch = store.Archive(root)
    pending = []
    for i, d in enumerate(days, 1):
        progress(i, len(days), "Checking local files " + d)
        if arch.tick(d).exists() and arch.candle(d).exists():
            arch.load(d)
        else:
            pending.append(d)
    return arch, pending


def download(folder, days, progress, terminal=None):
    days = tuple(days)
    store.require(bool(days) and days == tuple(sorted(set(days))) and set(days) <= set(store.sim.DAYS),
                  "Choose an approved NY interval")
    root = store.external(folder)
    arch, pending = missing(root, days, progress)
    if not pending:
        return f"{arch.feed[0]} | {arch.feed[1]} | All requested pairs validated. Nothing to download."
    if arch is not None:
        store.require(arch.plan is None and arch.clock == store.RAW
                      and store.read_json(root/"dataset.json").get("writer") == "NY-v1",
                      "Existing research and supplied datasets are read-only. Choose a separate empty folder.")
    progress(0, len(pending), "Verifying terminal and FTMO source")
    with historical_source(tuple(pending), terminal) as (api, source, verify):
        metadata = dict(store.INFO, server=source["broker_server"], clock=store.RAW,
                        writer="NY-v1", source=source)
        feed = store.dataset_feed(metadata)
        store.require(arch is None or arch.feed == feed,
                      "Tick folder belongs to another source. Choose a new empty folder for this server.")
        store.require(arch is not None or not any(root.iterdir()), "Folder changed. Check it and retry.")
        store.publish(root/"dataset.json", json.dumps(metadata, sort_keys=True).encode())
        arch = store.Archive(root)
        store.require(arch.feed == feed and arch.plan is None and arch.metadata == metadata,
                      "Tick folder changed during setup. Select the intended folder again.")
        for i, d in enumerate(pending, 1):
            progress(i-1, len(pending), "Retrieving " + d)
            try:
                acquire_day(arch, d, api, verify)
            except Exception as exc:
                raise RuntimeError(f"{d} stopped after {i-1} new pairs. {exc} "
                                   "Check coverage and retry missing dates.") from exc
            progress(i, len(pending), "Validated " + d)
    return (f"{feed[0]} | {feed[1]} | {len(days)} validated pairs. {len(pending)} completed, "
            f"{len(days)-len(pending)} reused. Load dates in Strategy Lab.")


def acquire_day(arch, d, api, verify):
    store.sim.clock_for(d)
    lo, hi, _ = ny.clock(d)
    f = arch.tick(d)
    store.require(f.resolve() == f and arch.candle(d).resolve() == arch.candle(d),
                  "Redirected session path")
    new_bars = payload = None
    if arch.candle(d).exists():
        bars, identity = store.read_m1(d, arch.feed)
    else:
        verify()
        result = fetch_raw_mt5_candles(api, ny.ny.SYMBOL, lo, hi-timedelta(minutes=1))
        verify()
        store.require(result.chunks and all(c.status == "returned" for c in result.chunks),
                      "No M1 history. Check broker retention and MT5 Max bars in chart.")
        raw = result.candles
        utc = store.ftmo_us100_utc_from_raw(raw.mt5_time_raw)
        bars = raw[store.sim.BARS].copy()
        bars.insert(0, "open_ms", utc.astype("datetime64[ns, UTC]").astype("int64")//1000000)
        store.bars_ok(d, bars)
        identity = store.sha256(raw.to_csv(index=False).encode()).hexdigest()
        new_bars = store.encode(d, bars, identity, arch.feed)
    if f.exists():
        ticks = arch.ticks(d, identity)
    else:
        verify()
        # Preserve ny_history.fetch's historical inclusive endpoint.
        raw = api.copy_ticks_range(ny.ny.SYMBOL, lo, hi-timedelta(seconds=1), api.COPY_TICKS_ALL)
        verify()
        store.require(raw is not None and len(raw), "No native tick history returned for this session.")
        ticks = store.native_ticks(d, raw)
        payload = BytesIO()
        np.save(payload, raw, allow_pickle=False)
    store.sim.validate(d, bars, ticks)
    verify()
    arch.verify_folder()
    if new_bars is not None:
        store.publish(arch.candle(d), new_bars)
    if payload is not None:
        store.publish(f, payload.getvalue())
    arch.load(d)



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
    notice = ("Downloads use the supported FTMO historical clock and remember your tick folder. "
              "Interrupt the kernel to pause. Retry the same range to resume.")
    fetch = w.Button(description="Download missing", button_style="info", tooltip=notice)
    mode = w.ToggleButtons(description="Terminal", options=["Automatic","Manual"])
    selection = w.Combobox(description="MT5 path", placeholder="Select or enter the full running terminal64.exe path",
                           layout=w.Layout(width="96%", display="none"))
    def configure(*_):
        selection.layout.display = "" if mode.value == "Manual" else "none"
    mode.observe(configure, names="value")
    status = w.HTML()
    bar = w.IntProgress(min=0, max=1, layout=w.Layout(width="96%"))
    details = w.HTML()
    def progress(i, n, d):
        bar.max, bar.value = n, i
        status.value = f"{escape(d)} &middot; {i} / {n}"
    def action(button):
        ingest.disabled = check.disabled = fetch.disabled = True
        details.value = status.value = ""
        bar.value = 0
        try:
            days = store.sim.interval(store.sim.DAYS, start.value, end.value)
            if button is fetch:
                terminal = None if mode.value == "Automatic" else selection.value.strip()
                if terminal == "":
                    raise ValueError("Select a running terminal or enter the full executable path.")
                folder = store.external(path.value)
                result = download(folder, days, progress, terminal)
                if str(folder) != store.saved():
                    try:
                        store.save(folder)
                        path.value = str(folder)
                    except (ValueError, OSError) as exc:
                        result += " Could not remember the folder. Use Save folder. " + str(exc)
                status.value = escape(result)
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
                    absent = [label for label, f in (("M1",archive.candle(d)), ("ticks",archive.tick(d)))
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
        except ChooseInstallation as exc:
            selection.options = exc.paths
            selection.value = ""
            mode.value = "Manual"
            status.value = escape(str(exc))
        except KeyboardInterrupt:
            status.value = "Interrupted. Completed sessions retained. Check coverage and retry to resume."
        except Exception as exc:
            status.value = "Stopped. " + escape(str(exc) or type(exc).__name__)
        finally:
            ingest.disabled = check.disabled = False
            fetch.disabled = False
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
                   wrap(ingest, check, fetch), w.HTML(theme + '<div class="fetch-lock">' + escape(notice) + '</div>'),
                   bar, status, details, mode, selection])
    panel_box.add_class("vwap-fetch")
    return panel_box
