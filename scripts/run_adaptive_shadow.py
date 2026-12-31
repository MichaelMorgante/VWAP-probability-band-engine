"""Read-only future-session provisional shadow; explicit activation required."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import time

from scripts.adaptive_runtime import ROOT, SYMBOL, SERVER, demo_terminal, source_identity, feed_key
from scripts.adaptive_assets import model_id
from src.adaptive_clock import NY,SessionClock
from src.adaptive_prospective import FIRST_SHADOW,load_approved
from src.adaptive_mt5_feed import MT5HistoryReader
from src.adaptive_journal import JournalSession
from src.adaptive_shadow import ShadowPolicy,ShadowAdmission
from src.adaptive_snapshot import write_atomic_text,write_snapshot
from src.adaptive_overlay import london_open_ms,shadow_publication,invalidate_overlay

def require_connection(api, terminal, expected=None, *, overlay=None):
    """Read-only source identity shared by history and the gated monitor."""
    from pathlib import PureWindowsPath
    info = api.terminal_info()
    if (not info or not info.connected or not info.path or not info.data_path
            or PureWindowsPath(info.path) != terminal.parent
            or not PureWindowsPath(info.data_path).is_absolute()):
        raise RuntimeError("Disconnected or unexpected MT5 terminal.")
    directory = PureWindowsPath(info.data_path)
    if overlay is not None and PureWindowsPath(overlay).parent != directory/"MQL5"/"Files":
        raise RuntimeError("Unexpected terminal overlay location.")
    account = api.account_info()
    if not account or type(account.login) is not int or account.login <= 0:
        raise RuntimeError("No connected MT5 account. Check the selected terminal.")
    try:
        feed = source_identity(account.company, account.server)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    current = account.login, directory, feed
    if expected is not None and current != expected:
        raise RuntimeError("MT5 account, source or terminal data directory changed.")
    return current


def native_instrument(api):
    instrument = api.symbol_info(SYMBOL)
    if (instrument is None or instrument.name != SYMBOL or instrument.digits != 2
            or instrument.point != .01 or getattr(instrument, "custom", None) is not False
            or getattr(instrument, "chart_mode", None) != 0  # SYMBOL_CHART_MODE_BID
            or getattr(instrument, "currency_profit", None) != "USD"):
        raise RuntimeError("Expected native US100.cash bid bars, USD, 2 digits and point 0.01.")
    return instrument


def now_ms():
    return time.time_ns()//1_000_000


CANDIDATE = "079eae11c53a93b06be0a8c42987dfd2a6c965d78737dc4a9c1d372df92ed299"


class TerminalChoice(RuntimeError):
    """An authorised scan found installations that need operator selection."""
    def __init__(self, paths):
        super().__init__("Confirm the intended running installation")
        self.paths = tuple(map(str, paths))


def _session_id(pid):
    import ctypes
    session = ctypes.c_uint32()
    if not ctypes.windll.kernel32.ProcessIdToSessionId(pid, ctypes.byref(session)):
        raise RuntimeError("Cannot verify the Windows session")
    return session.value


def _running_terminals():
    """For an explicit historical request or an approved monitor start only."""
    import os
    if os.name != "nt":
        raise RuntimeError("Use the supported Windows installation")
    import psutil  # already installed with ipykernel
    mine = _session_id(os.getpid())
    found = {}
    try:
        for pid in psutil.pids():
            try:
                process = psutil.Process(pid)
                if process.name().casefold() != "terminal64.exe":
                    continue
            except psutil.NoSuchProcess:
                continue
            if _session_id(pid) != mine:
                continue
            path = demo_terminal(process.exe(), SYMBOL, SERVER)
            if not process.is_running() or path in found:
                raise RuntimeError("Terminal identity is uncertain. Leave one instance per path open.")
            found[path] = process
    except psutil.Error as exc:
        raise RuntimeError("Unable to identify running terminals reliably") from exc
    return found


def _choose_terminal(requested, automatic, running):
    if not running:
        raise RuntimeError("Open the intended MT5 terminal before Start")
    if requested is not None and requested not in running:
        raise RuntimeError("Selected terminal is not running. Check Advanced settings.")
    if automatic and len(running) != 1:
        raise TerminalChoice(running)
    if automatic and requested is None:
        requested = next(iter(running))
    if requested is None:
        raise ValueError("Manual mode requires a terminal path")
    return requested, running[requested]


def _same_terminal(path, process, automatic):
    running = _running_terminals()
    other = running.get(path)
    if (other is None or (automatic and len(running) != 1)
            or other.pid != process.pid or other.create_time() != process.create_time()
            or not process.is_running()):
        raise RuntimeError("Running terminal changed. Review the selection and restart.")


def _verified_offset(expected, check):
    from src.mt5_clock import detect_mt5_timestamp_offset_minutes
    check()
    actual = detect_mt5_timestamp_offset_minutes(SYMBOL)
    check()
    if type(actual) is not int or abs(actual)>840 or actual%15:
        raise RuntimeError("Could not verify the terminal clock")
    if expected is not None and (type(expected) is not int or actual != expected):
        raise RuntimeError("Verified broker time differs from the manual UTC offset")
    return actual


def desk_worker(terminal, offset, events, *, stop_event, automatic=False):
    """Run the existing gated worker. The notebook receives metadata, never an MT5 handle."""
    from contextlib import closing
    import sqlite3
    from types import SimpleNamespace
    from scripts.adaptive_runtime import desk_activation, runtime_paths
    if stop_event.is_set():
        return
    activation = desk_activation()
    day = datetime.now(NY).date()
    if (day < FIRST_SHADOW or activation is None or not activation.is_file()
            or activation.resolve() != activation or activation.is_symlink()):
        raise PermissionError("Separate local monitoring approval required")
    if type(automatic) is not bool or (automatic and offset is not None):
        raise ValueError("Automatic mode requires clock detection")
    if offset is not None and (type(offset) is not int or abs(offset)>840 or offset%15):
        raise ValueError("Invalid expected server clock offset")
    clock = SessionClock(day)
    if now_ms() >= clock.at(14,0):
        raise RuntimeError("New York session closed")
    directory = runtime_paths(require_inputs=False)[0]/"provisional"/day.isoformat()
    if directory.resolve()!=directory or activation.is_relative_to(directory):
        raise ValueError("Keep approvals and session files separate")
    directory.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(activation=activation, terminal=terminal, offset_minutes=offset,
                           automatic=automatic,
                           journal=directory/"session.sqlite", state=directory/"state.json",
                           overlay=None, delay_ms=3000, overlap_ms=120000, freshness_ms=5000)
    lock = directory/"writer.sqlite"
    if any(p.is_symlink() or p.resolve()!=p for p in (lock,args.journal,args.state)):
        raise ValueError("Unexpected session path")
    with closing(sqlite3.connect(lock,timeout=0)) as owner:
        try:
            owner.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("Check for another running notebook") from exc
        if now_ms()<clock.context_ms:
            events.put("Waiting for 07:30 NY context")
            while now_ms()<clock.context_ms:
                if stop_event.wait(1):
                    return
        if datetime.now(NY).date()!=day:
            raise RuntimeError("Start again for the new NY date")
        events.put("Checking approval and frozen assets")
        run(args,stop_event=stop_event,events=events)


def desk_source(state, overlay, identity, calibration, policy, offset):
    from scripts.adaptive_publication import read_shadow_pair
    from src.adaptive_m15_view import release_index
    from functools import partial
    read = partial(read_shadow_pair, state, overlay, session=calibration.session,
                   model_id=identity, candidate_id=calibration.candidate_id,
                   policy=policy, offset_minutes=offset)
    return read, release_index(calibration), overlay


def _write_display(writer, *args, before=None):
    """Retry only the local atomic write. Never advance or replay the journal."""
    for delay in (0, .02, .05, .10):
        if delay:
            time.sleep(delay)
        if before is not None:
            before()
        try:
            return writer(*args)
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            if delay == .10:
                raise RuntimeError(
                    f"Cannot update {Path(args[0]).name}. Check file locks and write access."
                ) from exc


class _Stopped(Exception):
    pass


class _SessionReads:
    """Check both sides of every history call, including restart comparisons."""
    def __init__(self, mt5, check):
        self._mt5, self._check = mt5, check
        self.COPY_TICKS_ALL = mt5.COPY_TICKS_ALL
        self.TIMEFRAME_M1 = mt5.TIMEFRAME_M1

    def _read(self, method, args):
        self._check()
        rows = method(*args)
        self._check()
        return rows

    def copy_ticks_range(self, *args):
        return self._read(self._mt5.copy_ticks_range, args)

    def copy_rates_range(self, *args, presentation_only=False):
        rows = self._read(self._mt5.copy_rates_range, args)
        # Activity is the native completed M1 field, never a reconstructed quote count.
        if rows is not None and not presentation_only:
            for row in rows:
                volume = float(row["tick_volume"])
                if not volume.is_integer() or volume <= 0:
                    raise ValueError("Expected positive native M1 tick volume.")
        return rows


def run(args, *, stop_event=None, events=None):
    def notify(note):
        if events is not None:
            events.put(note)

    """Optional local cancellation. The operator still owns the approval gate."""
    def stopped():
        return stop_event is not None and stop_event.is_set()

    def pause():
        if stop_event is None:
            time.sleep(0.5)
        else:
            stop_event.wait(0.5)

    if stopped():
        return
    d=datetime.now(NY).date()
    if d<FIRST_SHADOW:
        raise PermissionError("Protected 2026 and earlier dates are not available for shadow use")
    if events is not None:
        import json
        from datetime import date
        record = json.loads(Path(args.activation).read_text(encoding="utf-8"))
        if (not isinstance(record,dict) or record.get("candidate_id")!=CANDIDATE
                or not date.fromisoformat(record["approved_from"])<=d<=date.fromisoformat(record["approved_until"])):
            raise PermissionError("No approval for this candidate and NY date")
    candidate=load_approved(ROOT,args.activation)
    if candidate.candidate_id != CANDIDATE:
        raise PermissionError("Unexpected prospective candidate")
    c=candidate.for_session(d)
    policy=ShadowPolicy(args.delay_ms,args.overlap_ms,args.freshness_ms)
    clock=SessionClock(d)
    if not clock.context_ms<=now_ms()<clock.at(14,0)+60000:
        raise RuntimeError("Start within the approved native NY session")
    automatic = events is not None and getattr(args, "automatic", False) is True
    raw = getattr(args, "terminal", None)
    terminal = None if automatic and raw is None else demo_terminal(raw, SYMBOL, SERVER)
    journal = Path(args.journal)
    def allowed():
        if datetime.now(NY).date()!=d or (events is not None and not clock.context_ms<=now_ms()<clock.at(14,0)):
            raise RuntimeError("Outside today's NY session")
    if events is not None and journal.parent.name!=d.isoformat():
        raise RuntimeError("Unexpected journal date")
    if stopped():
        return
    allowed()
    notify("Checking running MT5 installations")
    terminal, process = _choose_terminal(terminal, automatic, _running_terminals())
    if (not Path(terminal).is_file() or Path(terminal).resolve() != Path(terminal)):
        raise ValueError("Expected a local, unredirected terminal executable")
    state=Path(args.state)

    def checked_overlay(path):
        overlay=Path(path)
        if (any(p.resolve() != p.absolute() for p in (overlay,state,journal))
                or tuple(x.lower() for x in overlay.parent.parts[-2:]) != ("mql5","files")
                or terminal in (state.resolve(), journal.resolve(), overlay.resolve())
                or len({state.resolve(),journal.resolve(),overlay.resolve(),Path(args.activation).resolve()})!=4
                or state.name.lower() in ("live_state.json","live_context.json")
                or overlay.name.lower()!="adaptive_overlay.frame"):
            raise ValueError("Distinct adaptive-only journal and publication paths required")
        if not overlay.parent.is_dir() or overlay.is_symlink():
            raise ValueError("The selected terminal needs its own local MQL5 Files directory")
        return overlay
    overlay=checked_overlay(args.overlay) if events is None else None
    if stopped():
        return
    publishing = False
    # Only after date and Master Audit approval checks is MT5 imported/connected.
    connected = False
    try:
        if stopped():
            return
        if events is not None and (datetime.now(NY).date()!=d or not clock.context_ms<=now_ms()<clock.at(14,0)):
            raise RuntimeError("Outside the NY session")
        notify("Checking the selected running terminal")
        import MetaTrader5 as mt5
        allowed()
        _same_terminal(terminal,process,automatic)
        allowed()
        if stopped():
            return
        if not mt5.initialize(str(terminal)):
            raise RuntimeError("MT5 initialization failed")
        connected = True
        if stopped():
            return
        allowed()
        _same_terminal(terminal,process,automatic)
        allowed()
        if overlay is None:
            info = mt5.terminal_info()
            if info is None or not info.data_path or not Path(info.data_path).is_absolute():
                raise RuntimeError("Cannot identify the selected terminal data folder")
            overlay = checked_overlay(Path(info.data_path)/"MQL5"/"Files"/"adaptive_overlay.frame")
        account_id = require_connection(mt5, terminal, overlay=overlay.resolve())
        feed = account_id[2]
        notify(f"{feed[0]} | {feed[1]} | verifying market clock")
        if events is not None:
            # Separate daily notebook journals. Keep the existing single-writer lock.
            journal = journal.with_name("session-" + feed_key(feed) + ".sqlite")
            if journal.is_symlink() or journal.resolve() != journal.absolute():
                raise ValueError("Unexpected source journal path")
            overlay = checked_overlay(overlay)
        publishing = True
        _write_display(invalidate_overlay, overlay)
        _write_display(write_snapshot, state, {"schema_version":1,"mode":"provisional_shadow",
                              "feed_status":"starting","structural_ready":False,"ghost_ready":False})

        def check(*, instrument=True):
            if stopped():
                raise _Stopped()
            allowed()
            if not process.is_running():
                raise RuntimeError("Selected terminal exited. Reopen it and press Start again.")
            require_connection(mt5, terminal, account_id, overlay=overlay.resolve())
            if instrument:
                native_instrument(mt5)
            if stopped():
                raise _Stopped()

        reads = _SessionReads(mt5, check)
        check(instrument=False)
        if not mt5.symbol_select(SYMBOL,True):
            raise RuntimeError("Supported symbol unavailable")
        check()
        offset = _verified_offset(args.offset_minutes, check)
        sign = "+" if offset >= 0 else "-"
        notify(f"Broker clock verified | UTC{sign}{abs(offset)//60:02d}:{abs(offset)%60:02d}")
        # London open is presentation-only and outside the native engine context.
        ldn=(london_open_ms(clock)+offset*60000)//1000
        def london():
            rates=reads.copy_rates_range(SYMBOL,mt5.TIMEFRAME_M1,ldn,ldn,presentation_only=True)
            if rates is None or len(rates)!=1 or int(rates[0]["time"])!=ldn:
                return None
            return float(rates[0]["open"])
        l1,l2=london(),london()
        london_open=l1 if l1==l2 and l1 is not None and l1>0 else None
        if stopped():
            return
        reader=MT5HistoryReader(reads,c,SYMBOL,offset_minutes=offset,provisional=True)
        # Compound identity must stay unambiguous even if a broker label contains punctuation.
        import json
        source = json.dumps(["mt5-provisional", *feed, SYMBOL, offset, "all",
                             policy.delay_ms, policy.overlap_ms, policy.freshness_ms],
                            separators=(",", ":"))
        identity = model_id(ROOT)
        notify("Checking saved session" if journal.exists() else "Preparing session")
        with JournalSession(journal,c,symbol=SYMBOL,source_id=source,model_id=identity) as j:
            check()
            if j.last_id:
                saved = datetime.fromtimestamp(j.watermark/1000,NY).strftime("%H:%M:%S")
                notify(f"Rechecking saved observations through {saved} NY")
            admission=ShadowAdmission(j,reader,policy)
            check()
            if events is not None:
                notify(desk_source(state,overlay,identity,c,policy,offset))
            progress = None
            while not stopped() and j.watermark<j.engine.events.end:
                if datetime.now(NY).date()!=d:
                    raise RuntimeError("Session changed; recover with a new journal")
                if events is not None and now_ms()>=clock.at(14,0):
                    notify("New York session closed")
                    break
                check()
                tick=mt5.symbol_info_tick(SYMBOL)
                check()
                if tick is None or not 0<tick.bid<=tick.ask:
                    raise RuntimeError("Missing connected native quote")
                now=now_ms()
                newest=int(tick.time_msc)-offset*60000
                target=policy.target(now,newest,j.engine.events.end)
                if target<clock.context_ms:
                    pause()
                    continue
                old=j.watermark
                if stopped():
                    return
                admission.advance(now,newest)
                if stopped():
                    return
                check()
                if (now_ms() < j.engine.events.end and clock.at(9,30) <= j.watermark < j.engine.events.end
                        and j.watermark>old and target-j.watermark<=1000):
                    v,frame=shadow_publication(j,policy=policy,offset_minutes=offset,
                                               london_open=london_open)
                    def current():
                        check()
                        wall = now_ms()
                        if (not 0 <= wall-v["generated_utc_ms"] <= 5000
                                or wall-v["watermark_ms"] > policy.delay_ms+policy.freshness_ms):
                            raise RuntimeError("Display expired before publication")
                    _write_display(write_snapshot, state, v, before=current)
                    _write_display(write_atomic_text, overlay, frame, before=current)
                    if events is None:
                        print("PROVISIONAL",j.watermark,"latency_ms",v["operational_latency_ms"],flush=True)
                if events is not None:
                    if target-j.watermark>1000:
                        through = datetime.fromtimestamp(j.watermark/1000,NY)
                        goal = datetime.fromtimestamp(target/1000,NY)
                        step = f"Catching up | {through:%H:%M} of {goal:%H:%M} NY"
                    elif j.watermark<clock.at(9,30):
                        step = "Waiting for 09:30 NY"
                    else:
                        step = "Monitoring"
                    if step != progress:
                        notify(step)
                        progress = step
                # Backfill at full speed; once caught up, use native polling.
                if target-j.watermark<=1000:
                    pause()
    except _Stopped:
        return
    finally:
        # Fail closed even after an orderly stop; journal remains recoverable.
        try:
            if publishing:
                _write_display(write_snapshot, state, {"schema_version":1,"mode":"provisional_shadow",
                                     "feed_status":"stopped_or_failed","structural_ready":False,
                                     "ghost_ready":False})
        finally:
            try:
                if publishing:
                    _write_display(invalidate_overlay, overlay)
            finally:
                if connected:
                    mt5.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--terminal",type=Path,required=True)
    p.add_argument("--activation",type=Path,required=True)
    p.add_argument("--journal",type=Path,required=True)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--overlay",type=Path,required=True)
    p.add_argument("--offset-minutes",type=int,required=True)
    p.add_argument("--delay-ms",type=int,default=3000)
    p.add_argument("--overlap-ms",type=int,default=120000)
    p.add_argument("--freshness-ms",type=int,default=5000)
    run(p.parse_args())

if __name__=="__main__":
    main()
