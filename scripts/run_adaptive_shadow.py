"""Read-only future-session provisional shadow; explicit activation required."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import time

from scripts.adaptive_runtime import ROOT, SYMBOL, SERVER, demo_terminal
from scripts.adaptive_assets import model_id
from src.adaptive_clock import NY,SessionClock
from src.adaptive_prospective import FIRST_SHADOW,load_approved
from src.adaptive_mt5_feed import MT5HistoryReader
from src.adaptive_journal import JournalSession
from src.adaptive_shadow import ShadowPolicy,ShadowAdmission
from src.adaptive_snapshot import snapshot,write_snapshot
from src.adaptive_overlay import london_open_ms,write_overlay,invalidate_overlay

def require_demo(mt5, terminal, overlay, expected_login=None):
    """Verify the selected instance and demo identity before reading market data."""
    from pathlib import PureWindowsPath
    info = mt5.terminal_info()
    if (info is None or not info.connected or not info.path or not info.data_path
            or PureWindowsPath(info.path) != terminal.parent
            or PureWindowsPath(overlay).parent != PureWindowsPath(info.data_path)/"MQL5"/"Files"):
        raise RuntimeError("Disconnected or unexpected terminal or overlay location")
    account = mt5.account_info()
    demo = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
    if (account is None or demo is None or account.trade_mode != demo
            or account.server != SERVER or not account.login
            or (expected_login is not None and account.login != expected_login)):
        raise RuntimeError("Expected an unchanged demo account on the supported server")
    return account.login


def now_ms():
    return time.time_ns()//1_000_000


def run(args, *, stop_event=None):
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
    candidate=load_approved(ROOT,args.activation)
    c=candidate.for_session(d)
    policy=ShadowPolicy(args.delay_ms,args.overlap_ms,args.freshness_ms)
    clock=SessionClock(d)
    if not clock.context_ms<=now_ms()<clock.at(14,0)+60000:
        raise RuntimeError("Start within the approved native NY session")
    terminal = demo_terminal(getattr(args, "terminal", None), SYMBOL, SERVER)
    if (not Path(terminal).is_file() or Path(terminal).resolve() != Path(terminal)):
        raise ValueError("Expected a local, unredirected terminal executable")
    state=Path(args.state)
    journal=Path(args.journal)
    overlay=Path(args.overlay)
    if (any(p.resolve() != p.absolute() for p in (overlay,state,journal))
            or tuple(x.lower() for x in overlay.parent.parts[-2:]) != ("mql5","files")
            or terminal in (state.resolve(), journal.resolve(), overlay.resolve())
            or len({state.resolve(),journal.resolve(),overlay.resolve(),Path(args.activation).resolve()})!=4
            or state.name.lower() in ("live_state.json","live_context.json")
            or overlay.name.lower()!="adaptive_overlay.frame"):
        raise ValueError("Distinct adaptive-only journal and publication paths required")
    if stopped():
        return
    publishing = False
    # Only after date and Master Audit approval checks is MT5 imported/connected.
    connected = False
    try:
        if stopped():
            return
        import MetaTrader5 as mt5
        from src.mt5_clock import detect_mt5_timestamp_offset_minutes
        if stopped():
            return
        if not mt5.initialize(str(terminal)):
            raise RuntimeError("MT5 initialization failed")
        connected = True
        if stopped():
            return
        login = require_demo(mt5, terminal, overlay.resolve())
        publishing = True
        invalidate_overlay(overlay)
        write_snapshot(state,{"schema_version":1,"mode":"provisional_shadow",
                              "feed_status":"starting","structural_ready":False,"ghost_ready":False})
        if not mt5.symbol_select(SYMBOL,True):
            raise RuntimeError("Supported symbol unavailable")
        offset=detect_mt5_timestamp_offset_minutes(SYMBOL)
        if offset!=args.offset_minutes:
            raise RuntimeError("Configured timestamp offset failed live verification")
        require_demo(mt5, terminal, overlay.resolve(), login)
        # London open is presentation-only and outside the native engine context.
        ldn=(london_open_ms(clock)+offset*60000)//1000
        def london():
            rates=mt5.copy_rates_range(SYMBOL,mt5.TIMEFRAME_M1,ldn,ldn)
            if rates is None or len(rates)!=1 or int(rates[0]["time"])!=ldn:
                return None
            return float(rates[0]["open"])
        l1,l2=london(),london()
        london_open=l1 if l1==l2 and l1 is not None and l1>0 else None
        if stopped():
            return
        reader=MT5HistoryReader(mt5,c,SYMBOL,offset_minutes=offset,provisional=True)
        source=f"mt5-provisional:{SERVER}:{SYMBOL}:{offset}:all:{policy.delay_ms}:{policy.overlap_ms}:{policy.freshness_ms}"
        with JournalSession(journal,c,symbol=SYMBOL,source_id=source,model_id=model_id(ROOT)) as j:
            require_demo(mt5, terminal, overlay.resolve(), login)
            admission=ShadowAdmission(j,reader,policy)
            while not stopped() and j.watermark<j.engine.events.end:
                if datetime.now(NY).date()!=d:
                    raise RuntimeError("Session changed; recover with a new journal")
                require_demo(mt5, terminal, overlay.resolve(), login)
                tick=mt5.symbol_info_tick(SYMBOL)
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
                require_demo(mt5, terminal, overlay.resolve(), login)
                if (clock.at(9,30) <= j.watermark < j.engine.events.end
                        and j.watermark>old and target-j.watermark<=1000):
                    v=snapshot(j,shadow_delay_ms=policy.delay_ms)
                    v["operational_latency_ms"]=now_ms()-j.watermark
                    if v["operational_latency_ms"]>policy.delay_ms+policy.freshness_ms:
                        raise RuntimeError("Publication latency exceeds configured support")
                    write_snapshot(state,v)
                    write_overlay(overlay,j,v,offset_minutes=offset,london_open=london_open,
                                  latency_ms=v["operational_latency_ms"])
                    print("PROVISIONAL",j.watermark,"latency_ms",v["operational_latency_ms"],flush=True)
                # Backfill at full speed; once caught up, use native polling.
                if target-j.watermark<=1000:
                    pause()
    finally:
        # Fail closed even after an orderly stop; journal remains recoverable.
        try:
            if publishing:
                write_snapshot(state,{"schema_version":1,"mode":"provisional_shadow",
                                     "feed_status":"stopped_or_failed","structural_ready":False,
                                     "ghost_ready":False})
        finally:
            try:
                if publishing:
                    invalidate_overlay(overlay)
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
