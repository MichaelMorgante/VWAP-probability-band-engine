"""Read-only future-session provisional shadow; explicit activation required."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import time

from scripts.run_adaptive_archive import ROOT,model_id
from src.adaptive_clock import NY,SessionClock
from src.adaptive_prospective import FIRST_SHADOW,load_approved
from src.adaptive_mt5_feed import MT5HistoryReader
from src.adaptive_journal import JournalSession
from src.adaptive_shadow import ShadowPolicy,ShadowAdmission
from src.adaptive_snapshot import snapshot,write_snapshot

SYMBOL="US100.cash"
SERVER="FTMO-Server"

def now_ms():
    return time.time_ns()//1_000_000


def run(args):
    d=datetime.now(NY).date()
    if d<FIRST_SHADOW:
        raise PermissionError("Protected 2026 and earlier dates are not available for shadow use")
    candidate=load_approved(ROOT,args.activation)
    c=candidate.for_session(d)
    policy=ShadowPolicy(args.delay_ms,args.overlap_ms,args.freshness_ms)
    clock=SessionClock(d)
    if not clock.context_ms<=now_ms()<clock.at(14,0)+60000:
        raise RuntimeError("Start within the approved native NY session")
    state=Path(args.state)
    journal=Path(args.journal)
    if (len({state.resolve(),journal.resolve(),Path(args.activation).resolve()})!=3
            or state.name.lower() in ("live_state.json","live_context.json")):
        raise ValueError("Distinct adaptive-only journal and publication paths required")
    write_snapshot(state,{"schema_version":1,"mode":"provisional_shadow",
                          "feed_status":"starting","structural_ready":False,"ghost_ready":False})
    # Only after date and Master Audit approval checks is MT5 imported/connected.
    import MetaTrader5 as mt5
    from src.mt5_clock import detect_mt5_timestamp_offset_minutes
    if not mt5.initialize():
        raise RuntimeError("MT5 initialization failed")
    try:
        account=mt5.account_info()
        if account is None or account.server!=SERVER or not mt5.symbol_select(SYMBOL,True):
            raise RuntimeError("Wrong broker/symbol or disconnected terminal")
        offset=detect_mt5_timestamp_offset_minutes(SYMBOL)
        if offset!=args.offset_minutes:
            raise RuntimeError("Configured timestamp offset failed live verification")
        reader=MT5HistoryReader(mt5,c,SYMBOL,offset_minutes=offset,provisional=True)
        source=f"mt5-provisional:{SERVER}:{SYMBOL}:{offset}:all:{policy.delay_ms}:{policy.overlap_ms}:{policy.freshness_ms}"
        with JournalSession(journal,c,symbol=SYMBOL,source_id=source,model_id=model_id()) as j:
            admission=ShadowAdmission(j,reader,policy)
            while j.watermark<j.engine.events.end:
                if datetime.now(NY).date()!=d:
                    raise RuntimeError("Session changed; recover with a new journal")
                info=mt5.terminal_info()
                tick=mt5.symbol_info_tick(SYMBOL)
                if info is None or not info.connected or tick is None or not 0<tick.bid<=tick.ask:
                    raise RuntimeError("Missing connected native quote")
                now=now_ms()
                newest=int(tick.time_msc)-offset*60000
                target=policy.target(now,newest,j.engine.events.end)
                if target<clock.context_ms:
                    time.sleep(.5)
                    continue
                old=j.watermark
                admission.advance(now,newest)
                if j.watermark>old and target-j.watermark<=1000:
                    v=snapshot(j,shadow_delay_ms=policy.delay_ms)
                    v["operational_latency_ms"]=now_ms()-j.watermark
                    if v["operational_latency_ms"]>policy.delay_ms+policy.freshness_ms:
                        raise RuntimeError("Publication latency exceeds configured support")
                    write_snapshot(state,v)
                    print("PROVISIONAL",j.watermark,"latency_ms",v["operational_latency_ms"],flush=True)
                # Backfill at full speed; once caught up, use native polling.
                if target-j.watermark<=1000:
                    time.sleep(.5)
    finally:
        # Fail closed even after an orderly stop; journal remains recoverable.
        try:
            write_snapshot(state,{"schema_version":1,"mode":"provisional_shadow",
                                 "feed_status":"stopped_or_failed","structural_ready":False,
                                 "ghost_ready":False})
        finally:
            mt5.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--activation",type=Path,required=True)
    p.add_argument("--journal",type=Path,required=True)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--offset-minutes",type=int,required=True)
    p.add_argument("--delay-ms",type=int,default=3000)
    p.add_argument("--overlap-ms",type=int,default=120000)
    p.add_argument("--freshness-ms",type=int,default=5000)
    run(p.parse_args())

if __name__=="__main__":
    main()