"""Durable operational replay using only the admitted 2025 archive."""
import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_adaptive_seasonality import ROOT, M1_HASH, admitted_inventory, load_m1, load_quotes, digest
from src import adaptive_calibration as cal
from src.adaptive_clock import SessionClock, Quote
from src.adaptive_replay import native_bars
from src.adaptive_journal import FeedBatch, JournalSession
from src.adaptive_snapshot import snapshot, write_snapshot
from src.adaptive_prospective import release_paths
from src.adaptive_overlay import london_open_ms,write_overlay


def model_id():
    # Bind the journal to the precise source and release bytes (not a Git
    # branch name or an assumed unchanged calibration directory).
    releases=release_paths()
    paths=sorted(set(releases)|{p.relative_to(ROOT).as_posix() for p in (ROOT/"src").glob("*.py")})
    return sha256("\n".join(f"{p}:{digest(ROOT/p)}" for p in paths).encode()).hexdigest()


def archive_inputs(day, *, display_anchors=None):
    if not __debug__:
        raise RuntimeError("Archive provenance checks require normal Python execution")
    if type(day) is not date or day.year!=2025:
        raise ValueError("Only the admitted 2025 archive is authorised")
    inv=admitted_inventory()
    d=day.isoformat()
    if d not in inv.index:
        raise ValueError("Session not in admitted archive")
    catalogue=cal.load_calibrations(ROOT)
    c=catalogue.for_session(day)
    if c.status!="profile_available":
        raise ValueError("No admitted profile for this session")
    ms,bid,ask=load_quotes(d,inv)
    t=SessionClock(day).context_ms
    m1=load_m1()
    if display_anchors is not None:
        ldn=pd.Timestamp(london_open_ms(SessionClock(day)),unit="ms",tz="UTC")
        display_anchors["london_open"]=float(m1.loc[ldn,"open"]) if ldn in m1.index else None
    frame=m1.loc[pd.date_range(pd.Timestamp(t,unit="ms",tz="UTC"),periods=390,freq="min")]
    bars=tuple(native_bars(frame))
    source_id=f'archive:{inv.at[d,"utc_sha256"]}:{M1_HASH}'
    return c,ms,bid,ask,bars,source_id


def run(day, until, journal, state, overlay=None):
    display_anchors={} if overlay is not None else None
    c,ms,bid,ask,bars,source_id=archive_inputs(day,display_anchors=display_anchors)
    clock=SessionClock(day)
    hour,minute=map(int,until.split(":"))
    stop=clock.at(hour,minute)
    if not clock.context_ms<=stop<=clock.at(14,0):
        raise ValueError("Replay watermark outside native session")
    paths=[Path(journal).resolve(),Path(state).resolve()]+([Path(overlay).resolve()] if overlay is not None else [])
    if (len(set(paths))!=len(paths) or Path(state).name.lower() in ("live_state.json","live_context.json")
            or (overlay is not None and Path(overlay).name.lower()!="adaptive_overlay.frame")):
        raise ValueError("State and journal must use different files")
    with JournalSession(journal,c,symbol="US100.cash",source_id=source_id,model_id=model_id()) as j:
        if stop<j.watermark:
            raise ValueError("Cannot rewind a durable session")
        i=int(np.searchsorted(ms,j.watermark,side="right"))
        k=sum(b.completion_ms<=j.watermark for b in bars)
        while j.watermark<stop:
            # Exact complete archive prefix; exclude the next timestamp group.
            t=min(stop,j.watermark+60000)
            n=int(np.searchsorted(ms,t,side="right"))
            end=k
            while end<len(bars) and bars[end].completion_ms<=t:
                end+=1
            q=tuple(Quote(int(ms[x]),x,float(bid[x]),float(ask[x])) for x in range(i,n))
            j.append(FeedBatch(t,q,bars[k:end]))
            i,k=n,end
        v=snapshot(j)
        write_snapshot(state,v)
        if overlay is not None:
            write_overlay(overlay,j,v,offset_minutes=0,london_open=display_anchors["london_open"])
        print(f'Committed batch {j.last_id}; watermark {j.watermark}; quotes consumed {i}; '
              f'structural {v["structural_ready"]}; ghost {v["ghost_ready"]}; {v["calibration_status"]}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day",required=True,type=date.fromisoformat)
    p.add_argument("--until",required=True,help="New York HH:MM")
    p.add_argument("--journal",required=True,type=Path)
    p.add_argument("--state",required=True,type=Path)
    p.add_argument("--overlay",type=Path,help="Optional UTC archive preview frame")
    a=p.parse_args()
    run(a.day,a.until,a.journal,a.state,a.overlay)


if __name__=="__main__":
    main()