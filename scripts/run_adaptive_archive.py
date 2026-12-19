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


def model_id():
    # Bind the journal to the precise source and release bytes (not a Git
    # branch name or an assumed unchanged calibration directory).
    releases=(cal.seasonal.PROFILE_ARCHIVE,cal.occupancy.ARCHIVE,cal.reach.PARAMETERS,
        cal.midpoint.PARAMETERS,cal.empirical.ARCHIVE,cal.completed.SCALE_ARCHIVE,
        cal.economic.CE_SHAPE_ARCHIVE,cal.held.GHOST_TIMING_SHAPES,cal.variation.HAR_ARCHIVE,
        cal.terminal.FINE_ARCHIVE,cal.path.ATOM_ARCHIVE,cal.path.PARAMETERS,
        cal.contact.ATOMS,cal.contact.RELEASES,cal.competing.GROUP_ARCHIVE,
        cal.scheduled.GHOST_ARCHIVE,cal.scheduled.SOLID_ARCHIVE,
        cal.held.GHOST_HELD_ARCHIVE,cal.held.SOLID_HELD_ARCHIVE,cal.transition.ARCHIVE)
    paths=sorted(set(releases)|{p.relative_to(ROOT).as_posix() for p in (ROOT/"src").glob("*.py")})
    return sha256("\n".join(f"{p}:{digest(ROOT/p)}" for p in paths).encode()).hexdigest()


def archive_inputs(day):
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
    frame=load_m1().loc[pd.date_range(pd.Timestamp(t,unit="ms",tz="UTC"),periods=390,freq="min")]
    bars=tuple(native_bars(frame))
    source_id=f'archive:{inv.at[d,"utc_sha256"]}:{M1_HASH}'
    return c,ms,bid,ask,bars,source_id


def run(day, until, journal, state):
    c,ms,bid,ask,bars,source_id=archive_inputs(day)
    clock=SessionClock(day)
    hour,minute=map(int,until.split(":"))
    stop=clock.at(hour,minute)
    if not clock.context_ms<=stop<=clock.at(14,0):
        raise ValueError("Replay watermark outside native session")
    if Path(journal).resolve()==Path(state).resolve():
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
        print(f'Committed batch {j.last_id}; watermark {j.watermark}; quotes consumed {i}; '
              f'structural {v["structural_ready"]}; ghost {v["ghost_ready"]}; {v["calibration_status"]}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day",required=True,type=date.fromisoformat)
    p.add_argument("--until",required=True,help="New York HH:MM")
    p.add_argument("--journal",required=True,type=Path)
    p.add_argument("--state",required=True,type=Path)
    a=p.parse_args()
    run(a.day,a.until,a.journal,a.state)


if __name__=="__main__":
    main()