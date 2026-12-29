"""In-memory M15 teaching example. No archive, calibration files or feed."""
from datetime import date
from functools import lru_cache
from math import sin
from types import MappingProxyType

import numpy as np

from src.adaptive_clock import SessionClock
from src.adaptive_m15_view import record_issue, release_key
from src.adaptive_path_release import PathRelease
from src.adaptive_terminal import issue_terminal
from src.adaptive_terminal_state import BidOriginFeatures, FineRelease


def _fixtures():
    day = date(2025, 7, 9)
    effective, trained = date(2025, 7, 1), date(2025, 6, 30)
    clock = SessionClock(day)
    # Invented monotone paths, small early moves, then linear.
    end = np.linspace(-4., 4., 81)
    x = np.column_stack((.02*end, .08*end, end))
    events = np.zeros((len(end), 4, 8))
    for k, distance in enumerate((.5, 1., 2., 3.)):
        e = events[:, k]
        e[:, 0:2] = 1
        e[:, 3] = np.nan
        for i, value in enumerate(end):
            if abs(value) <= distance:
                continue
            e[i, 1] = 2 if value > 0 else 0
            e[i, 2] = 1 if value > 0 else 2
            e[i, 3] = 300+600*(distance/abs(value)-.08)/.92
            e[i, 7 if value > 0 else 6] = 1
    path = PathRelease(effective, trained, 1, "synthetic", x, events,
                       source_archive="synthetic", fit_identity="synthetic")
    fine = FineRelease(effective, trained, len(end), 1, "synthetic", "synthetic",
                       6., "Fine direct", 0., (0.,)*3, (0.,)*3, (-10.,)*3, (10.,)*3, 1.)
    return day, path, fine


@lru_cache(maxsize=1)
def _example():
    day, path, fine = _fixtures()
    clock = SessionClock(day)
    rows = []
    for i in range(17):
        origin = BidOriginFeatures(
            day, clock.at(10, i), 5, 1000+2*i+8*sin(i/2), 6., 13.+3*sin(i/3),
            14., 196., 15., i != 7, i not in (3, 7, 12), None)
        rows.extend(record_issue(issue_terminal(origin, (path,), (fine,))))
    releases = MappingProxyType({release_key(r): r for r in (path, fine)})
    return day, tuple(rows), releases


def demo_view(minute):
    """Return only the selected synthetic prefix, including expired records."""
    if type(minute) is not int or not 0 <= minute <= 16:
        raise ValueError("Choose a synthetic minute from 10:00 through 10:16 NY")
    day, rows, releases = _example()
    return day, SessionClock(day).at(10, minute), rows[:2*(minute+1)], releases


def synthetic_session(folder, reopen=False):
    """Yield warmup progress, then one verified publication at each display cut."""
    from pathlib import Path
    from scripts.adaptive_display import ArchiveRefresh
    from scripts.adaptive_playback import advance_archive
    from scripts.adaptive_publication import ArchiveDisplay
    from src.adaptive_calibration import SessionCalibration
    from src.adaptive_clock import BidBar
    from src.adaptive_journal import JournalSession
    from src.adaptive_m15_view import M15Record, read_short
    from src.adaptive_seasonality import SeasonalProfile

    day, path, fine = _fixtures()
    c = SessionClock(day)
    profile = SeasonalProfile(day, date(2025, 7, 8), 100, "synthetic",
                              (1.,)*26, (1.,)*26, (1.,)*20)
    cal = SessionCalibration(
        session=day, profile=profile, status="synthetic", contact_scale=None,
        occupancy=(), economic_shapes=(), held_shapes=(), har=(), fine=(fine,),
        common_path=(path,), reach=(), reach_marginals=(), midpoint=(),
        midpoint_atoms=(), completed_laws=(), raw_competing=(), scheduled_midpoint=(),
        scheduled_bid=(), held_ghost=(), held_structural=(), empirical_archive_sha256="synthetic")
    releases = MappingProxyType({release_key(r): r for r in (fine, path)})
    start = c.context_ms
    ms = range(start, c.at(10, 16)+6000, 1000)
    bid = [round(1000+8*sin(k/71)+4*sin(k/19)+.002*k, 2) for k in range(len(ms))]
    ask = [x+.1 for x in bid]
    bars = []
    for i in range(0, len(ms)-59, 60):
        x = bid[i:i+60]
        bars.append(BidBar(ms[i], x[0], max(x), min(x), x[-1], 60))
    folder = Path(folder)
    db = folder/"synthetic.sqlite"
    if db.exists() != reopen:
        raise ValueError("Use a fresh temporary session or explicitly reopen its journal")
    guard = ArchiveRefresh()
    with JournalSession(db, cal, symbol="US100.cash", source_id="synthetic-clock-v1",
                        model_id="synthetic-desk-v1") as j:
        display = ArchiveDisplay(j, folder)
        for minute in range(5, 150, 5):
            cut = start+minute*60000
            if cut > j.watermark:
                advance_archive(j, ms, bid, ask, bars, cut)
                yield minute
        for minute in range(17):
            for offset in (0, 5000):
                cut = c.at(10, minute)+offset
                if cut <= j.watermark:
                    continue
                advance_archive(j, ms, bid, ask, bars, cut)
                display.publish()
                v, f = display.read_pair()
                guard.read(v)
                rows = tuple(M15Record(**r) for r in v["m15_issuances"])
                if (v["candidate_id"] is not None or v["calibration_status"] != "synthetic"
                        or read_short(v, rows) != j.short_bid_issuances
                        or rows != j.m15_issuances or v["journal_digest"] != j.last_digest
                        or f[:6] != ["P7OV2", "A", "US100.cash", str(day),
                                     str(j.last_id), str(cut)] or int(f[6]) != v["generated_utc_ms"]):
                    raise ValueError("Synthetic display generation mismatch")
                completed = tuple(b for b in bars if b.completion_ms <= cut)
                yield v, f, rows, releases, completed
