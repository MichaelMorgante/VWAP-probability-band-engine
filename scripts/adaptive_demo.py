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


@lru_cache(maxsize=1)
def _example():
    day = date(2025, 7, 9)
    effective, trained = date(2025, 7, 1), date(2025, 6, 30)
    clock = SessionClock(day)
    # Invented monotone paths, flat through 300 seconds, then linear.
    end = np.linspace(-4., 4., 81)
    x = np.column_stack((np.zeros((len(end), 2)), end))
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
            e[i, 3] = 300+600*distance/abs(value)
            e[i, 7 if value > 0 else 6] = 1
    path = PathRelease(effective, trained, 1, "synthetic", x, events,
                       source_archive="synthetic", fit_identity="synthetic")
    fine = FineRelease(effective, trained, len(end), 1, "synthetic", "synthetic",
                       6., "Fine direct", 0., (0.,)*3, (0.,)*3, (-10.,)*3, (10.,)*3, 1.)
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