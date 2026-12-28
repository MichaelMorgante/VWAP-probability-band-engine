"""Outcome-blind calendar and minute risk set for the 2025 archive."""
from datetime import date
import pandas as pd
from src.adaptive_clock import SessionClock
from src.adaptive_features import scheduled_origin

PILOT = {"2025-06-03", "2025-06-04"}


def origins(day):
    if type(day) is not date or day.year != 2025:
        raise ValueError("Historical session required")
    c = SessionClock(day)
    grid = [t for t in range(c.at(9,30), c.at(14,0), 60000)
            if scheduled_origin(c,t,60,300)]
    if len(grid)!=265 or grid[-1]!=c.at(13,54):
        raise ValueError("Schedule contract changed")
    return grid


def assign(days):
    if (days != sorted(set(days)) or not PILOT.issubset(days)
            or any(date.fromisoformat(d).year != 2025 for d in days)):
        raise ValueError("Invalid profile calendar")
    pool = [d for d in days if d not in PILOT]
    n = len(pool)
    if n < 10:
        raise ValueError("Insufficient calendar for engineering sample")
    a, b = n//2, 3*n//4
    roles = {d:("discovery" if i<a else "selection" if i<b else "evaluation")
             for i,d in enumerate(pool)}
    sample = {pool[i] for i in (0,a//2,a-1)}
    return {d:(roles.get(d,"engineering"),d in sample) for d in days}


def calendar():
    from scripts.run_adaptive_archive import ROOT, admitted_inventory, cal
    if not __debug__:
        raise RuntimeError("Archive checks require normal Python")
    inv = admitted_inventory()
    catalog = cal.load_calibrations(ROOT)
    eligible = [d for d in inv.index if catalog.for_session(
        date.fromisoformat(d)).status=="profile_available"]
    roles = assign(eligible)
    rows = []
    for d in inv.index:
        role, probe = roles.get(d,("no_profile",False))
        rows.append(dict(session=d,role=role,probe=probe,
            scheduled=len(origins(date.fromisoformat(d))) if d in roles else 0))
    return pd.DataFrame(rows)