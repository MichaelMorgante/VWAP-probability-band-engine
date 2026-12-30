"""Offline structural simulation. No broker, catalogue or registered results."""
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.adaptive_clock import SessionClock

LOCAL = Path(__file__).resolve().parents[1] / "data" / "strategy_lab"
BARS = ["open", "high", "low", "close", "tick_volume"]
# Pack 114 candidate calendar, encoded as weekday exceptions. Includes both quarantines.
_SKIP = frozenset("""
2022-01-17 2022-02-21 2022-03-18 2022-04-15 2022-05-30 2022-06-20
2022-07-04 2022-09-05 2022-10-25 2022-11-24 2022-11-25 2022-12-12
2022-12-13 2022-12-26 2023-01-02 2023-01-16 2023-02-20 2023-04-07
2023-05-25 2023-05-29 2023-06-19 2023-07-03 2023-07-04 2023-09-04
2023-10-09 2023-10-12 2023-11-23 2023-11-24 2023-12-25 2024-01-01
2024-01-15 2024-02-19 2024-03-29 2024-05-27 2024-06-19 2024-07-03
2024-07-04 2024-09-02 2024-11-28 2024-11-29 2024-12-24 2024-12-25
""".split())
DAYS = tuple(d.date().isoformat() for d in pd.bdate_range("2022-01-01", "2024-12-31")
             if d.date().isoformat() not in _SKIP)
if len(DAYS) != 740 or {"2022-03-18", "2023-05-25"}.intersection(DAYS):
    raise RuntimeError("Check the approved session calendar")


def clock_for(day):
    if day not in DAYS:
        raise ValueError("Date outside the approved calendar")
    return SessionClock(date.fromisoformat(day))


def regular(path):
    if not path.is_file() or path.resolve() != path or path.is_symlink():
        raise ValueError(f"Missing or redirected input: {path.name}")
    return path


def dataset(folder):
    """Inspect metadata and dates only. Never search the private archive."""
    root = Path(folder).expanduser().absolute()
    if root.resolve() != root or not root.is_dir():
        raise ValueError("Select an existing local dataset folder")
    info = json.loads(regular(root/"dataset.json").read_text(encoding="utf-8-sig"))
    if not isinstance(info, dict) or any(info.get(k) != v for k, v in {
            "symbol": "US100.cash", "server": "FTMO-Server", "clock": "UTC_ms",
            "order": "native", "bars": "bid_M1_open"}.items()):
        raise ValueError("Expected US100.cash, FTMO-Server, UTC_ms, native, bid_M1_open")
    days = sorted(p.name for p in root.iterdir() if p.name in DAYS and p.is_dir())
    if not days:
        raise ValueError("No permitted NY date folders found")
    return root, days


def interval(days, first, last):
    if first not in days or last not in days or first > last:
        raise ValueError("Choose a valid date range")
    want = [d for d in DAYS if first <= d <= last]
    if not want or want[0] != first or want[-1] != last:
        raise ValueError("Outside approved dates")
    missing = sorted(set(want)-set(days))
    if missing:
        raise ValueError("Missing admitted session " + missing[0] + ". Select a shorter range.")
    return want


@dataclass(frozen=True)
class Session:
    day: str
    bars: pd.DataFrame
    ms: np.ndarray
    bid: np.ndarray
    ask: np.ndarray


def validate(day, bars, ticks):
    """Verify native coverage, preserving gaps, equal stamps and independent volume."""
    clock = clock_for(day)
    if list(bars) != ["open_ms", *BARS] or list(ticks) != ["time_msc", "bid", "ask"]:
        raise ValueError("Check M1 and quote column names and order")
    for table in (bars, ticks):
        if (table.empty or not table.index.equals(pd.RangeIndex(len(table)))
                or table.dtypes.iloc[0].kind != "i"
                or any(t.kind not in "iuf" for t in table.dtypes)
                or not np.isfinite(table.to_numpy(dtype=float)).all()):
            raise ValueError("Expected finite native values and integer UTC milliseconds")
    start = clock.context_ms
    edges = start + 60000*np.arange(450, dtype=np.int64)
    if not np.array_equal(bars.open_ms, edges[:-1]):
        raise ValueError("Require 449 ordered NY minute opens from 07:30 through 14:58")
    ms = ticks.time_msc.to_numpy(dtype=np.int64)
    bid, ask = (ticks[k].to_numpy(dtype=float) for k in ("bid", "ask"))
    if (ms[0] < start or ms[-1] >= clock.at(15, 0) or ms[-1] < clock.at(14, 54)+5000
            or np.any(np.diff(ms) < 0) or np.any(bid <= 0)
            or np.any(ask < bid) or not np.any(ask > bid)):
        raise ValueError("Check native quote order, session, spread and liquidation coverage")
    cuts = np.searchsorted(ms, edges, side="left")
    if np.any(np.diff(cuts) == 0):
        raise ValueError("Missing bid minute. Do not fill gaps.")
    v = bars.tick_volume.to_numpy(dtype=float)
    if np.any(v <= 0) or np.any(v != np.floor(v)):
        raise ValueError("Expected positive native M1 tick volume")
    a, b = cuts[:-1], cuts[1:]
    p = bid[:cuts[-1]]
    observed = np.column_stack([bid[a], np.maximum.reduceat(p, a),
                                np.minimum.reduceat(p, a), bid[b-1]])
    if not np.allclose(observed, bars[BARS[:4]], rtol=0, atol=1e-8):
        raise ValueError("M1 bid OHLC differs from the ordered tick stream")
    frame = bars[BARS].copy()
    frame.index = pd.to_datetime(edges[:-1], unit="ms", utc=True)
    return Session(day, frame, ms, bid, ask)


def load_day(root, day):
    clock_for(day)
    def read(name):
        return pd.read_csv(regular(root/day/name), float_precision="round_trip",
                           skip_blank_lines=False)
    return validate(day, read("m1.csv"), read("ticks.csv"))
