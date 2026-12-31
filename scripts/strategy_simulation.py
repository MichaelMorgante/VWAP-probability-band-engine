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
            "symbol": "US100.cash", "clock": "UTC_ms",
            "order": "native", "bars": "bid_M1_open"}.items()):
        raise ValueError("Expected US100.cash, UTC_ms, native, bid_M1_open")
    from scripts.adaptive_runtime import dataset_feed
    dataset_feed(info)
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


from scripts.entry_contact import episodes
from scripts import entry_passage as execution
from scripts.historical_accounts import ledger120
from src.adaptive_geometry import StructuralState
from src.adaptive_replay import native_bars


@dataclass(frozen=True)
class Entry:
    label: str
    inputs: tuple
    clock: str
    parameters: tuple
    detect: object


def green_hold(minutes, ms, bid):
    # episodes owns frozen contact, interruptions, freshness and rearming.
    for e in episodes(minutes, ms, bid):
        if e["level"] == "green" and e["state"] == "hold" and e["signal"]:
            yield e["origin"], e["start"], int(e["signal"])


ENTRIES = {"S": Entry("S - Directional green hold", ("RMS15", "native_bid"),
                      "M1", ("side", "window"), green_hold)}
BRACKETS = {name: execution.EXITS[name] for name in ("B29", "B36")}
FIELDS = ["session", "arm", "source", "slot", "origin", "side"]
OUTCOMES = ["rule", "status", "reason", "cause", "entry", "price", "trigger",
            "exit", "liquidation", "known", "net"]


def decision_grid(data, through=264):
    clock = clock_for(data.day)
    if type(through) is not int or not 0 <= through <= 264:
        raise ValueError("Unsupported decision cutoff")
    state = StructuralState(clock)
    first = clock.at(9, 30)
    rows = []
    for bar in native_bars(data.bars.iloc[:120+through]):
        t = bar.completion_ms
        p = state.update(bar, as_of_ms=t)
        if t >= first:
            i = int(np.searchsorted(data.ms, t, side="right"))-1
            if i < 0:
                raise ValueError("Missing initial quote")
            rows.append((data.day, t, p.close, p.reference, p.width, int(t-data.ms[i])))
    if len(rows) != through+1:
        raise ValueError("Incomplete structural context")
    return pd.DataFrame(rows, columns=["session","origin","close","centre","width","lag_ms"])


def discover(data, arm, through=264):
    spec = ENTRIES[arm]
    if (spec.clock != "M1" or set(spec.inputs) - {"RMS15", "native_bid"}
            or set(spec.parameters) != {"side", "window"}):
        raise ValueError("Unsupported entry contract")
    grid = decision_grid(data, through)
    first = int(grid.origin.iloc[0])
    end = int(np.searchsorted(data.ms, first+through*60000, side="right"))
    rows = []
    previous = -1
    for t, source, side in spec.detect(grid, data.ms[:end], data.bid[:end]):
        if (not first <= source <= t <= first+through*60000 or t <= previous
                or (source-first)%60000 or (t-first)%60000 or side not in (-1, 1)):
            raise ValueError("Invalid proposal clock, order or direction")
        previous = t
        rows.append((data.day, arm, (source-first)//60000, (t-first)//60000, t, side))
    return rows


def simulate_day(data, arm, rules, side=0, window=(0, 264)):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if (not rules or len(set(rules)) != len(rules) or set(rules)-BRACKETS.keys()
            or side not in (-1,0,1) or not 0 <= window[0] <= window[1] <= 264):
        raise ValueError("Unsupported execution or entry settings")
    # Filtering is downstream of the complete contact lifecycle. Neither the
    # chosen start nor the last eligible minute resets or truncates a position.
    signals = [row for row in discover(data, arm)
               if window[0] <= row[3] <= window[1] and side in (0, row[5])]
    values = []
    if signals:
        quotes = execution.tape(data.ms, data.bid, data.ask)
        for signal in signals:
            for rule in rules:
                r = execution.passage(quotes, signal[4], signal[5], rule, execution.PRIMARY)
                if r["status"] not in ("resolved", "no_fill", "unresolved"):
                    raise ValueError("Signal outside executable support")
                values.append((*signal, *(r[k] for k in OUTCOMES)))
    return pd.DataFrame(values, columns=FIELDS+OUTCOMES)


def account(rows, days, arm, rule):
    if not days or days != sorted(set(days)) or not set(days).issubset(DAYS):
        raise ValueError("Invalid account calendar")
    x = rows.loc[rows.rule.eq(rule)].copy()
    if not x.arm.eq(arm).all() or not x.session.isin(days).all():
        raise ValueError("Unexpected opportunity population")
    for k in ("entry", "exit", "net"):
        x[k] = x[k].astype(float)
    return ledger120(x, arm_order=[arm], days=days, rules=[rule])


def run(folder, first, last, arm, rule, side=0, window=(0,264), progress=None):
    from scripts.history_store import Archive
    if isinstance(folder, Archive):
        available, read = folder.days(), folder.load
    else:
        root, available = dataset(folder)
        manifest = regular(root/"dataset.json").read_bytes()
        def read(day):
            if regular(root/"dataset.json").read_bytes() != manifest:
                raise ValueError("Paired CSV source changed. Reload the selected folder.")
            return load_day(root, day)
    days = interval(available, first, last)
    parts = []
    for i, day in enumerate(days, 1):
        if progress:
            progress(i, len(days), day)
        result = simulate_day(read(day), arm, [rule], side, window)
        if not result.empty:
            parts.append(result)
    rows = pd.concat(parts, ignore_index=True) if parts else result
    return account(rows, days, arm, rule)
