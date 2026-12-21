"""One admitted historical session, one replay, independently accounted controls."""
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from scripts.run_adaptive_archive import ROOT, archive_inputs, model_id
from src.adaptive_clock import SessionClock
from src.adaptive_executable_risk import SCENARIOS
from src.adaptive_prospective import MANIFEST, file_sha
from src.adaptive_replay import native_quotes
from src.strategy_execution import Rules
from src.strategy_replay import controls, simulate


def csv_pair(folder, day, source, quotes, bars):
    """Accept only exact 2025 round-trip twins of an admitted session."""
    root = Path(folder).absolute()
    if day.year != 2025 or root.resolve() != root or root.name != day.isoformat():
        raise ValueError("Use the dedicated ISO-date export directory")
    def read(name):
        p = root/name
        if p.resolve() != p or not p.is_file():
            raise ValueError("Missing or redirected export")
        return p.read_bytes()
    meta = json.loads(read("metadata.json"))
    if meta != dict(session=day.isoformat(), source=source, timezone="UTC",
                    symbol="US100.cash", server="FTMO-Server", unit="ms",
                    bar="bid_M1_open", order="native_sequence"):
        raise ValueError("CSV provenance mismatch")
    hashes = {}
    for name, rows, columns in (
            ("quotes.csv", quotes, "timestamp_ms sequence bid ask"),
            ("bars.csv", bars, "open_ms open high low close tick_volume")):
        raw = read(name)
        frame = pd.read_csv(BytesIO(raw), float_precision="round_trip")
        keys = columns.split()
        if (list(frame) != keys or len(frame) != len(rows)
                or any(frame[k].dtype.kind not in ("iu" if k in
                     ("timestamp_ms", "sequence", "open_ms") else "iuf") for k in keys)
                or any(not np.array_equal(frame[k].to_numpy(), [getattr(x, k) for x in rows])
                       for k in keys)):
            raise ValueError(f"Non-identical native export: {name}")
        hashes[name] = sha256(raw).hexdigest()
    return hashes


def report(book):
    x = book.rows
    fills = [a for a in x if a["entry"] is not None]
    done = [a for a in fills if a["status"] == "resolved"]
    nf = sum(a["status"] == "no_fill" for a in x)
    n, u = len(fills)+nf, len(fills)-len(done)
    c = book.r.cost
    for a in fills:
        if not a["origin"] < a["arrival"] <= a["entry"] <= a["cancel"]:
            raise ValueError("Entry timing failed")
    for a in done:
        if not (a["entry"] < a["trigger"] < a["exit_arrival"] <= a["exit"] <= a["exit_limit"]
                and np.isclose(a["net"], a["side"]*(a["liquidation"]-a["price"])-c.fee,
                               rtol=0, atol=1e-9)):
            raise ValueError("Liquidation timing or cash failed")
    y = np.array([a["net"] for a in done], float)
    path = np.array([0.] + [v for _, v, _ in book.equity if v is not None])
    if (book.active is not None or not np.isclose(book.cash, y.sum())
            or not np.isclose(path[-1], book.cash) and not u
            or u != int(book.halted)):
        raise ValueError("Ledger reconciliation failure")
    tail = .05*len(y)
    loss = int((y < 0).sum())
    return dict(issues=len(x), attempts=n, no_fill=nf, filled=len(fills),
                resolved=len(done), unresolved=u, legs=len(fills)+len(done),
                resolved_points=y.sum(), session_points=None if u else book.cash,
                mean_attempt=y.sum()/n if n and not u else None,
                mean_resolved=y.mean() if len(y) else None,
                loss_lower=loss/n if n else None, loss_upper=(loss+u)/n if n else None,
                resolved_es05=(np.sort(y) @ np.clip(tail-np.arange(len(y)), 0, 1))/tail
                              if len(y) else None,
                known_drawdown=float((np.maximum.accumulate(path)-path).max()),
                completed_seconds=sum(a["held_ms"] for a in done)/1000,
                explicit_cost_done=sum(a["friction"] for a in done))


def probe(day, *, start=(9,30), close=(9,42), age=5, hold_s=300,
          cadence_s=60, stop=None, target=None, breakeven=None, trail=None,
          names=("FLAT","LONG","SHORT"), costs=SCENARIOS, folder=None, lab=None):
    if type(day) is not date or day.year != 2025 or not __debug__:
        raise ValueError("Admitted historical date required")
    clock = SessionClock(day)
    r = Rules(clock.at(*start), clock.at(*close), hold_s*1000, age*1000,
              costs[0], stop, target, breakeven, trail)
    if not (clock.at(9,30) <= r.start < r.close <= clock.at(13,44)
            and r.close-r.start <= 900000 and "FLAT" in names
            and len(set(names)) == len(names) >= 2):
        raise ValueError("Bounded control comparison required")
    begun = perf_counter()
    c, ms, bid, ask, bars, source = archive_inputs(day)
    q = tuple(native_quotes(ms, bid, ask))
    hashes = None if folder is None else csv_pair(folder, day, source, q, bars)
    meta = dict(day=str(day), source=source, csv=hashes, model=model_id(),
                manifest=file_sha(ROOT/MANIFEST), runner=file_sha(Path(__file__)),
                loader=file_sha(ROOT/"scripts/run_adaptive_archive.py"),
                admission=file_sha(ROOT/"scripts/build_adaptive_seasonality.py"),
                rules=asdict(r), costs=[asdict(x) for x in costs],
                cadence_s=cadence_s, policies=list(names), version=1)
    print("Admitted", day, "load seconds", round(perf_counter()-begun, 3))
    t0 = perf_counter()
    choices = controls()
    if lab is not None:
        if names != lab.names() or cadence_s != 60:
            raise ValueError("Plan and policy schedule differ")
        last = r.close-r.hold
        choices = lab.bind(last)
        meta["lab"] = dict(plan=asdict(lab), last=last,
            adapter=file_sha(ROOT/"scripts/strategy_lab.py"),
            sources={n:file_sha(ROOT/"src"/(n+".py")) for n in
                     ("strategy_entries","strategy_replay","strategy_execution")})
    elif set(names).intersection({"CROSS", "MOVE"}):
        from src.strategy_entries import pilot
        if (set(names) != {"FLAT", "MOVE", "CROSS"} or hold_s != 300
                or cadence_s != 60 or r.close-r.start < r.hold
                or any(x is not None for x in (stop, target, breakeven, trail))):
            raise ValueError("Use the fixed five-minute pilot protocol")
        choices.update(pilot(r.close-r.hold))
        meta["pilot"] = dict(last=r.close-r.hold,
            sources={n:file_sha(ROOT/"src"/(n+".py")) for n in
                     ("strategy_entries", "strategy_replay", "strategy_execution")})
    books, geo, laws, counts = simulate(c, q, bars, r, {k: choices[k] for k in names},
                                      cadence=cadence_s*1000, costs=costs)
    seconds = perf_counter()-t0
    rows, marks, summary = [], [], []
    for (scenario, policy), b in books.items():
        key = dict(scenario=scenario, policy=policy)
        summary.append(dict(**key, **report(b)))
        rows.extend(dict(**key, **x) for x in b.rows)
        marks.append(dict(**key, t=r.start, points=0., inventory=0))
        marks.extend(dict(**key, t=t, points=v, inventory=d) for t,v,d in b.equity)
    if len(geo) != 13*((r.close-r.start)//60000):
        raise ValueError("Unexpected structural or local grid count")
    tables = {k: pd.DataFrame(v) for k,v in dict(summary=summary, decisions=rows,
              equity=marks, geometry=geo, forecasts=laws, coverage=[counts]).items()}
    print("Replay seconds", round(seconds, 3), "through", r.close+r.cap)
    if lab is not None:
        candles = [dict(t=int(b.completion_ms), open=b.open, high=b.high,
                        low=b.low, close=b.close) for b in bars
                   if r.start <= b.completion_ms < r.close]
        grid = [x["t"] for x in candles]
        if grid != list(range(r.start,r.close,60000)):
            raise ValueError("Incomplete M1 review grid")
        for model, step in (("RMS15",60000),("m60_H60_5s",5000)):
            times = [x["t"] for x in geo if x["model"] == model]
            if times != list(range(r.start,r.close,step)):
                raise ValueError("Publication grid mismatch")
        tables["candles"] = pd.DataFrame(candles)
    return meta, tables


def save(meta, tables):
    payload = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    root = Path.home()/"vwap-research-local"/"strategy-probes"
    root.mkdir(parents=True, exist_ok=True)
    path = root/(sha256(payload).hexdigest()+".zip")
    with NamedTemporaryFile(dir=root, delete=False) as tmp:
        stage = Path(tmp.name)
    with ZipFile(stage, "w", ZIP_DEFLATED) as z:
        z.writestr("settings.json", payload)
        for k, v in tables.items():
            z.writestr(k+".csv", v.to_csv(index=False))
    with ZipFile(stage) as z:
        if z.testzip() is not None or len(z.namelist()) != len(tables)+1:
            raise IOError("Result archive failed verification")
    if path.exists():
        with ZipFile(stage) as a, ZipFile(path) as b:
            if a.namelist() != b.namelist() or any(a.read(k) != b.read(k) for k in a.namelist()):
                raise ValueError("Conflicting result under identical settings")
        stage.unlink()
    else:
        stage.replace(path)
    return path