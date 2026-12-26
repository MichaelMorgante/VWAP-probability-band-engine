"""Offline by default. Twelve NY-open probes only. No trading or calibration."""
import argparse
import hashlib
import json
import os
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts import ny_exit_pilot as ny
from src.research_config import RESEARCH_CONFIG
from src.research_data_diagnostics import ftmo_us100_utc_from_raw
from src.research_dataset_registry import verify_raw_dataset

# Third Tuesday in January, March and July, first Tuesday after UK autumn change.
DATES = (
    "2024-01-16", "2024-03-19", "2024-07-16", "2024-10-29",
    "2023-01-17", "2023-03-21", "2023-07-18", "2023-10-31",
    "2022-01-18", "2022-03-15", "2022-07-19", "2022-11-01",
)
DEST = Path("E:/VWAP-research-data/historical_extension/ny_open_pilot_v1")
BARS = ["open", "high", "low", "close", "tick_volume"]
require = ny.require


def window(d):
    require(d in DATES and date.fromisoformat(d).weekday() == 1, "Outside pilot")
    start, end = ny.utc(d, "09:30"), ny.utc(d, "09:45")
    shift = 2 + int(bool(start.astimezone(ny.NY).dst()))
    lo, hi = [v + timedelta(hours=shift) for v in (start, end)]
    london = start.astimezone(ZoneInfo("Europe/London"))
    require(london.strftime("%H:%M") == ("14:30" if start.month in (1, 7) else "13:30"),
            f"UK clock mismatch {d}")
    require(all(v.date().isoformat() == d for v in (start, end, lo, hi))
            and lo.strftime("%H:%M") == "16:30" and hi-lo == timedelta(minutes=15),
            f"API clock mismatch {d}")
    raw = pd.Series(int(lo.timestamp()) + 60*np.arange(15, dtype=np.int64))
    utc = pd.date_range(start, periods=15, freq="min")
    decoded = pd.DatetimeIndex(ftmo_us100_utc_from_raw(raw))
    require(decoded.as_unit("s").equals(utc.as_unit("s")),
            f"Repository historical clock mismatch {d}")
    return start, end, lo, hi, shift, raw, utc


def ordinary(p):
    require(p.is_file() and not p.is_symlink() and p.resolve() == p.absolute(),
            f"Missing or redirected file {p}")
    return p


def year_inputs(year, cfg):
    require(year in (2022, 2023, 2024), "Year outside pilot")
    raw = Path(cfg["raw_data_dir"]) / f"us100_cash_m1_raw_{year}"
    val = Path(cfg["validated_data_dir"]) / f"us100_cash_m1_utc_{year}"
    rfile = ordinary(raw / (raw.name+".csv"))
    manifest = ordinary(raw / (raw.name+".json"))
    vfile = ordinary(val / (val.name+".csv"))
    rec = verify_raw_dataset(raw)
    source = json.loads(manifest.read_text(encoding="utf-8"))["source"]
    require(rec["symbol"] == ny.SYMBOL == source["symbol"]
            and source["broker_server"] == "FTMO-Server" and source["broker_company"]
            and source["symbol_digits"] == 2 and source["symbol_point"] == .01,
            f"Check source and instrument metadata for {year}")
    info = dict(raw_m1=rec["sha256"], validated_m1=ny.digest(vfile),
                source={k: source[k] for k in ("broker_server", "broker_company",
                                                "symbol", "symbol_digits", "symbol_point")})
    r = pd.read_csv(rfile, usecols=["mt5_time_raw"]+BARS,
                    float_precision="round_trip").set_index("mt5_time_raw")
    v = pd.read_csv(vfile, usecols=["datetime"]+BARS, float_precision="round_trip")
    v.index = pd.to_datetime(v.pop("datetime"), utc=True)
    planned = [window(d) for d in DATES if d.startswith(str(year))]
    r = r.loc[r.index.isin(np.concatenate([w[5].to_numpy() for w in planned]))]
    v = v.loc[v.index.isin(pd.DatetimeIndex([t for w in planned for t in w[6]]))]
    for table in (r, v):
        require(len(table) == 60 and table.index.is_unique and table.index.is_monotonic_increasing,
                f"Check sampled M1 coverage and order {year}")
    for d in DATES:
        if not d.startswith(str(year)):
            continue
        start, end, lo, hi, shift, seq, utc = window(d)
        a = r.reindex(seq.to_numpy())[BARS].to_numpy(float)
        b = v.reindex(utc)[BARS].to_numpy(float)
        require(np.isfinite(a).all() and np.array_equal(a, b) and (b[:, 4] > 0).all(),
                f"Check M1 coverage or mapping {d}")
        require((b[:, 2] > 0).all() and (b[:, 2] <= b[:, [0, 3]].min(axis=1)).all()
                and (b[:, 1] >= b[:, [0, 3]].max(axis=1)).all(), f"Invalid M1 {d}")
        yield d, dict(**info, session=d, offset_h=shift, utc_start=start.isoformat(),
                      utc_end_exclusive=end.isoformat(), api_from=lo.isoformat(),
                      api_to_inclusive=hi.isoformat()), b


def plan(cfg):
    specs, bars = {}, {}
    for y in (2024, 2023, 2022):
        print("Checking existing M1", y, flush=True)
        for d, spec, b in year_inputs(y, cfg):
            specs[d], bars[d] = spec, b
    require(tuple(specs) == DATES and len(specs) == 12, "Calendar mismatch")
    require(len({json.dumps(s["source"], sort_keys=True) for s in specs.values()}) == 1,
            "Inconsistent source across years")
    return dict(version=1, symbol=ny.SYMBOL, flags="COPY_TICKS_ALL",
                dates=specs, guard_second="09:45:00 NY including milliseconds",
                script_lf_sha256=hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()), bars


def analyse(x, d, bars):
    start, end, lo, hi, offset, _, _ = window(d)
    require(isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype.names == ny.FIELDS,
            f"STOP: tick schema {d}")
    ms = x["time_msc"]
    require(ms.dtype.kind in "iu" and (ms >= int(lo.timestamp())*1000).all()
            and (ms < (int(hi.timestamp())+1)*1000).all()
            and np.array_equal(ms//1000, x["time"]) and (ms[1:] >= ms[:-1]).all(),
            f"STOP: raw interval, seconds or order {d}")
    utc = ms.astype(np.int64) - offset*3600000
    left, right = (int(t.timestamp())*1000 for t in (start, end))
    require((utc >= left).all() and (utc < right+1000).all(), f"STOP: UTC interval {d}")
    if len(utc):
        require(all(datetime.fromtimestamp(int(t)/1000, ny.UTC).astimezone(ny.NY).date().isoformat() == d
                    for t in utc[[0, -1]]), f"STOP: NY interval {d}")
    require(np.isfinite(x["bid"]).all() and np.isfinite(x["ask"]).all()
            and (x["bid"] > 0).all() and (x["ask"] >= x["bid"]).all(),
            f"STOP: corrupt quote {d}")
    # One predeclared endpoint second. No guard tick enters the 15-minute comparison.
    core = utc < right
    times = utc[core]
    bid = x["bid"][core]
    edges = np.searchsorted(times, left + np.arange(16)*60000)
    represented = miss = vol = 0
    for bar, i, j in zip(bars, edges[:-1], edges[1:], strict=True):
        if i == j:
            continue
        p = bid[i:j]
        represented += 1
        miss += int(not np.allclose([p[0], p.max(), p.min(), p[-1]], bar[:4], atol=1e-8, rtol=0))
        vol += int(j-i != bar[4])
    gaps = np.diff(np.r_[left, times, right])
    state = ("empty" if not len(times) else "partial" if represented < 15 else
             "ohlc_review" if miss else "gap_review" if gaps.max() > 5000 else "sample_match")
    result = dict(state=state, ticks=len(times), guard_ticks=len(utc)-len(times),
                  minutes=represented, ohlc_miss=miss, volume_miss=vol,
                  ties=int((np.diff(times) == 0).sum()), gaps_gt5=int((gaps > 5000).sum()) if len(times) else None,
                  max_gap_ms=int(gaps.max()) if len(times) else None)
    table = pd.DataFrame(x)
    table.insert(0, "sequence", np.arange(len(x)))
    table.insert(1, "utc_candidate", pd.to_datetime(utc, unit="ms", utc=True))
    table.insert(2, "segment", np.where(core, "probe", "guard"))
    return result, table


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def inspect(folder, d, key, bars):
    m = json.loads(ordinary(folder/"manifest.json").read_bytes())
    require(m["plan"] == key and m["date"] == d, "Checkpoint identity mismatch")
    for f in ("ticks.npy", "ticks.csv"):
        require(ny.digest(ordinary(folder/f)) == m["sha256"][f], f"Checkpoint drift {d} {f}")
    result, _ = analyse(np.load(folder/"ticks.npy", allow_pickle=False), d, bars)
    require(m["result"] == result, f"Checkpoint summary drift {d}")
    return result


def acquire(api, dest, d, spec, key, bars):
    _, _, lo, hi, _, _, _ = window(d)
    ny.source(api, spec)
    print("Requesting", d, flush=True)
    x = api.copy_ticks_range(ny.SYMBOL, lo, hi, api.COPY_TICKS_ALL)
    if x is None:
        raise RuntimeError(f"MT5 call failed {d}: {api.last_error()}. Availability inconclusive.")
    result, table = analyse(x, d, bars)
    status = api.last_error() if not len(x) else None
    if not len(x):
        print("Empty response", d, "MT5 status", status)
    with TemporaryDirectory(dir=dest, prefix=".pending-") as temp:
        stage = Path(temp)/"result"
        stage.mkdir()
        np.save(stage/"ticks.npy", x, allow_pickle=False)
        table.to_csv(stage/"ticks.csv", index=False, lineterminator="\n")
        m = dict(plan=key, date=d, empty_status=status, version=api.__version__, received=datetime.now(ny.UTC).isoformat(),
                 result=result, sha256={f: ny.digest(stage/f) for f in ("ticks.npy", "ticks.csv")})
        (stage/"manifest.json").write_bytes(encode(m))
        inspect(stage, d, key, bars)
        require(not (dest/d).exists(), "Refusing to replace earlier evidence")
        stage.rename(dest/d)
    return result


def run(dest, online, cfg):
    require(dest.resolve() == dest.absolute() and not dest.resolve().is_relative_to(ny.ROOT),
            "Unsafe output location")
    frozen, bars = plan(cfg)
    data = encode(frozen)
    key = hashlib.sha256(data).hexdigest()
    dest.mkdir(exist_ok=True, parents=True)
    file = dest/"plan.json"
    if not file.exists():
        require(not online, "Run offline first")
        with TemporaryDirectory(dir=dest) as tmp:
            p = Path(tmp)/"plan.json"
            p.write_bytes(data)
            p.rename(file)
    require(ordinary(file).read_bytes() == data, "STOP: plan, code or M1 provenance changed")
    print("Frozen plan", key)
    pending = []
    rows = {}
    for d, spec in frozen["dates"].items():
        if (dest/d).exists():
            rows[d] = inspect(dest/d, d, key, bars[d])
        else:
            pending.append(d)
        print(d, spec["api_from"], spec["api_to_inclusive"], rows.get(d, "pending"))
    print("Verified checkpoints", len(rows), "pending", len(pending), flush=True)
    require(not pending or not (dest/"availability.csv").exists(), "Incomplete archive with existing report")
    if pending and online:
        require(not any(row["ohlc_miss"] for row in rows.values()),
                "Review earlier OHLC mismatch before any more requests")
        require(shutil.disk_usage(dest).free > 100_000_000, "Insufficient pilot space")
        import MetaTrader5 as api
        require(api.initialize(), "Cannot initialise MT5")
        try:
            for d in pending:
                rows[d] = acquire(api, dest, d, frozen["dates"][d], key, bars[d])
                print(d, rows[d], flush=True)
                require(rows[d]["ohlc_miss"] == 0, f"STOP: review bid OHLC and clock {d}")
        finally:
            api.shutdown()
    if len(rows) == len(DATES):
        summary = pd.DataFrame([dict(session=d, **rows[d]) for d in DATES])
        report = dest/"availability.csv"
        body = summary.to_csv(index=False, lineterminator="\n").encode()
        if report.exists():
            require(ordinary(report).read_bytes() == body, "Summary drift")
        else:
            with TemporaryDirectory(dir=dest) as tmp:
                p = Path(tmp)/report.name
                p.write_bytes(body)
                p.rename(report)
        print(summary.to_string(index=False))
        print("Summary SHA256", ny.digest(report))
    if not online:
        print("Offline checks complete. No MT5 connection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--acquire", action="store_true", help="Only the twelve frozen probes")
    args = parser.parse_args()
    require(os.name == "nt" and DEST.is_absolute() and Path("E:/").is_dir(), "Check E: drive")
    require(ny.git("branch", "--show-current") == ny.BRANCH, "Wrong research branch")
    run(DEST, args.acquire, RESEARCH_CONFIG)
