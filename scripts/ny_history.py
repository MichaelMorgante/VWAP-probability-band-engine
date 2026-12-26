"""Pack 113. Offline default. Earlier NY exploratory archive only."""
import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts import earlier_tick_pilot as p
from scripts import ny_exit_pilot as ny

check = ny.require
ROOT = p.DEST.parent / "ny_0730_1500_v1"
SAMPLE = ("2024-01-16", "2023-03-21", "2022-07-19", "2024-10-29")
PILOT = "ebc7dee2cf63622684561a6daa7b65f69340ed3f5acd24983214d0fc91e98be4"
YEARS = (2024, 2023, 2022)


def clock(d):
    a, b = ny.utc(d, "07:30"), ny.utc(d, "15:00")
    shift = 2 + int(bool(a.astimezone(ny.NY).dst()))
    lo, hi = [v + timedelta(hours=shift) for v in (a, b)]
    check(a.year in YEARS and a.weekday() < 5 and a.date().isoformat() == d
          and all(v.date() == a.date() for v in (b, lo, hi))
          and lo.strftime("%H:%M") == "14:30" and hi.strftime("%H:%M") == "22:00"
          and hi-lo == timedelta(minutes=450), "Clock boundary")
    return lo, hi, shift


def freeze(cfg):
    check(ny.digest(p.ordinary(p.DEST/"plan.json")) == PILOT, "Pack 112 plan changed")
    old = json.loads((p.DEST/"plan.json").read_bytes())["dates"]
    specs, bars, calendar = {}, {}, []
    for y in YEARS:
        # Reuse archive provenance, raw checks and the pilot's clock checks.
        ref = dict()
        for d, spec, sample in p.year_inputs(y, cfg):
            check(old[d] == spec, f"M1 provenance changed {d}")
            ref = {k: spec[k] for k in ("raw_m1", "validated_m1", "source")}
        name = f"us100_cash_m1_utc_{y}"
        frame = pd.read_csv(cfg["validated_data_dir"]/name/(name+".csv"),
                            usecols=["datetime"]+p.BARS)
        frame.index = pd.to_datetime(frame.pop("datetime"), utc=True)
        check(frame.index.is_unique and frame.index.is_monotonic_increasing, "M1 index")
        dates = pd.bdate_range(f"{y}-01-01", f"{y}-12-31").strftime("%Y-%m-%d")
        windows = [clock(d) for d in dates]
        raw = pd.Series(np.concatenate([int(lo.timestamp())+np.arange(449)*60
                                        for lo, _, _ in windows]))
        grid = pd.DatetimeIndex(p.ftmo_us100_utc_from_raw(raw))
        blocks = frame.reindex(grid)[p.BARS].to_numpy(float).reshape(-1, 449, 5)
        for i, (d, (lo, hi, shift), block) in enumerate(zip(dates, windows, blocks, strict=True)):
            check(grid[i*449] == ny.utc(d, "07:30") and grid[i*449+448] == ny.utc(d, "14:58"),
                  f"Historical clock {d}")
            ok = (np.isfinite(block).all(axis=1) & (block[:, 4] > 0) & (block[:, 2] > 0)
                  & (block[:, 2] <= block[:, [0, 3]].min(1))
                  & (block[:, 1] >= block[:, [0, 3]].max(1)))
            n = int(ok.sum())
            state = "planned" if n == 449 else "no_m1" if np.isnan(block).all() else "review_m1"
            calendar.append(dict(session=d, state=state, valid_m1=n, warmup=int(ok[:120].sum()),
                                 decisions=int(ok[120:385].sum()), tail=int(ok[385:].sum())))
            if state == "planned":
                specs[d] = dict(**ref, offset=shift, api_start=lo.isoformat(),
                                api_last=(hi-timedelta(seconds=1)).isoformat())
                bars[d] = block.copy()
    check(set(SAMPLE) <= specs.keys(), "Missing sample window. Review archived M1 first.")
    cal = pd.DataFrame(calendar)
    print(cal.groupby([cal.session.str[:4], "state"]).size().to_string())
    manifest = dict(version=1, symbol=ny.SYMBOL, pilot=PILOT, sample=SAMPLE, calendar=calendar,
                    script=hashlib.sha256(Path(__file__).read_text("utf8").encode()).hexdigest(),
                    dates=specs)
    return manifest, bars, cal


def analyse(d, x, b):
    lo, hi, shift = clock(d)
    check(isinstance(x, np.ndarray) and x.ndim == 1 and len(x) and x.dtype.names == ny.FIELDS
          and x["time_msc"].dtype.kind in "iu", f"STOP empty or invalid response {d}")
    ms = x["time_msc"]
    check((ms >= int(lo.timestamp())*1000).all() and (ms < int(hi.timestamp())*1000).all()
          and (ms[1:] >= ms[:-1]).all() and np.array_equal(ms//1000, x["time"]), f"STOP scope/order {d}")
    t = ms.astype("int64") - shift*3600000 - int(ny.utc(d, "07:30").timestamp())*1000
    check((t >= 0).all() and (t < 450*60000).all(), f"STOP UTC {d}")
    bid, ask = x["bid"], x["ask"]
    check(np.isfinite(bid).all() and np.isfinite(ask).all()
          and (bid > 0).all() and (ask >= bid).all(), f"STOP quote {d}")
    # Keep the last minute intact, with no completeness claim for its final second.
    edges = np.searchsorted(t, np.arange(450)*60000)
    counts = np.diff(edges)
    present = counts > 0
    i = edges[:-1][present]
    j = edges[1:][present]
    prices = bid[:edges[-1]]
    miss = 0
    if len(i):
        ohlc = np.column_stack([bid[i], np.maximum.reduceat(prices, i),
                                np.minimum.reduceat(prices, i), bid[j-1]])
        miss = int((np.abs(ohlc-b[present, :4]) > 1e-8).any(axis=1).sum())
    vol = counts[present] - b[present, 4]
    spread = ask-bid
    gaps = np.diff(np.r_[0, t, 450*60000])
    overlap = True
    if d in p.DATES:
        folder = p.DEST/d
        p.inspect(folder, d, PILOT, b[120:135])
        old = np.load(folder/"ticks.npy", allow_pickle=False)
        core = x[edges[120]:edges[135]]
        overlap = (old.dtype == core.dtype and
                   np.array_equal(old[old["time_msc"] < int(lo.timestamp()+135*60)*1000], core))
    # Quote age at scheduled instants and first subsequent quote by five seconds.
    origins = np.arange(120, 385)*60000
    prev = np.searchsorted(t, origins, side="right")-1
    fresh = (prev >= 0) & (origins-t[prev] <= 5000)
    def exits(h):
        deadlines = origins+h*60000
        nxt = np.searchsorted(t, deadlines)
        return int((np.r_[t, 10**10][nxt] <= deadlines+5000).sum())
    last = int(t[-1])
    passed = bool(present.all() and not miss and overlap and last >= (444*60+5)*1000
                  and np.any(spread > 0))
    return dict(session=d, passed=passed, ticks=len(x), overlap=overlap,
                warmup_minutes=int(present[:120].sum()), decision_minutes=int(present[120:385].sum()),
                exit_minutes=int(present[385:].sum()), ohlc_miss=miss,
                volume_miss=int(np.count_nonzero(vol)), volume_abs=int(abs(vol).sum()),
                ties=int((np.diff(t)==0).sum()), gaps_gt5=int((gaps>5000).sum()),
                max_gap_ms=int(gaps.max()), first_ms=int(t[0]), last_ms=last,
                zero_spread=int((spread==0).sum()), median_spread=round(float(np.median(spread)), 6),
                p99_spread=round(float(np.quantile(spread, .99)), 6),
                max_spread=round(float(spread.max()), 6), fresh_5s=int(fresh.sum()),
                exit15_5s=exits(15), exit60_5s=exits(60))


def put(path, body):
    with TemporaryDirectory(dir=ROOT) as tmp:
        f = Path(tmp)/path.name
        f.write_bytes(body)
        f.replace(path)


def verify(folder, d, key, b):
    meta = json.loads(p.ordinary(folder/"manifest.json").read_bytes())
    f = p.ordinary(folder/"ticks.npy")
    check(meta["plan"] == key and meta["session"] == d and meta["sha256"] == ny.digest(f),
          f"Checkpoint drift {d}")
    row = analyse(d, np.load(f, allow_pickle=False), b)
    check(row == meta["result"], f"Diagnostic drift {d}")
    return row


def fetch(api, d, spec, key, b):
    lo, hi, _ = clock(d)
    check(shutil.disk_usage(ROOT).free > 2_000_000_000, "Pause for disk space")
    ny.source(api, spec)
    x = api.copy_ticks_range(ny.SYMBOL, lo, hi-timedelta(seconds=1), api.COPY_TICKS_ALL)
    if x is None:
        raise RuntimeError(f"STOP {d} {api.last_error()}")
    row = analyse(d, x, b)
    with TemporaryDirectory(dir=ROOT, prefix=".pending-") as tmp:
        stage = Path(tmp)/"date"
        stage.mkdir()
        f = stage/"ticks.npy"
        np.save(f, x, allow_pickle=False)
        meta = dict(plan=key, session=d, api=api.__version__, received=datetime.now(ny.UTC).isoformat(),
                    sha256=ny.digest(f), result=row)
        (stage/"manifest.json").write_bytes(p.encode(meta))
        verify(stage, d, key, b)
        check(not (ROOT/d).exists(), "Existing evidence")
        stage.rename(ROOT/d)
    return row


def run(mode, cfg):
    check(ROOT.resolve() == ROOT.absolute() and not ROOT.is_relative_to(ny.ROOT), "Output location")
    plan, bars, cal = freeze(cfg)
    specs = plan["dates"]
    ROOT.mkdir(parents=True, exist_ok=True)
    file = ROOT/"plan.json"
    body = p.encode(plan)
    if not file.exists():
        check(mode == "offline", "Freeze offline first")
        put(file, body)
    check(p.ordinary(file).read_bytes() == body, "Plan drift")
    key = ny.digest(file)
    print("Plan", key, "planned", len(specs))
    put(ROOT/"calendar.csv", cal.to_csv(index=False, lineterminator="\n").encode())
    rows = {}
    for d in specs:
        if (ROOT/d).exists():
            rows[d] = verify(ROOT/d, d, key, bars[d])
    print("Verified", len(rows), "pending", len(specs)-len(rows), flush=True)
    if mode == "archive":
        check(set(SAMPLE) <= rows.keys(), "Complete sample first")
    todo = [d for d in (SAMPLE if mode == "sample" else specs) if d not in rows]
    if mode != "offline" and todo:
        check(all(r["passed"] for r in rows.values()), "Review flagged checkpoint first")
        import MetaTrader5 as api
        check(api.initialize(), "Cannot initialise MT5")
        try:
            for i, d in enumerate(todo, 1):
                print(i, len(todo), d, flush=True)
                rows[d] = fetch(api, d, specs[d], key, bars[d])
                if d in SAMPLE or not rows[d]["passed"]:
                    print(rows[d], flush=True)
                check(rows[d]["passed"], f"Review checkpoint {d}")
        finally:
            api.shutdown()
    if rows:
        df = pd.DataFrame([rows[d] for d in sorted(rows)])
        put(ROOT/"coverage.csv", df.to_csv(index=False, lineterminator="\n").encode())
        print(df.groupby(df.session.str[:4]).agg(
            dates=("session","size"), passed=("passed","sum"), ticks=("ticks","sum"),
            price_miss=("ohlc_miss","sum"), volume_miss=("volume_miss","sum"),
            gaps=("gaps_gt5","sum"), worst_ms=("max_gap_ms","max"),
            max_spread=("max_spread","max"), fresh=("fresh_5s","sum"),
            exit15=("exit15_5s","sum"), exit60=("exit60_5s","sum")).to_string())
        print("Coverage SHA256", ny.digest(ROOT/"coverage.csv"))
        print("Verified", len(rows), "pending", len(specs)-len(rows))
        check(df.passed.all(), "Flagged days. Stop for review.")
    if mode == "offline":
        print("Offline complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sample", action="store_true")
    group.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    check(os.name == "nt" and Path("E:/").is_dir() and ny.git("branch", "--show-current") == ny.BRANCH,
          "Check E drive and research branch")
    run("sample" if args.sample else "archive" if args.archive else "offline", p.RESEARCH_CONFIG)
