"""Bounded historical quote check. Default mode is entirely offline."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

BASE = "c52d010bce05ad8b89c6f894e2dbd35e0e30c280"
BRANCH = "research/stochastic-decision-and-control"
ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")
UTC = timezone.utc
SYMBOL = "US100.cash"
PILOT = {"2025-03-07": 2, "2025-03-10": 3}
CAL = "b24a0745c439e9d16efdf10dd7892abff96b45ccfd7194585ba5034e688d56b8"
FOLD = "fa2b75d8b77be1dc253bb42d117e370a7c3983eff7dd8cf7cc09fdb384bdbe14"
FIELDS = ("time", "bid", "ask", "last", "volume", "time_msc", "flags", "volume_real")


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def freeze():
    require(git("branch", "--show-current") == BRANCH and git("rev-parse", "HEAD") == "7784a855c8d2a39b0f49afb026e13d93f9120b19",
            "Unexpected branch or commit")
    def read(name):
        body = git("show", BASE + ":artifacts/research_tables/" + name + ".csv")
        return list(csv.DictReader(body.splitlines()))
    days = sorted({r["session"] for r in read("strategy_research/entry_pair_counts")})
    folds = read("conditional_payoff/payoff_folds")
    def key(items):
        return hashlib.sha256("\n".join(items).encode()).hexdigest()
    require(len(days) == 111 and key(days) == CAL and set(PILOT) <= set(days),
            "Discovery membership changed")
    require(all(date.fromisoformat(d).year == 2025 for d in days)
            and not set(days) & {"2025-06-03", "2025-06-04"}, "Excluded day")
    require(days[20:] == [r["session"] for r in folds] and
            key([r["session"]+" "+r["block"] for r in folds]) == FOLD, "Fold drift")
    return days


def utc(d, hm):
    t = datetime.fromisoformat(d + "T" + hm).replace(tzinfo=NY)
    u = t.astimezone(UTC)
    require(u.astimezone(NY) == t and t.utcoffset() == t.replace(fold=1).utcoffset(),
            "Ambiguous or invalid local clock")
    return u


def window(d, part, days):
    require(d in PILOT and d in days and part in ("overlap", "extension"), "Outside plan")
    a, b = ("13:50", "13:59") if part == "overlap" else ("13:50", "15:00")
    start, end = utc(d, a), utc(d, b)
    shift = timedelta(hours=PILOT[d])
    require(2 + int(bool(start.astimezone(NY).dst())) == PILOT[d], "DST mismatch")
    lo, hi = start + shift, end + shift
    require(all(x.date().isoformat() == d for x in (lo, hi, start, end))
            and lo.hour == 20 and lo.minute == 50 and hi > lo, "Clock boundary")
    return lo, hi, shift


def check(x, lo, hi, shift, d, part):
    require(x is not None and len(x) and x.dtype.names == FIELDS, "Missing or invalid ticks")
    ms = x["time_msc"]
    require(np.array_equal(ms // 1000, x["time"]) and (ms[1:] >= ms[:-1]).all()
            and (ms >= int(lo.timestamp())*1000).all()
            and (ms < int(hi.timestamp())*1000).all(), "STOP: source timestamp violation")
    true_ms = ms - int(shift.total_seconds())*1000
    end = "13:59" if part == "overlap" else "15:00"
    require((true_ms >= int(utc(d,"13:50").timestamp())*1000).all() and
            (true_ms < int(utc(d,end).timestamp())*1000).all() and
            all(datetime.fromtimestamp(int(t)/1000, UTC).astimezone(NY).date().isoformat() == d
                for t in (true_ms[0], true_ms[-1])), "STOP: NY timestamp violation")
    require((np.isfinite(x["bid"]) & np.isfinite(x["ask"]) &
             (x["bid"] > 0) & (x["ask"] >= x["bid"])).all(), "Invalid quote")


def references(days, cfg):
    refs = {}
    for d in PILOT:
        def private(folder, suffix):
            p = cfg[folder+"_data_dir"]/("us100_cash_ticks_" +
                 ("utc" if folder == "validated" else "raw")+"_2025")/(d+suffix)
            require(p.resolve() == p.absolute() and not p.resolve().is_relative_to(ROOT),
                    "Unexpected archive path")
            return p
        m = json.loads(private("validated", ".json").read_text(encoding="utf-8"))
        s = m["source"]
        require(m["date"] == d and m["symbol"] == s["symbol"] == SYMBOL and
                m["chart_mode"] == 0 and s["symbol_digits"] == 2 and s["symbol_point"] == .01
                and s["broker_server"] == "FTMO-Server" and s["broker_company"]
                and m["offset_h"] == PILOT[d] and
                datetime.fromisoformat(m["utc_start"]) == utc(d,"07:30") and
                datetime.fromisoformat(m["utc_end_exclusive"]) == utc(d,"14:00"),
                "Archive source or clock mismatch")
        p = private("raw", ".npy")
        require(digest(p) == m["raw_sha256"], "Archive hash mismatch")
        old = np.load(p, allow_pickle=False)
        lo, hi, shift = window(d, "extension", days)
        ms = old["time_msc"]
        ref = old[(ms >= int(lo.timestamp())*1000) & (ms < int(utc(d,"14:00").timestamp()
              + shift.total_seconds())*1000 - 1000)]
        require(len(ref) and len(old) == m["rows"], "Missing reference")
        refs[d] = (ref, m)
        print(d, "offset", PILOT[d], "UTC", lo-shift, hi-shift, "reference rows", len(ref))
    return refs


def minute_plan(d, days):
    _, _, shift = window(d, "extension", days)
    start, stop = utc(d, "07:30"), utc(d, "14:59")
    a = start + shift
    b = stop + shift - timedelta(minutes=1)
    require(a.date().isoformat() == b.date().isoformat() == d and
            (a.hour, a.minute, b.hour, b.minute) == (14, 30, 21, 58),
            "Unexpected historical request clock")
    return a, b, start, stop, shift


def pilot_ticks(d, days, cfg, ref, m):
    folder = cfg["research_data_root"] / "discovery_ny_exit_pilot_v1"
    p = folder / (d + ".npy")
    j = folder / (d + ".json")
    old = cfg["raw_data_dir"] / "us100_cash_ticks_raw_2025" / (d + ".npy")
    for f in (p, j, old):
        require(f.resolve() == f.absolute() and not f.resolve().is_relative_to(ROOT),
                "Unexpected input path")
    meta = json.loads(j.read_text(encoding="utf-8"))
    lo, hi, shift = window(d, "extension", days)
    require(meta["session"] == d and meta["symbol"] == SYMBOL and
            meta["base"] == BASE and meta["calendar"] == CAL and
            meta["source_server"] == m["source"]["broker_server"] and
            meta["offset_h"] == PILOT[d] and meta["api_from"] == lo.isoformat() and
            meta["api_to"] == (hi-timedelta(seconds=1)).isoformat() and
            digest(p) == meta["raw_sha256"] and
            digest(old) == m["raw_sha256"] == meta["source_archive_sha"], "Pilot provenance")
    new = np.load(p, allow_pickle=False)
    check(new, lo, hi, shift, d, "extension")
    archive = np.load(old, allow_pickle=False)
    t = archive["time_msc"]
    seam = int(lo.timestamp()) * 1000
    boundary = int((utc(d, "14:00")+shift).timestamp()) * 1000
    require(len(new) == meta["rows"] and archive.dtype == new.dtype and
            (t[1:] >= t[:-1]).all() and (t < boundary).all() and
            np.array_equal(new[new["time_msc"] < boundary-1000], ref), "Overlap failure")
    # Use one stream on each side of the seam. Never append duplicate overlap.
    x = np.concatenate([archive[t < seam], new])
    ms = x["time_msc"]
    a, _, _, stop, _ = minute_plan(d, days)
    require(ms[0] >= int(a.timestamp())*1000 and (ms[1:] >= ms[:-1]).all() and
            np.array_equal(ms//1000, x["time"]), "Joined clock")
    x = x[ms < int((stop+shift).timestamp())*1000]
    require((np.isfinite(x["bid"]) & np.isfinite(x["ask"]) &
             (x["ask"] >= x["bid"]) & (x["bid"] > 0)).all(), "Invalid joined quote")
    return x, meta["raw_sha256"]


def reconcile(d, days, bars, x):
    a, b, start, stop, shift = minute_plan(d, days)
    require(bars is not None and len(bars) > 0 and bars.dtype.names and
            "time" in bars.dtype.names, "M1 unavailable")
    t = bars["time"]
    require(t.dtype.kind in "iu" and (t >= int(a.timestamp())).all() and
            (t <= int(b.timestamp())).all(), "STOP: out-of-scope bar")
    corrected = t.astype(np.int64) - int(shift.total_seconds())
    grid = np.arange(int(start.timestamp()), int(stop.timestamp()), 60)
    require(len(grid) == 449 and np.array_equal(corrected, grid),
            "STOP: missing, repeated or misaligned M1 openings")
    names = ("open", "high", "low", "close")
    native = np.column_stack([bars[k] for k in names])
    vol = bars["tick_volume"]
    require(np.isfinite(native).all() and (native > 0).all() and
            np.isfinite(vol).all() and (vol >= 0).all() and
            (native[:,1] == native.max(axis=1)).all() and
            (native[:,2] == native.min(axis=1)).all(), "Invalid M1 fields")
    edges = np.searchsorted(x["time_msc"], np.r_[t, t[-1]+60].astype(np.int64)*1000)
    n = np.diff(edges)
    require(edges[0] == 0 and edges[-1] == len(x) and (n > 0).all(), "Incomplete quotes")
    bid = x["bid"]
    i = edges[:-1]
    calc = np.column_stack([bid[i], np.maximum.reduceat(bid, i),
                            np.minimum.reduceat(bid, i), bid[edges[1:]-1]])
    err = np.abs(calc-native).max(axis=1)
    diff = n.astype(np.int64)-vol.astype(np.int64)
    result = []
    for label, l, r in (("context",0,90), ("anchor",90,120), ("core",120,380),
                         ("seam",380,390), ("extension",390,449)):
        z = slice(l,r)
        result.append(dict(session=d, segment=label, minutes=r-l,
                           ohlc_miss=int((err[z] > 1e-7).sum()),
                           max_error=float(err[z].max()),
                           count_miss=int((diff[z] != 0).sum()),
                           count_abs=int(np.abs(diff[z]).sum()),
                           zero_weight_input=int((vol[z] == 0).sum())))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-m1", action="store_true")
    args = parser.parse_args()
    days = freeze()
    from src.research_config import RESEARCH_CONFIG as cfg
    refs = references(days, cfg)
    out = cfg["research_data_root"] / "discovery_ny_m1_pilot_v1"
    require(not out.exists() and out.resolve() == out.absolute()
            and not out.resolve().is_relative_to(ROOT), "Existing or unsafe destination")
    data = {}
    for d in PILOT:
        data[d] = pilot_ticks(d, days, cfg, *refs[d])
        a,b,start,stop,_ = minute_plan(d, days)
        print(d, "UTC", start, stop, "API inclusive", a, b, "quotes", len(data[d][0]))
    print("Both tick histories verified offline")
    if not args.acquire_m1:
        return
    import MetaTrader5 as api
    require(api.initialize(), "MT5 unavailable")
    try:
        out.mkdir(exist_ok=False)
        rows = []
        for d in PILOT:
            src = refs[d][1]["source"]
            account = api.account_info()
            require(account is not None and account.server == src["broker_server"]
                    and account.company == src["broker_company"], "Account mismatch")
            a,b,start,stop,shift = minute_plan(d, days)
            bars = api.copy_rates_range(SYMBOL, api.TIMEFRAME_M1, a, b)
            report = reconcile(d, days, bars, data[d][0])
            file = out/(d+".npy")
            with file.open("xb") as f:
                np.save(f, bars, allow_pickle=False)
            meta = dict(session=d, symbol=SYMBOL, calendar=CAL, code=git("rev-parse","HEAD"),
                        script_sha256=digest(Path(__file__)), api=api.__version__,
                        server=src["broker_server"], offset_h=PILOT[d],
                        api_from=a.isoformat(), api_to_inclusive=b.isoformat(),
                        utc_start=start.isoformat(), utc_end_exclusive=stop.isoformat(),
                        archive_sha256=refs[d][1]["raw_sha256"], pilot_sha256=data[d][1],
                        bars_sha256=digest(file), rows=len(bars))
            with (out/(d+".json")).open("x", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            rows.extend(report)
            for row in report:
                print(row)
            require(not any(r["ohlc_miss"] for r in report), "STOP: bid OHLC mismatch")
        with (out/"agreement.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    finally:
        api.shutdown()


if __name__ == "__main__":
    main()