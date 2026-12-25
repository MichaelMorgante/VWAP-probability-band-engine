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
    require(git("branch", "--show-current") == BRANCH and git("rev-parse", "HEAD") == BASE,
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


def run(api, days, refs, out):
    def request(d, part):
        lo, hi, shift = window(d, part, days)
        last = hi - timedelta(seconds=1)
        x = api.copy_ticks_range(SYMBOL, lo, last, api.COPY_TICKS_ALL)
        check(x, lo, hi, shift, d, part)
        return x

    # First pass admits no extension until both clock checks agree.
    for d, (ref, m) in refs.items():
        account = api.account_info()
        require(account.server == m["source"]["broker_server"] and
                account.company == m["source"]["broker_company"], "Source mismatch")
        x = request(d, "overlap")
        cut = int(window(d, "overlap", days)[1].timestamp())*1000 - 1000
        a, b = [v[v["time_msc"] < cut] for v in (ref, x)]
        require(len(a) > 0 and np.array_equal(a,b), "Overlap changed. Stop before extension")
        print(d, "ordered overlap OK", len(a))

    for d, (ref, m) in refs.items():
        account = api.account_info()
        require(account.server == m["source"]["broker_server"] and
                account.company == m["source"]["broker_company"], "Source changed")
        x = request(d, "extension")
        lo, hi, shift = window(d, "extension", days)
        ms = x["time_msc"]
        start = int((utc(d,"14:00")+shift).timestamp())*1000
        require(np.array_equal(x[ms < start-1000], ref), "Seam mismatch")
        # Exclude the uncertain last second from all coverage claims.
        finish = int(hi.timestamp())*1000-1000
        z = ms[(ms >= start) & (ms < finish)]
        require(len(z) > 0, "No verifiable afternoon support")
        gaps = np.diff(np.r_[start,z,finish])
        summary = dict(session=d, rows=len(x), extension_rows=len(z),
                       represented_minutes=len(np.unique((z-start)//60000)),
                       ties=int((np.diff(z)==0).sum()), gaps_gt5=int((gaps>5000).sum()),
                       max_gap_ms=int(gaps.max()), last_tick_ge_145405=bool(
                       (z >= start+3245000).any()))
        p = out/(d+".npy")
        with p.open("xb") as f:
            np.save(f, x, allow_pickle=False)
        meta = dict(summary, symbol=SYMBOL, source_archive_sha=m["raw_sha256"],
                    source_server=m["source"]["broker_server"], api=api.__version__,
                    offset_h=PILOT[d], api_from=lo.isoformat(),
                    api_to=(hi-timedelta(seconds=1)).isoformat(), final_second_verified=False,
                    base=BASE, calendar=CAL, raw_sha256=digest(p))
        with (out/(d+".json")).open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-pilot", action="store_true")
    args = parser.parse_args()
    days = freeze()
    from src.research_config import RESEARCH_CONFIG as cfg
    refs = references(days, cfg)
    root = cfg["research_data_root"]
    out = root/"discovery_ny_exit_pilot_v1"
    require(not out.exists() and out.resolve() == out.absolute()
            and not out.resolve().is_relative_to(ROOT), "Existing or unsafe destination")
    require(shutil.disk_usage(root).free >= 1000000000, "Less than 1 GB free")
    print("111 discovery | 20 history | 91 scored | offline checks passed")
    if not args.acquire_pilot:
        return
    import MetaTrader5 as api
    require(api.initialize(), "MT5 unavailable")
    try:
        out.mkdir(exist_ok=False)
        run(api, days, refs, out)
    finally:
        api.shutdown()


if __name__ == "__main__":
    main()