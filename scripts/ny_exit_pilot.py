"""Discovery-only New York quote and M1 preparation. Default mode is entirely offline."""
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
    require(git("branch", "--show-current") == BRANCH and git("rev-parse", "HEAD") == "e0438e61fecf210cfa5a28017be56f863e2be929",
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


def offset(d):
    return 2 if d < "2025-03-09" else 3


def window(d, part, days):
    require(d in days and part in ("overlap", "extension"), "Outside plan")
    a, b = ("13:50", "13:59") if part == "overlap" else ("13:50", "15:00")
    start, end = utc(d, a), utc(d, b)
    shift = timedelta(hours=offset(d))
    require(2 + int(bool(start.astimezone(NY).dst())) == offset(d), "DST mismatch")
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
    for d in days:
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
                and m["offset_h"] == offset(d) and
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
    folder = location(cfg, d, "ticks")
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
            meta["offset_h"] == offset(d) and meta["api_from"] == lo.isoformat() and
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


def location(cfg, d, kind):
    root = cfg["research_data_root"]
    if d in PILOT:
        path = root / ("discovery_ny_exit_pilot_v1" if kind=="ticks" else
                       "discovery_ny_m1_pilot_v1")
    else:
        path = root / "ny_extension_v1" / kind
    require(path.resolve()==path.absolute() and not path.resolve().is_relative_to(ROOT),
            "Unsafe destination")
    return path


def paths(cfg,d,kind):
    folder = location(cfg,d,kind)
    pair = (folder/(d+".npy"), folder/(d+".json"))
    require(all(not f.is_symlink() and f.resolve()==f.absolute() for f in pair),
            "Unsafe checkpoint")
    require(pair[0].exists()==pair[1].exists(), "Partial checkpoint: "+d+" "+kind)
    return pair


def save(cfg,d,kind,x,meta):
    require(d not in PILOT, "Pilot is read only")
    f,j = paths(cfg,d,kind)
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open("xb") as stream:
        np.save(stream,x,allow_pickle=False)
    meta.update(rows=len(x),script_sha256=digest(Path(__file__)),base=BASE,calendar=CAL,
                session=d,symbol=SYMBOL,offset_h=offset(d))
    meta["raw_sha256" if kind=="ticks" else "bars_sha256"] = digest(f)
    with j.open("x",encoding="utf-8") as stream:
        json.dump(meta,stream,indent=2)


def source(api,m):
    account = api.account_info()
    require(account is not None and account.server==m["source"]["broker_server"]
            and account.company==m["source"]["broker_company"], "Source changed")


def process(d, days, cfg, pair, api=None):
    require(d in days and len(days)==111, "Outside calendar")
    ref,m = pair
    lo,hi,shift = window(d,"extension",days)
    a,b,start,stop,_ = minute_plan(d,days)
    tf,tj = paths(cfg,d,"ticks")
    bf,bj = paths(cfg,d,"m1")
    require(not bf.exists() or tf.exists(), "Missing tick checkpoint")
    require(d not in PILOT or (tf.exists() and bf.exists()), "Missing prior pilot")
    if not tf.exists():
        if api is None:
            return None
        source(api,m)
        last = hi-timedelta(seconds=1)
        ticks = api.copy_ticks_range(SYMBOL,lo,last,api.COPY_TICKS_ALL)
        check(ticks,lo,hi,shift,d,"extension")
        cutoff = int((utc(d,"14:00")+shift).timestamp())*1000-1000
        require(np.array_equal(ticks[ticks["time_msc"]<cutoff],ref),"Ordered overlap changed")
        save(cfg,d,"ticks",ticks,dict(api=api.__version__,api_from=lo.isoformat(),
             api_to=last.isoformat(),source_server=m["source"]["broker_server"],
             source_archive_sha=m["raw_sha256"],final_second_verified=False))
    x,sha = pilot_ticks(d,days,cfg,ref,m)
    if not bf.exists():
        if api is None:
            return None
        source(api,m)
        bars = api.copy_rates_range(SYMBOL,api.TIMEFRAME_M1,a,b)
        reconcile(d,days,bars,x)
        save(cfg,d,"m1",bars,dict(api=api.__version__,api_from=a.isoformat(),
             api_to_inclusive=b.isoformat(),server=m["source"]["broker_server"],
             archive_sha256=m["raw_sha256"],pilot_sha256=sha,
             utc_start=start.isoformat(),utc_end_exclusive=stop.isoformat()))
    info = json.loads(bj.read_text(encoding="utf-8"))
    require(info["session"]==d and info["calendar"]==CAL and info["symbol"]==SYMBOL
            and info["offset_h"]==offset(d) and info["api_from"]==a.isoformat()
            and info["api_to_inclusive"]==b.isoformat() and info["rows"]==449
            and info["server"]==m["source"]["broker_server"]
            and info["archive_sha256"]==m["raw_sha256"] and info["pilot_sha256"]==sha
            and digest(bf)==info["bars_sha256"], "M1 checkpoint mismatch")
    bars = np.load(bf,allow_pickle=False)
    rows = reconcile(d,days,bars,x)
    ms = x["time_msc"].astype(np.int64)-int(shift.total_seconds())*1000
    for row,(left,right) in zip(rows,[(0,90),(90,120),(120,380),(380,390),(390,449)]):
        l = int(start.timestamp())*1000+left*60000
        r = int(start.timestamp())*1000+right*60000
        first,last = np.searchsorted(ms,[l,r])
        z = ms[first:last]
        # Include the actual preceding quote for each inter-segment gap.
        diff = np.diff(np.r_[ms[first-1] if first else l,z])
        if right==449:
            diff = np.r_[diff,r-z[-1]]
        row.update(quotes=len(z),ties=int((np.diff(z)==0).sum()),
                   gaps_gt5=int((diff>5000).sum()),max_gap_ms=int(diff.max()),
                   role="history" if d in days[:20] else "scored")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-ny",action="store_true")
    args = parser.parse_args()
    days = freeze()
    from src.research_config import RESEARCH_CONFIG as cfg
    refs = references(days,cfg)
    pending,ready = [],{}
    for d in days:
        print("check",d,flush=True)
        rows = process(d,days,cfg,refs[d])
        if rows is not None:
            require(not any(y["ohlc_miss"] for y in rows),"OHLC mismatch: "+d)
        if rows is None:
            pending.append(d)
        else:
            ready[d]=rows
    print("Verified dates",len(ready),"pending",len(pending),
          "offset2",sum(offset(d)==2 for d in days),"offset3",sum(offset(d)==3 for d in days))
    require(all(d in ready for d in PILOT) and len(pending)<=109
            and sum(offset(d)==2 for d in days)==24,"Pilot or clock failure")
    if pending:
        require(shutil.disk_usage(cfg["research_data_root"]).free>=2_000_000_000,"Need 2 GB free")
        if not args.acquire_ny:
            print("Offline plan verified. No terminal connection.")
            return
        import MetaTrader5 as api
        require(api.initialize(),"MT5 unavailable")
        try:
            for i,d in enumerate(pending,1):
                print("acquire",i,len(pending),d,flush=True)
                rows = process(d,days,cfg,refs[d],api)
                require(not any(y["ohlc_miss"] for y in rows),"OHLC mismatch: "+d)
                ready[d]=rows
        finally:
            api.shutdown()
    rows = [r for d in days for r in ready[d]]
    require(len(rows)==555 and sum(r["minutes"] for r in rows)==49839,"Coverage ledger")
    out = location(cfg,days[0],"ticks").parent/"agreement.csv"
    require(not out.is_symlink() and out.resolve()==out.absolute(),"Unsafe ledger")
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    payload = buf.getvalue().encode()
    if out.exists():
        require(out.read_bytes()==payload,"Ledger drift")
    else:
        with out.open("xb") as f:
            f.write(payload)
    for role in ("history","scored"):
        for seg in ("context","anchor","core","seam","extension"):
            part = [r for r in rows if r["role"]==role and r["segment"]==seg]
            print(role,seg,{k:sum(r[k] for r in part) for k in
                  ("minutes","quotes","ties","gaps_gt5","count_miss","count_abs","zero_weight_input")},
                  "gap_dates",sum(r["gaps_gt5"]>0 for r in part),
                  "max_gap_ms",max(r["max_gap_ms"] for r in part))
    print("Complete",len(rows),digest(out))


if __name__=="__main__":
    main()