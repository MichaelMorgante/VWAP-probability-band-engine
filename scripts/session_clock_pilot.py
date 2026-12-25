"""Offline calendar first. Historical observations require explicit opt-in."""
import argparse
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import json
import shutil

import numpy as np

from scripts import ny_exit_pilot as ny
from src.research_config import RESEARCH_CONFIG as cfg

HEAD = "664bb9c614b9970298708e36df22347941380ca4"
# Historical API hours at the UTC start and London end (both half past).
CASES = {"2025-03-07": (3, 13), "2025-03-13": (4, 14), "2025-04-03": (4, 13)}
TOK, LON = ZoneInfo("Asia/Tokyo"), ZoneInfo("Europe/London")
UTC = timezone.utc
require = ny.require


def calendar():
    require(ny.git("branch", "--show-current") == ny.BRANCH and
            ny.git("rev-parse", "HEAD") == HEAD, "Revision mismatch")
    def rows(name):
        s = ny.git("show", ny.BASE + ":artifacts/research_tables/" + name + ".csv")
        return list(ny.csv.DictReader(s.splitlines()))
    days = sorted({r["session"] for r in rows("strategy_research/entry_pair_counts")})
    folds = rows("conditional_payoff/payoff_folds")
    def key(lines):
        return ny.hashlib.sha256("\n".join(lines).encode()).hexdigest()
    require(len(days) == 111 and key(days) == ny.CAL and
            [r["session"] for r in folds] == days[20:] and
            key([r["session"]+" "+r["block"] for r in folds]) == ny.FOLD,
            "Discovery calendar mismatch")
    return frozenset(days[20:51])


def plan(d, allowed):
    require(d in CASES and d in allowed, "Outside pilot")
    day = date.fromisoformat(d)
    prev = day-timedelta(days=1)
    require(day.year == 2025 and prev.isoformat() in allowed, "Neighbour outside initial block")
    def instant(z,h,m):
        t = datetime(day.year,day.month,day.day,h,m,tzinfo=z)
        u = t.astimezone(UTC)
        require(t.utcoffset() == t.replace(fold=1).utcoffset() and
                u.astimezone(z) == t, "Ambiguous clock")
        return u
    a,te = instant(TOK,10,30),instant(TOK,15,30)
    ls,b = instant(LON,6,0),instant(LON,11,30)
    shift = timedelta(hours=ny.offset(d))
    require(a < ls <= te < b <= ny.utc(d,"07:30"), "Window ordering")
    require(a.hour == 1 and te.hour == 6 and
            (a+shift).hour == CASES[d][0] and (b+shift).hour == CASES[d][1]
            and (a.minute,te.minute,b.minute) == (30,30,30), "API clock")
    for u in (a,b-timedelta(seconds=1)):
        require(u.date() == (u+shift).date() == day and
                all(u.astimezone(z).date() == day for z in (TOK,LON)) and
                u.astimezone(ny.NY).date() in (prev,day) and
                2+int(bool(u.astimezone(ny.NY).dst())) == ny.offset(d), "Date boundary")
    return a,b,ls,te,shift


def source(api,m):
    acct = api.account_info()
    require(acct is not None and acct.server == m["source"]["broker_server"]
            and acct.company == m["source"]["broker_company"], "Broker mismatch")


def validate(d,allowed,x,bars=None):
    a,b,ls,te,shift = plan(d,allowed)
    lo,hi = [int((u+shift).timestamp()) for u in (a,b)]
    require(x is not None and len(x)>0 and x.dtype.names == ny.FIELDS, "Ticks unavailable")
    ms = x["time_msc"]
    require(ms.dtype.kind in "iu" and (ms>=1000*lo).all() and (ms<1000*hi).all()
            and (ms[1:]>=ms[:-1]).all() and np.array_equal(ms//1000,x["time"]),
            "STOP: tick membership or order")
    true = ms.astype(np.int64)-int(shift.total_seconds())*1000
    require((true>=int(a.timestamp())*1000).all() and (true<int(b.timestamp())*1000).all(),
            "STOP: corrected timestamps")
    require((np.isfinite(x["bid"]) & np.isfinite(x["ask"]) &
             (x["bid"]>0) & (x["ask"]>=x["bid"])).all(), "Invalid quotes")
    if bars is None:
        return
    require(len(bars)>0 and bars.dtype.names and "time" in bars.dtype.names, "Bars unavailable")
    t = bars["time"]
    require(t.dtype.kind in "iu" and (t>=lo).all() and (t<=hi-120).all(),
            "STOP: M1 membership")
    start = int(a.timestamp())
    grid = np.arange(start,int(b.timestamp())-60,60,dtype=np.int64)
    require(np.array_equal(t.astype(np.int64)-int(shift.total_seconds()),grid),
            "STOP: incomplete M1 clock")
    mat = np.column_stack([bars[k] for k in ("open","high","low","close")])
    vol = bars["tick_volume"].astype(float)
    require(np.isfinite(mat).all() and (mat>0).all() and np.isfinite(vol).all()
            and (vol>=0).all(), "Invalid M1 fields")
    edges = np.searchsorted(true,1000*np.r_[grid,grid[-1]+60])
    n = np.diff(edges)
    require((n>0).all(), "Empty quote minute")
    bid = x["bid"][:edges[-1]]
    i = edges[:-1]
    recon = np.column_stack([bid[i],np.maximum.reduceat(bid,i),
                             np.minimum.reduceat(bid,i),bid[edges[1:]-1]])
    mismatch = np.abs(mat-recon).max(axis=1)>1e-7
    results = []
    for label,u,v in (("Tokyo",a,te),("London",ls,b-timedelta(minutes=1))):
        l,r = [(int(w.timestamp())-start)//60 for w in (u,v)]
        z = true[edges[l]:edges[r]]
        gaps = np.diff(np.r_[int(u.timestamp())*1000,z,int(v.timestamp())*1000])
        results.append(dict(session=d,window=label,minutes=r-l,quotes=len(z),
            ties=int((np.diff(z)==0).sum()),gaps_gt5=int((gaps>5000).sum()),
            max_gap_ms=int(gaps.max()),ohlc_miss=int(mismatch[l:r].sum()),
            volume_miss=int((n[l:r]!=vol[l:r]).sum()),zero_volume=int((vol[l:r]==0).sum())))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-pilot",action="store_true")
    args = parser.parse_args()
    allowed = calendar()
    refs = ny.references(list(CASES),cfg)
    out = cfg["research_data_root"]/"discovery_foreign_clock_pilot_v1"
    require(not out.exists() and not out.is_symlink() and out.resolve()==out.absolute()
            and not out.resolve().is_relative_to(ny.ROOT), "Existing or unsafe destination")
    require(shutil.disk_usage(out.parent).free>=1_000_000_000,"Need 1 GB free")
    for d in CASES:
        a,b,ls,te,shift = plan(d,allowed)
        print(d,"UTC",a,b,"API",a+shift,b+shift,"shared minutes",int((te-ls).total_seconds()/60))
    print("Offline plan verified")
    if not args.acquire_pilot:
        return
    import MetaTrader5 as api
    require(api.initialize(),"MT5 unavailable")
    try:
        out.mkdir(exist_ok=False)
        for d in CASES:
            a,b,ls,te,shift = plan(d,allowed)
            meta = refs[d][1]
            print("Checking",d,flush=True)
            source(api,meta)
            x = api.copy_ticks_range(ny.SYMBOL,a+shift,b+shift-timedelta(seconds=1),api.COPY_TICKS_ALL)
            validate(d,allowed,x)
            source(api,meta)
            bars = api.copy_rates_range(ny.SYMBOL,api.TIMEFRAME_M1,a+shift,b+shift-timedelta(minutes=2))
            require(bars is not None,"M1 unavailable")
            report = validate(d,allowed,x,bars)
            record = dict(session=d,calendar=ny.CAL,base=HEAD,api=api.__version__,
                source_ref=meta["raw_sha256"],server=meta["source"]["broker_server"],
                symbol=ny.SYMBOL,offset_h=ny.offset(d),utc_start=a.isoformat(),
                utc_end_exclusive=b.isoformat(),final_second_verified=False,
                tick_to=(b+shift-timedelta(seconds=1)).isoformat(),
                m1_to=(b+shift-timedelta(minutes=2)).isoformat(),
                api_start=(a+shift).isoformat(),summary=report)
            for name,arr in (("ticks",x),("m1",bars)):
                file = out/(d+"_"+name+".npy")
                with file.open("xb") as f:
                    np.save(f,arr,allow_pickle=False)
                record[name+"_sha256"] = ny.digest(file)
            with (out/(d+".json")).open("x",encoding="utf-8") as f:
                json.dump(record,f,indent=2)
            for row in report:
                print(row,flush=True)
            require(not any(r["ohlc_miss"] for r in report),"Review OHLC before proceeding")
    finally:
        api.shutdown()


if __name__=="__main__":
    main()