"""Offline calendar first. Historical observations require explicit opt-in."""
import argparse
from pathlib import Path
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
            ny.git("rev-parse", "HEAD") == "9c58029ff4bae62158940981bd7f808d4cb6732a", "Revision mismatch")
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
    return tuple(days[20:])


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
    return inspect_rows(d,x,bars,a,b,shift,[("Tokyo",a,te),("London",ls,b-timedelta(minutes=1))])


def inspect_rows(d,x,bars,a,b,shift,windows):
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
    for label,u,v in windows:
        l,r = [(int(w.timestamp())-start)//60 for w in (u,v)]
        z = true[edges[l]:edges[r]]
        gaps = np.diff(np.r_[int(u.timestamp())*1000,z,int(v.timestamp())*1000])
        results.append(dict(session=d,window=label,minutes=r-l,quotes=len(z),
            ties=int((np.diff(z)==0).sum()),gaps_gt5=int((gaps>5000).sum()),
            max_gap_ms=int(gaps.max()),ohlc_miss=int(mismatch[l:r].sum()),
            volume_miss=int((n[l:r]!=vol[l:r]).sum()),zero_volume=int((vol[l:r]==0).sum())))
    return results


HOLIDAYS = {"2025-04-18", "2025-04-21", "2025-05-05", "2025-05-26"}


def london_plan(d, allowed):
    require(d in allowed and d not in HOLIDAYS and d not in CASES, "Outside new requests")
    day = date.fromisoformat(d)
    require(day.year == 2025 and day.weekday()<5, "Date guard")
    def local(h,m):
        t = datetime(day.year,day.month,day.day,h,m,tzinfo=LON)
        u = t.astimezone(UTC)
        require(t.utcoffset()==t.replace(fold=1).utcoffset() and
                u.astimezone(LON)==t, "Ambiguous local clock")
        return u
    a,b = local(6,0),local(11,30)
    shift = timedelta(hours=ny.offset(d))
    require(b-a==timedelta(minutes=330) and b<=ny.utc(d,"07:30"),"Window")
    expected = 9 if "2025-03-09"<=d<"2025-03-30" else 8
    require((a+shift).hour==expected and (a+shift).minute==0,"Historical offset")
    for u in (a,b-timedelta(seconds=1)):
        require(u.date()==(u+shift).date()==u.astimezone(ny.NY).date()==day and
                2+int(bool(u.astimezone(ny.NY).dst()))==ny.offset(d), "Clock spill")
    return a,b,shift


def london_day(d,allowed,refs,folder,api=None):
    a,b,shift = london_plan(d,allowed)
    m = refs[d][1]
    last = b+shift-timedelta(seconds=1)
    bar_end = b+shift-timedelta(minutes=2)
    windows = [("London",a,b-timedelta(minutes=1))]
    def read_or_request(kind,x=None):
        file = folder/(d+"_"+kind+".npy")
        info = file.with_suffix(".json")
        require(all(not f.is_symlink() and f.resolve()==f.absolute() for f in (file,info)),
                "Unsafe checkpoint")
        require(file.exists()==info.exists(),"Partial checkpoint "+d+" "+kind)
        end = last if kind=="ticks" else bar_end
        spec = dict(session=d,kind=kind,calendar=ny.CAL,folds=ny.FOLD,
                    server=m["source"]["broker_server"],symbol=ny.SYMBOL,
                    utc_start=a.isoformat(),utc_end_exclusive=b.isoformat(),
                    api_from=(a+shift).isoformat(),api_to=end.isoformat(),
                    offset_h=ny.offset(d),source_ref=m["raw_sha256"],
                    final_second_verified=False)
        if file.exists():
            meta=json.loads(info.read_text(encoding="utf-8"))
            require(meta["spec"]==spec and meta["sha256"]==ny.digest(file),"Checkpoint drift")
            data=np.load(file,allow_pickle=False)
        else:
            if api is None:
                return None
            source(api,m)
            if kind=="ticks":
                data=api.copy_ticks_range(ny.SYMBOL,a+shift,last,api.COPY_TICKS_ALL)
            else:
                data=api.copy_rates_range(ny.SYMBOL,api.TIMEFRAME_M1,a+shift,bar_end)
            require(data is not None and len(data)>0,"No source response")
            if kind=="ticks":
                inspect_rows(d,data,None,a,b,shift,windows)
            else:
                inspect_rows(d,x,data,a,b,shift,windows)
            with file.open("xb") as stream:
                np.save(stream,data,allow_pickle=False)
            with info.open("x",encoding="utf-8") as stream:
                json.dump(dict(spec=spec,sha256=ny.digest(file),api=api.__version__,
                               script=ny.digest(Path(__file__))),stream,indent=2)
        return data
    ticks=read_or_request("ticks")
    if ticks is None:
        require(not any((folder/(d+"_m1."+ext)).exists() for ext in ("npy","json")),
                "Orphaned bars")
        return None
    inspect_rows(d,ticks,None,a,b,shift,windows)
    bars=read_or_request("m1",ticks)
    if bars is None:
        return None
    row=inspect_rows(d,ticks,bars,a,b,shift,windows)[0]
    require(row["minutes"]==329 and row["ohlc_miss"]==0,"Bid disagreement "+d)
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--acquire-london",action="store_true")
    args=parser.parse_args()
    scored=calendar()
    require(len(scored)==91 and set(scored)&HOLIDAYS=={"2025-04-21","2025-05-05"}
            and set(CASES)<=set(scored),"Calendar drift")
    allowed=tuple(d for d in scored if d not in HOLIDAYS and d not in CASES)
    require(len(allowed)==86,"Unexpected plan")
    folder=cfg["research_data_root"]/"discovery_london_v1"
    require(not folder.is_symlink() and folder.resolve()==folder.absolute()
            and not folder.resolve().is_relative_to(ny.ROOT),"Unsafe folder")
    refs=ny.references(allowed,cfg)
    pending=[]
    ready={}
    clocks={}
    for d in allowed:
        a,b,shift=london_plan(d,allowed)
        key=(a.hour,(a+shift).hour)
        clocks[key]=clocks.get(key,0)+1
        row=london_day(d,allowed,refs,folder)
        if row is None:
            pending.append(d)
        else:
            ready[d]=row
    require(clocks=={(6,8):3,(6,9):12,(5,8):71},"Window count")
    print("Scored 91 | holidays 2 | prior pilots 3 | new scope 86")
    print("UTC and API starts",clocks,"verified",len(ready),"pending",len(pending))
    if pending:
        require(shutil.disk_usage(folder.parent).free>=2_000_000_000,"Need 2 GB free")
        if not args.acquire_london:
            print("Offline plan passed")
            return
        import MetaTrader5 as api
        folder.mkdir(exist_ok=True)
        require(api.initialize(),"MT5 unavailable")
        try:
            for i,d in enumerate(pending,1):
                print("London",i,len(pending),d,flush=True)
                ready[d]=london_day(d,allowed,refs,folder,api)
        finally:
            api.shutdown()
    require(len(ready)==86 and all(ready.values()),"Incomplete")
    rows=[ready[d] for d in allowed]
    print({k:sum(r[k] for r in rows) for k in
           ("minutes","quotes","ties","gaps_gt5","ohlc_miss","volume_miss","zero_volume")})
    print("Gap dates",sum(r["gaps_gt5"]>0 for r in rows),
          "max ms",max(r["max_gap_ms"] for r in rows))
    path=folder/"agreement.csv"
    require(not path.is_symlink() and path.resolve()==path.absolute(),"Unsafe report")
    import io
    f=io.StringIO()
    w=ny.csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    payload=f.getvalue().encode()
    if path.exists():
        require(path.read_bytes()==payload,"Report changed")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("Verified new dates",len(rows),ny.digest(path))


if __name__=="__main__":
    main()