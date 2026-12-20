"""Extract deterministic earlier-only seasonal clocks from admitted 2025 data."""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.adaptive_clock import SessionClock
from src.adaptive_seasonality import COLUMNS, PROFILE_ARCHIVE, load_seasonal_profiles
from src.research_config import RESEARCH_CONFIG

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(RESEARCH_CONFIG["validated_data_dir"])
NY = "America/New_York"
M1_HASH = "95618e3e598378ee47d4e214f3f5dfdab1c8e3923452757575edc9abef7b1f86"
INITIAL = ROOT/"artifacts/research_tables/conditional_volatility/initial_seasonal_variance_profile.csv"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def admitted_inventory():
    f = pd.read_csv(ROOT/"artifacts/research_tables/high_frequency/historical_quote_coverage_2025.csv",
                    dtype={"date":str})
    assert f.date.is_unique and f.date.str.startswith("2025-").all()
    f = f.loc[f.m1_complete.eq(True)].set_index("date").sort_index()
    complete = f.occupied_valid_minutes.eq(390)&f.invalid.eq(0)&f.interior_bid_exact.eq(f.interior_expected_minutes)
    assert len(f)==246 and set(f.index[~complete])=={"2025-03-21","2025-12-17"}
    f = f.loc[complete]
    assert len(f)==244 and int(f.rows.sum())==23769384 and f.index[60]=="2025-04-03"
    return f


def load_m1():
    file = DATA/"us100_cash_m1_utc_2025/us100_cash_m1_utc_2025.csv"
    assert file.resolve()==file.absolute() and digest(file)==M1_HASH
    m1 = pd.read_csv(file,usecols=["datetime","open","high","low","close","tick_volume"],float_precision="round_trip")
    m1["datetime"] = pd.to_datetime(m1.datetime,utc=True)
    m1 = m1.set_index("datetime")
    assert len(m1)==348815 and m1.index.is_unique and m1.index.is_monotonic_increasing
    assert (m1.index.tz_convert(NY).year==2025).all()
    return m1


def load_quotes(d, inventory):
    assert d in inventory.index and d.startswith("2025-")
    folder = DATA/"us100_cash_ticks_utc_2025"
    file, manifest = folder/f"{d}.parquet", folder/f"{d}.json"
    assert all(p.is_file() and p.resolve()==p.absolute() for p in (file,manifest))
    meta=json.loads(manifest.read_text(encoding="utf-8"))
    start,end=(pd.Timestamp(f"{d} {t}",tz=NY).tz_convert("UTC") for t in ("07:30","14:00"))
    offset=3 if start.tz_convert(NY).dst().total_seconds() else 2
    assert (meta["date"],meta["symbol"],meta["source"]["broker_server"])==(d,"US100.cash","FTMO-Server")
    assert (meta["utc_start"],meta["utc_end_exclusive"],meta["offset_h"])==(str(start),str(end),offset)
    assert meta["utc_sha256"]==inventory.at[d,"utc_sha256"]==digest(file)
    assert meta["raw_sha256"]==inventory.at[d,"raw_sha256"]
    q=pd.read_parquet(file,columns=["datetime_utc","time_msc","sequence","bid","ask","valid_quote"])
    assert len(q)==meta["rows"]==inventory.at[d,"rows"] and q.valid_quote.eq(True).all()
    assert np.array_equal(q.sequence.to_numpy(),np.arange(len(q)))
    ms=pd.DatetimeIndex(q.datetime_utc).as_unit("ms").asi8
    assert np.array_equal(ms,q.time_msc.to_numpy(np.int64)-offset*3600000)
    b,a=q.bid.to_numpy(float),q.ask.to_numpy(float)
    assert (np.diff(ms)>=0).all() and ((ms>=start.value//1000000)&(ms<end.value//1000000)).all()
    assert np.isfinite(b).all() and np.isfinite(a).all() and (b>0).all() and (a>=b).all()
    return ms,b,a


def daily_midpoint(ms, mid, start, step):
    t=np.arange(start,start+23340000+1,step*1000,dtype=np.int64)
    ix=np.searchsorted(ms,t,side="right")-1
    safe=np.maximum(ix,0)
    valid=(ix>=0)&(t-ms[safe]<=5000)
    seg=np.cumsum(np.r_[False,np.diff(ms)>5000])[safe]
    p=mid[safe]
    r=np.r_[np.nan,np.where(valid[1:]&valid[:-1]&(seg[1:]==seg[:-1]),np.diff(p),np.nan)]
    bucket=np.maximum(0,(np.arange(len(r))*step-1)//900)
    good=np.isfinite(r)
    sums=np.bincount(bucket[good],weights=r[good]**2,minlength=26)
    n=np.bincount(bucket[good],minlength=26)
    return np.divide(sums,n,out=np.full(26,np.nan),where=n>0)


def daily_bid(m1, clock):
    start=pd.Timestamp(clock.anchor_ms,unit="ms",tz="UTC")
    ix=pd.date_range(start,periods=300,freq="min")
    p=m1.loc[ix,"close"]
    assert p.index.equals(ix)
    return p.diff().pow(2).groupby(np.arange(len(p))//15).mean().to_numpy(float)


def main():
    inv,m1=admitted_inventory(),load_m1()
    history,rows=[],[]
    for k,d in enumerate(inv.index):
        clock=SessionClock(date.fromisoformat(d))
        if k>=20:
            # Exactly equal-session daily means, before adding today's data.
            values=np.nanmean(np.stack(history),axis=0)
            assert np.isfinite(values).all() and (values>0).all()
            rows.append([d,inv.index[k-1],k,*values])
        if k==len(inv)-1:
            break  # no later admitted profile needs this session
        ms,b,a=load_quotes(d,inv)
        mid=(b+a)/2
        history.append(np.r_[daily_midpoint(ms,mid,clock.context_ms,1),
                             daily_midpoint(ms,mid,clock.context_ms,5),daily_bid(m1,clock)])
        if (k+1)%40==0 or k+1==len(inv)-1:
            print(f"Seasonal moments: {k+1}/{len(inv)}",flush=True)
    frame=pd.DataFrame(rows,columns=["session","latest_training_session","training_sessions",*COLUMNS])
    assert len(frame)==224
    initial=pd.read_csv(INITIAL,float_precision="round_trip").sort_values(["resolution_s","bucket"])
    expected=initial.expected_increment_variance.to_numpy()
    actual=frame.loc[frame.session.eq("2025-04-03"),list(COLUMNS[:52])].to_numpy()[0]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
    output=ROOT/PROFILE_ARCHIVE
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    frame.to_csv(tmp,index=False)
    assert len(load_seasonal_profiles(tmp))==224
    tmp.replace(output)
    print("PASS: 224 earlier-only seasonal clocks; initial 52 bucket values reproduced")
    print(PROFILE_ARCHIVE)


if __name__=="__main__":
    main()