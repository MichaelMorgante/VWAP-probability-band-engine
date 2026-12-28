"""Earlier NY geometry and seasonal inputs. Offline exploratory use only."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import numpy as np
import pandas as pd

from scripts import ny_history as h, ny_admission as admission
from scripts.build_adaptive_seasonality import daily_midpoint, daily_bid
from src.adaptive_clock import SessionClock, PreviousQuoteGrid
from src.adaptive_geometry import StructuralState, LocalState
from src.adaptive_replay import native_bars, native_quotes
from src.adaptive_seasonality import COLUMNS, load_seasonal_profiles

REGISTER = "d5599b399a2930e569fa628cfcbdc9f3eb072056567f078af9d436a9a59162a2"
check = h.check
digest = h.ny.digest
ordinary = h.p.ordinary


def inputs():
    check(__debug__ and h.ROOT.is_absolute() and h.ROOT.resolve() == h.ROOT
          and not h.ROOT.is_relative_to(h.ny.ROOT)
          and h.ny.git("branch", "--show-current") == h.ny.BRANCH, "Check environment")
    path = ordinary(h.ROOT/"review114_register.csv")
    check(digest(path) == REGISTER, "Register changed")
    reg = pd.read_csv(path).set_index("session", verify_integrity=True)
    plan, bars, _ = h.freeze(h.p.RESEARCH_CONFIG)
    f = ordinary(h.ROOT/"plan.json")
    check(digest(f) == admission.KEY and f.read_bytes() == h.p.encode(plan), "Plan changed")
    days = sorted(reg.index[reg.disposition.eq("candidate")])
    check(days == sorted(set(plan["dates"])-set(admission.HOLD)) and len(days) == 740
          and all(d[:4] in {"2022","2023","2024"} for d in days), "Admission changed")
    files = [Path(__file__), *(h.ny.ROOT/(p+".py") for p in (
        "src/adaptive_clock","src/adaptive_geometry","src/adaptive_replay",
        "src/adaptive_seasonality","scripts/build_adaptive_seasonality",
        "scripts/ny_admission","scripts/ny_history"))]
    source = {f.name:hashlib.sha256(f.read_text(encoding="utf8").encode()).hexdigest()
              for f in files}
    key = hashlib.sha256(h.p.encode(dict(register=REGISTER, plan=admission.KEY,
        source=source, pandas=pd.__version__, numpy=np.__version__))).hexdigest()
    folder = h.ROOT.parent/"geometry_exploratory_v1"/key
    check(folder.resolve() == folder, "Redirected output")
    folder.mkdir(parents=True, exist_ok=True)
    return days, bars, folder


def replay(d, block, ms, bid, ask):
    clock = SessionClock(date.fromisoformat(d))
    start = clock.context_ms
    idx = pd.date_range(pd.Timestamp(start, unit="ms", tz="UTC"), periods=449, freq="min")
    frame = pd.DataFrame(block, index=idx, columns=h.p.BARS)
    bars = iter(native_bars(frame))
    solid = StructuralState(clock)
    grids = [PreviousQuoteGrid(clock, age_limit_s=a) for a in (5, 2)]
    states = [LocalState(clock) for _ in grids]
    stream = iter(native_quotes(ms, bid, ask))
    q = next(stream, None)
    local, structural = [], []
    # Batch replay still feeds every raw event through both canonical segment clocks.
    for j in range(449*12+1):
        t = start+j*5000
        while q is not None and q.timestamp_ms <= t:
            for grid in grids:
                grid.observe(q)
            q = next(stream, None)
        a, b = [s.update(g.publish(t)) for s,g in zip(states, grids)]
        local.append((t, a.segment, a.midpoint, a.centre, a.width, a.quote_sequence,
                      b.segment, b.centre, b.width))
        if j and j%12 == 0:
            s = solid.update(next(bars), as_of_ms=t)
            structural.append((t, s.close, s.reference, s.width, s.anchor_reset))
    L = pd.DataFrame(local, columns=["time","seg","mid","centre","width","seq",
                                     "seg2","centre2","width2"], dtype=float)
    S = pd.DataFrame(structural, columns=["time","close","reference","width","reset"], dtype=float)
    check(np.array_equal(S.time, L.time.iloc[12::12]) and S.reset.sum()==1
          and S.reset.iloc[90]==1 and np.array_equal(S.close, block[:,3]), "M1 alignment")
    cut = L.time.to_numpy(np.int64)
    pos = np.searchsorted(ms, cut, side="right")-1
    check(np.array_equal(pos, L.seq.fillna(-1).to_numpy(int)), "Tie or cutoff drift")
    ok = (pos>=0) & (cut-ms[pos]<=5000)
    check(np.array_equal(ok, L.mid.notna()) and
          np.array_equal(L.mid[ok], (bid[pos[ok]]+ask[pos[ok]])/2), "Midpoint mismatch")
    # Diagnostic for the completed minute only. No altered feed enters the state.
    edges = np.searchsorted(ms, start+60000*np.arange(450))
    n = np.diff(edges)
    excess = n-block[:,4].astype(int)
    check((n>0).all() and (excess>=0).all(), "Unexpected count deficit")
    # Retrospective envelope only. Each minute can lose at most its count excess.
    # Inspect every eligible trailing quote, subject to the separate minute budgets.
    mid = (bid+ask)/2
    bound = np.zeros(len(cut))
    fragile = np.zeros(len(cut),bool)
    first = np.searchsorted(ms, cut-5000)
    bucket = (ms-start)//60000
    budget = np.r_[excess,0]
    for j in np.flatnonzero(ok & (budget[bucket[pos]]>0)):
        r = pos[j]
        left = first[j]
        while r>=left:
            m = bucket[r]
            bottom = max(left,edges[m])
            limit = max(bottom,r-budget[m])
            bound[j] = max(bound[j],float(np.max(np.abs(mid[limit:r+1]-mid[pos[j]]))))
            if r-bottom+1>budget[m]:
                break
            r = bottom-1
        else:
            fragile[j] = True
    # Conditional on the same validity and segment starts. Reverse triangle
    # inequality for the weighted residual norm gives a width envelope.
    g = states[0]
    centre_err = np.zeros(len(cut))
    width_err = np.full(len(cut),np.nan)
    seg = L.seg.to_numpy()
    ready_c = L.centre.notna().to_numpy()
    seed = []
    for j in np.flatnonzero(ok):
        if not j or not ok[j-1] or seg[j]!=seg[j-1]:
            centre_err[j] = bound[j]
            seed = []
            continue
        centre_err[j] = (1-g.gain)*centre_err[j-1]+g.gain*bound[j]
        if ready_c[j-1]:
            r2 = (bound[j]+centre_err[j-1])**2
            if len(seed)<g.seed_n:
                seed.append(r2)
                if len(seed)==g.seed_n:
                    v = sum(seed)/g.seed_n
            else:
                v = g.rho*v+(1-g.rho)*r2
            if len(seed)==g.seed_n:
                width_err[j] = np.sqrt(v)
    L["mid_bound"],L["fragile"] = bound,fragile
    L["centre_bound"],L["width_bound"] = centre_err,width_err
    check(L.width_bound[L.width.notna()].notna().all(), "Envelope alignment")
    S["extra"] = excess
    S["native"] = block[:,4]
    moments = np.r_[daily_midpoint(ms,mid,start,1), daily_midpoint(ms,mid,start,5),
                    daily_bid(frame,clock)]
    return S, L, moments


def summary(d,S,L):
    ready = L.centre.notna() & L.width.gt(0)
    strict = L.centre2.notna() & L.width2.gt(0)
    window = ready.rolling(61).sum().eq(61) & L.seg.eq(L.seg.shift(60))
    both = ready & strict
    z = (L.mid-L.centre)/L.width
    z2 = (L.mid-L.centre2)/L.width2
    gap = (z-z2).abs()
    rows = []
    # Completed minutes 1..120 and 121..385 are disjoint. Decisions use 120..384.
    for label,lo,hi in (("warmup",1,121),("trading",121,386),("tail",386,450)):
        m = S.iloc[lo-1:hi-1]
        ix = np.arange(lo,hi)*12
        grid = np.arange((lo-1)*12+1,(hi-1)*12+1)
        rows.append(dict(session=d,period=label,minutes=len(m),native=int(m.native.sum()),
            excess=int(m.extra.sum()),affected=int((m.extra>0).sum()),
            possible=int((L.mid_bound.iloc[grid]>0).sum()),stale_possible=int(L.fragile.iloc[grid].sum()),
            max_possible=L.mid_bound.iloc[grid].max(),ready5=int(ready.iloc[grid].sum()),
            ready2=int(strict.iloc[grid].sum()),paired=int(both.iloc[grid].sum()),
            shift_sum=gap.iloc[grid].sum(),shift_max=gap.iloc[grid].max(),
            end_ready=int(ready.iloc[ix].sum())))
    ix = np.arange(120,385)*12
    v = ready.to_numpy()[ix]
    chosen = L.iloc[ix[v]]
    relative = (chosen.centre_bound+chosen.width_bound)/chosen.width
    return rows, dict(session=d,structural=len(ix),local=int(v.sum()),
        open_bound=relative.get(1440,np.nan),peak_bound=relative.max(),
        typical_bound=relative.median(),max_width_bound=chosen.width_bound.max(),
        max_centre_bound=chosen.centre_bound.max(),
        strict=int(strict.iloc[ix].sum()),history=int(window.iloc[ix].sum()),
        open_ready=int(v[0]),first_ready_min=int(np.argmax(v)) if v.any() else -1,
        first_grid_s=int(np.argmax(ready.to_numpy())*5) if ready.any() else -1,
        resets=int((L.seg.diff().iloc[1:1441]>0).sum())-int(L.seg.iloc[0]==0 and L.seg.iloc[1440]>0),
        both=int(both.iloc[ix].sum()),z_shift_sum=gap.iloc[ix].sum(),
        max_z_shift=gap.iloc[ix].max())


def build():
    days, bars, folder = inputs()
    daily, periods, moments, provenance = [], [], [], []
    for i,d in enumerate(days,1):
        home = h.ROOT/d
        meta = json.loads(ordinary(home/"manifest.json").read_bytes())
        ticks = ordinary(home/"ticks.npy")
        sha = digest(ticks)
        check(meta["plan"]==admission.KEY and meta["session"]==d and meta["result"]["passed"]
              and sha==meta["sha256"], f"Evidence drift {d}")
        out = folder/d
        if not out.exists():
            x = np.load(ticks,allow_pickle=False)
            ms = x["time_msc"].astype("int64")-h.clock(d)[2]*3600000
            S,L,v = replay(d,bars[d],ms,x["bid"],x["ask"])
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)/"geometry"
                stage.mkdir()
                data = stage/"states.npz"
                np.savez_compressed(data,S=S.iloc[:,:5].to_records(index=False),
                    L=L.iloc[:,:9].to_records(index=False),v=v,
                    audit_m1=S.iloc[:,5:].to_records(index=False),
                    audit_grid=L.iloc[:,9:].to_records(index=False))
                (stage/"meta.json").write_bytes(h.p.encode(dict(day=d,code=folder.name,
                    ticks=sha,states=digest(data))))
                stage.rename(out)
        info = json.loads(ordinary(out/"meta.json").read_bytes())
        data = ordinary(out/"states.npz")
        check(info==dict(day=d,code=folder.name,ticks=sha,states=digest(data)), f"Cache drift {d}")
        with np.load(data,allow_pickle=False) as f:
            S = pd.DataFrame(f["S"]).join(pd.DataFrame(f["audit_m1"]))
            L = pd.DataFrame(f["L"]).join(pd.DataFrame(f["audit_grid"]))
            v = f["v"]
        check(len(S)==449 and len(L)==5389 and len(v)==len(COLUMNS) and
              S.extra.sum()==meta["result"]["volume_abs"], f"Alignment {d}")
        a,b = summary(d,S,L)
        daily.append(b)
        periods.extend(a)
        moments.append(v)
        provenance.append(info)
        if i%25==0 or i==len(days):
            print(i,len(days),d,flush=True)
    return (pd.DataFrame(daily),pd.DataFrame(periods),
            pd.DataFrame(moments,index=days,columns=COLUMNS),folder,
            hashlib.sha256(h.p.encode(provenance)).hexdigest())


def earlier(moments):
    check(moments.index.is_unique and moments.index.is_monotonic_increasing and
          tuple(moments.columns)==COLUMNS, "Moment order")
    x = moments.to_numpy(float)
    check((np.isnan(x) | (np.isfinite(x) & (x>=0))).all(), "Invalid moment")
    issued, log = [], []
    for i,d in enumerate(moments.index):
        n = np.isfinite(x[:i]).sum(axis=0)
        valid = i>=20 and n.min()>0
        if valid:
            values = np.nanmean(x[:i],axis=0)
            valid = np.isfinite(values).all() and (values>0).all()
        if valid:
            issued.append([d,moments.index[i-1],i,*values])
        log.append([d,i,int(n.min()),int(n.max()),int(valid)])
    return (pd.DataFrame(issued,columns=["session","latest_training_session","training_sessions",*COLUMNS]),
            pd.DataFrame(log,columns=["session","prior_sessions","min_support","max_support","issued"]))


def release(moments,folder):
    frame,log = earlier(moments)
    check(len(frame)>0 and not log.issued.iloc[:20].any(), "Seasonal availability")
    path = folder/"earlier_seasonality.csv"
    body = frame.to_csv(index=False,lineterminator="\n").encode()
    if not path.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            f = Path(tmp)/path.name
            f.write_bytes(body)
            f.rename(path)
    check(ordinary(path).read_bytes()==body,"Release drift")
    profiles = load_seasonal_profiles(path)
    check(len(profiles)==len(frame), "Release count")
    for day,profile in profiles.items():
        i = moments.index.get_loc(day.isoformat())
        check(i>=20 and profile.training_sessions==i and
              profile.latest_training_session.isoformat()==moments.index[i-1], "Prefix drift")
        np.testing.assert_allclose((*profile.mid1,*profile.mid5,*profile.bid60),
            moments.iloc[:i].mean().to_numpy(),atol=1e-12,rtol=1e-12)
    return log,path
