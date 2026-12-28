"""Pack 114. Read-only historical inputs. No terminal or strategy access."""
import numpy as np
import pandas as pd
from scripts import ny_history as h

KEY = "90f714b432061c935f16403c22ce0ce0319df1733eed372a6fe09d4b2dc54207"
HOLD = {
    "2022-03-18": (47559, 138, 218, 12474, 12474),
    "2023-05-25": (104288, 167, 312, 576, 152),
}
EXPECTED = {2022: 247, 2023: 246, 2024: 249}


def counts(d, b):
    x = np.load(h.ROOT/d/"ticks.npy", mmap_mode="r", allow_pickle=False)
    lo = int(h.clock(d)[0].timestamp())*1000
    edges = np.searchsorted(x["time_msc"], lo+60000*np.arange(450))
    q = np.diff(edges)
    v = b[:, 4].astype(np.int64)
    h.check((v > 0).all() and np.array_equal(v, b[:, 4]), f"M1 volume {d}")
    diff = q-v

    def rolling(z):
        a = np.r_[0, z.cumsum()]
        return a[60:] - a[:-60]

    ratio = rolling(q)/rolling(v)
    k = int(ratio.argmax())
    start = 450+k
    return dict(native=int(v.sum()), compared=int(q.sum()), signed=int(diff.sum()),
                abs_check=int(abs(diff).sum()), count_check=int((diff != 0).sum()),
                ratio=q.sum()/v.sum(), peak60=float(ratio[k]), low60=float(ratio.min()),
                peak_start=f"{start//60:02d}:{start%60:02d}", excess60=int(rolling(diff)[k]),
                doubled_minutes=int((q >= 2*v).sum()))


def run(cfg):
    plan, bars, cal = h.freeze(cfg)
    file = h.p.ordinary(h.ROOT/"plan.json")
    h.check(h.ny.digest(file) == KEY and file.read_bytes() == h.p.encode(plan), "Plan drift")
    dates = sorted(plan["dates"])
    h.check({y: sum(d.startswith(str(y)) for d in dates) for y in EXPECTED} == EXPECTED,
            "Calendar changed")
    rows = []
    for n, d in enumerate(dates, 1):
        r = h.verify(h.ROOT/d, d, KEY, bars[d])
        z = counts(d, bars[d])
        h.check((r["volume_abs"], r["volume_miss"]) == (z["abs_check"], z["count_check"]),
                f"Count drift {d}")
        h.check(r["passed"] == (d not in HOLD), f"Unexpected outcome {d}")
        if d in HOLD:
            h.check((r["ticks"], r["ohlc_miss"], r["volume_miss"], r["volume_abs"],
                     z["signed"]) == HOLD[d], f"Quarantine changed {d}")
        rows.append(dict(**r, **z, year=int(d[:4]), pilot_checked=d in h.p.DATES,
                         disposition="candidate" if r["passed"] else "quarantine"))
        if n % 50 == 0:
            print(n, len(dates), flush=True)
    all_days = pd.DataFrame(rows)
    complete = cal.merge(all_days, on="session", how="left", validate="one_to_one")
    complete["disposition"] = complete.disposition.fillna(complete.state)
    h.check(len(complete) == len(cal) and complete.disposition.ne("planned").all()
            and set(all_days.loc[~all_days.passed, "session"]) == set(HOLD), "Register mismatch")
    good = all_days[all_days.passed]
    yearly = good.groupby("year").agg(
        dates=("session","size"), ticks=("ticks","sum"), native=("native","sum"),
        compared=("compared","sum"), volume_miss=("volume_miss","sum"),
        volume_abs=("volume_abs","sum"), gaps=("gaps_gt5","sum"),
        gap_days=("gaps_gt5",lambda x: int((x>0).sum())), worst_ms=("max_gap_ms","max"),
        spread_median_of_medians=("median_spread","median"), max_spread=("max_spread","max"),
        zero_spread=("zero_spread","sum"), ties=("ties","sum"),
        fresh=("fresh_5s","sum"), exit15=("exit15_5s","sum"), exit60=("exit60_5s","sum"),
        peak60=("peak60","max"), low60=("low60","min"))
    yearly["origins"] = 265*yearly.dates
    print(pd.crosstab(complete.session.str[:4], complete.disposition).to_string())
    print(yearly.T.to_string(float_format=lambda x: f"{x:.6f}"))
    cols = ["session","native","compared","signed","ratio","low60","peak60",
            "peak_start","excess60","doubled_minutes"]
    print("Quarantine and largest deviations among candidates")
    review = pd.concat([all_days[~all_days.passed], good.nlargest(5,"peak60"),
                        good.nsmallest(3,"low60"), good.nlargest(3,"volume_abs")])
    print(review.drop_duplicates("session")[cols].to_string(index=False))
    for name, frame in [("register", complete), ("yearly", yearly.reset_index()),
                        ("quarantine", all_days[~all_days.passed])]:
        dest = h.ROOT/f"review114_{name}.csv"
        body = frame.to_csv(index=False, lineterminator="\n").encode()
        if dest.exists():
            h.check(h.p.ordinary(dest).read_bytes() == body, f"Export drift {name}")
        else:
            h.put(dest, body)
        print(name, h.ny.digest(dest))
    print("Verified", len(dates), "candidates", len(good), "quarantine", len(HOLD))


if __name__ == "__main__":
    h.check(h.ny.git("branch", "--show-current") == h.ny.BRANCH and h.ROOT.is_absolute()
            and h.ROOT.resolve() == h.ROOT and not h.ROOT.is_relative_to(h.ny.ROOT), "Branch or path")
    run(h.p.RESEARCH_CONFIG)
