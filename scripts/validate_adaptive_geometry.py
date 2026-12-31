"""Focused parity against frozen source on two admitted historical sessions."""
import ast
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from src.adaptive_clock import BidBar, PreviousQuoteGrid, Quote, SessionClock, utc_ms
from src.adaptive_geometry import LOCAL_MODELS, LocalState, StructuralState
from src.adaptive_occupancy import ARCHIVE, LEVELS, load_occupancy_releases, occupancy_at
from src.config import CONFIG
from src.research_config import RESEARCH_CONFIG
from src.research_runner import run_historical_session

ROOT = Path(__file__).resolve().parents[1]
DATA = RESEARCH_CONFIG["validated_data_dir"]
PRIMARY_DATES = ("2025-07-09", "2025-10-31")
END = 23340
NY = "America/New_York"
ATOL = 1e-8
OUTPUT = ROOT / "artifacts/validation/adaptive_geometry_parity.csv"
M1_HASH = "95618e3e598378ee47d4e214f3f5dfdab1c8e3923452757575edc9abef7b1f86"


def frozen_functions(inventory, archive):
    # Extract only named function definitions; never execute notebook cells,
    # data loading statements, experiment loops, fitters or plotting code.
    path = ROOT / "notebooks/research/reference_geometry/adaptive_architecture_research.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    names = {"utc", "epoch_ms", "load_quotes", "sample_at", "continuous_runs",
             "grid_clock", "ghost_batch", "archived_shape", "local_publications"}
    source = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        if any(f"def {name}(" in code for name in names):
            source.extend(n for n in ast.parse(code).body
                          if isinstance(n, ast.FunctionDef) and n.name in names)
    # The notebook has no competing definitions of these selected functions.
    assert len(source) == len(names) and {n.name for n in source} == names
    env = dict(np=np, pd=pd, hashlib=hashlib, json=json, lfilter=lfilter,
               NY=NY, END=END, PRIMARY_DATES=PRIMARY_DATES,
               UTC_TICKS=DATA / "us100_cash_ticks_utc_2025", inventory=inventory,
               ARCHIVE=archive, QCOLS=[f"empirical_q_{p:g}" for p in LEVELS])
    exec(compile(ast.Module(body=source, type_ignores=[]), str(path), "exec"), env)
    return env


def main():
    inventory = pd.read_csv(
        ROOT/"artifacts/research_tables/high_frequency/historical_quote_coverage_2025.csv",
        dtype={"date": str})
    assert inventory.date.is_unique and inventory.date.str.startswith("2025-").all()
    inventory = inventory.loc[inventory.m1_complete.eq(True)].set_index("date")
    for d in PRIMARY_DATES:
        row = inventory.loc[d]
        assert row.occupied_valid_minutes == 390 and row.invalid == 0
        assert row.interior_bid_exact == row.interior_expected_minutes
    archive = pd.read_csv(ROOT/ARCHIVE, dtype={"refit_date":str,"latest_training_session":str})
    releases = load_occupancy_releases(ROOT/ARCHIVE)
    source = frozen_functions(inventory, archive)

    file = DATA/"us100_cash_m1_utc_2025/us100_cash_m1_utc_2025.csv"
    assert file.resolve() == file.absolute()
    with file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == M1_HASH
    m1 = pd.read_csv(file, usecols=["datetime","open","high","low","close","tick_volume"])
    m1["datetime"] = pd.to_datetime(m1.datetime, utc=True)
    m1 = m1.set_index("datetime", drop=False)
    assert len(m1) == 348815 and (m1.index.tz_convert(NY).year == 2025).all()
    checks = []

    def compare(d, name, model, limit, step, actual, expected, *, discrete=False):
        a, b = np.asarray(actual), np.asarray(expected)
        assert a.shape == b.shape, (d, name, model, a.shape, b.shape)
        if discrete:
            np.testing.assert_array_equal(a, b)
            finite = np.ones(a.shape, dtype=bool)
        else:
            np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
            np.testing.assert_allclose(a, b, atol=ATOL, rtol=0, equal_nan=True)
            finite = np.isfinite(a)
        assert finite.any(), (d, name, model, "no comparable values")
        checks.append(dict(session=d, check=name, model=model, age_limit_s=limit,
                           cadence_s=step, compared_values=a.size,
                           finite_values=int(finite.sum()),
                           max_abs_difference=float(np.max(np.abs(a[finite]-b[finite]))),
                           passed=True))

    for d in PRIMARY_DATES:
        clock = SessionClock(date.fromisoformat(d))
        start = pd.Timestamp(clock.context_ms, unit="ms", tz="UTC")
        anchor = pd.Timestamp(clock.anchor_ms, unit="ms", tz="UTC")
        end = start + pd.Timedelta(seconds=END)
        opens = pd.date_range(start, end-pd.Timedelta(minutes=1), freq="min")
        c = m1.loc[opens]
        for half in (15,30):
            config = dict(CONFIG, ewma_halflife=half)
            old = run_historical_session(c, config, anchor_utc=anchor)
            state = StructuralState(clock, half_life=half)
            rows = []
            pubs = []
            for r in c.itertuples(index=False):
                b = BidBar(utc_ms(r.datetime), r.open, r.high, r.low,
                           r.close, r.tick_volume)
                s = state.update(b, as_of_ms=b.completion_ms)
                rows.append([s.reference,s.width,*s.levels])
                pubs.append(s.publication_ms)
            expected = old[["reference","sigma","solid_3-","solid_2-","solid_1-",
                            "solid_1+","solid_2+","solid_3+"]].to_numpy(float)
            compare(d,"structural_state",state.model,0,60,rows,expected)
            compare(d,"structural_clock",state.model,0,60,pubs,
                    [utc_ms(t) for t in old.available_at_utc],discrete=True)

        # Exact admitted partition loader from the frozen research notebook.
        ms, bid, ask = source["load_quotes"](d)
        t = ms-clock.context_ms
        mid = (bid+ask)/2
        for limit in (5,2):
            for step in (5,3):
                expected_grid = source["grid_clock"](t,mid,limit,step,END*1000)
                grid = PreviousQuoteGrid(clock,age_limit_s=limit,step_s=step)
                states = {name:LocalState(clock,model=name) for name,params in
                          LOCAL_MODELS.items() if params[2]==step}
                publications = {name:[] for name in states}
                observed = []
                i = 0
                for cutoff in expected_grid[0]:
                    absolute = clock.context_ms+int(cutoff)
                    while i < len(t) and t[i] <= cutoff:
                        grid.observe(Quote(int(ms[i]),i,float(bid[i]),float(ask[i])))
                        i += 1
                    sample = grid.publish(absolute)
                    observed.append([sample.cutoff_ms-clock.context_ms,
                                     sample.quote.sequence if sample.quote else -1,
                                     sample.segment,int(sample.valid)])
                    for name,state in states.items():
                        publications[name].append(state.update(sample))
                compare(d,"local_clock_segment_validity","previous_quote",limit,step,
                        observed,np.column_stack([expected_grid[k] for k in (0,1,3,4)]),
                        discrete=True)
                for name, rows in publications.items():
                    mu,half,_ = LOCAL_MODELS[name]
                    expected = source["ghost_batch"](expected_grid,mu,half,step)
                    actual = np.asarray([[p.centre,p.width] for p in rows],float)
                    assert np.isfinite(expected[:,1]).any()
                    compare(d,"local_state",name,limit,step,actual,expected)
                    if name == "m60_H60_5s":
                        release_date, mult = source["archived_shape"](d)
                        assert release_date is not None
                        _, expected_levels, _ = source["local_publications"](
                            expected_grid,expected,mult)
                        levels = []
                        for p in rows:
                            o = occupancy_at(p,releases)
                            if p.ready:
                                assert o.release.effective.isoformat() == release_date
                                assert o.status == "empirical_descriptive"
                            levels.append(o.levels if o.levels is not None else (np.nan,)*6)
                        compare(d,"descriptive_levels",name,limit,step,
                                levels,expected_levels[:,2:])
    result = pd.DataFrame(checks)
    assert len(result)==36 and result.passed.all()
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(OUTPUT,index=False)
    print(result.to_string(index=False))
    print(f"PASS: {len(result)} comparisons; max absolute error "
          f"{result.max_abs_difference.max():.3g}")
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()