"""Bounded execution validation with independent session/support records."""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pandas as pd

from scripts.run_adaptive_archive import ROOT, model_id, archive_inputs
from scripts.strategy_probe import report
from scripts.strategy_reference import reconcile
from src.adaptive_clock import SessionClock
from src.adaptive_prospective import MANIFEST, file_sha
from src.adaptive_replay import native_quotes
from src.strategy_execution import Rules


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(days, directory=None):
    if not __debug__ or len(days)!=2 or days[0]>=days[1] or any(
            type(d) is not date or d.year!=2025 for d in days):
        raise ValueError("Two ordered admitted 2025 sessions required")
    root = Path(directory or Path.home()/"vwap-research-local"/"control-validation")
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(model=model_id(), manifest=file_sha(ROOT/MANIFEST),
        scripts={n:file_sha(ROOT/"scripts"/(n+".py")) for n in
                 ("strategy_reference","strategy_probe","strategy_support",
                  "run_adaptive_archive","build_adaptive_seasonality")})
    output = {key:[] for key in ("checks","accounts","profile")}
    for day in days:
        clock = SessionClock(day)
        c, ms, bid, ask, bars, source = archive_inputs(day)
        quotes = tuple(native_quotes(ms,bid,ask))
        for age in (5,2):
            r = Rules(clock.at(9,30),clock.at(9,42),cap=1000*age)
            cfg = dict(**identity, source=source, day=str(day), age=age,
                       start=r.start, close=r.close, hold=r.hold, batch=17123)
            key = digest(cfg)
            path = root/(key+".json")
            if not path.exists():
                start = perf_counter()
                rows, books, geo, laws, counts = reconcile(c,quotes,bars,r,batch=17123)
                accounts = [dict(session=str(day), age=age, scenario=k[0],
                            policy=k[1], **report(b)) for k,b in books.items()]
                profile = dict(session=str(day),age=age,run_id=key,
                               seconds=perf_counter()-start, geometry=len(geo),
                               terminal=len(laws), **counts)
                obj = dict(config=cfg,checks=rows,accounts=accounts,profile=[profile])
                with NamedTemporaryFile("w",dir=root,delete=False,encoding="utf8") as f:
                    json.dump(dict(body=obj,checksum=digest(obj)),f,allow_nan=False)
                    tmp = Path(f.name)
                tmp.replace(path)
                print(day,age,"computed")
            else:
                print(day,age,"reused")
            saved = json.loads(path.read_text(encoding="utf8"))
            body = saved["body"]
            expected = {(t,k,s) for t in range(r.start,r.close-r.hold+1,60000)
                        for k in ("quote","stress") for s in ("LONG","SHORT")}
            actual = {(x["origin"],x["scenario"],x["side"]) for x in body["checks"]}
            if (digest(body)!=saved["checksum"] or body["config"]!=cfg
                    or len(body["checks"])!=32 or actual!=expected
                    or len(body["accounts"])!=6 or len(body["profile"])!=1
                    or body["profile"][0]["geometry"]!=156
                    or body["profile"][0]["run_id"]!=key):
                raise ValueError(f"Invalid checkpoint {key}")
            for name in output:
                output[name].extend(body[name])
    return {k:pd.DataFrame(v) for k,v in output.items()}