"""Local NY session storage. No terminal, research directory or Git required."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.adaptive_runtime import LEGACY_FEED, dataset_feed, feed_key
from scripts import strategy_simulation as sim, ny_history as ny, ny_admission
from src.research_data_diagnostics import ftmo_us100_utc_from_raw

PROJECT = sim.LOCAL.parents[1]
M1 = sim.LOCAL / "US100.cash" / "NY" / "M1"
INFO = dict(symbol="US100.cash", server=LEGACY_FEED[1], order="native", bars="bid_M1_open")
RAW = "FTMO_NY_broker_ms"
COLS = ["open_ms", *sim.BARS]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def require_historical_clock(company, server):
    """The raw acquisition adapter only implements the established FTMO NY clock."""
    import re
    flags = re.ASCII | re.IGNORECASE
    if not (isinstance(company, str) and len(company) <= 96
            and re.fullmatch(r"FTMO +Global +Markets(?:,? +(?:Ltd\.?|Limited))?", company, flags)
            and isinstance(server, str) and len(server) <= 96
            and re.fullmatch(r"FTMO[0-9]*(?:[-_. ]+[A-Za-z0-9]+)*", server, flags)):
        raise ValueError("Historical clock unsupported for this source. Use compatible UTC paired CSVs.")
    return company, server


def settings():
    base = os.getenv("LOCALAPPDATA") or os.getenv("XDG_CONFIG_HOME") or Path.home()/".config"
    return Path(base)/"VWAP-probability-band-engine"/"history.json"


def saved():
    try:
        value = json.loads(settings().read_text("utf8"))["ticks"]
        return value if isinstance(value, str) else ""
    except (OSError, KeyError, TypeError, ValueError):
        return ""


def directory(value):
    p = Path(str(value).strip().strip('"')).expanduser()
    require(p.is_absolute() and p.is_dir() and p.resolve() == p and p.parent != p,
            "Choose an existing folder using its full path. If moved, select it again and save.")
    return p


def external(value):
    p = directory(value)
    require(not p.is_relative_to(PROJECT), "Choose tick storage outside this repository.")
    return p


def save(value):
    p = external(value)
    f = settings()
    require(f.is_absolute() and not f.resolve().is_relative_to(PROJECT), "Check user settings location.")
    f.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=f.parent, delete=False) as tmp:
        tmp.write(json.dumps(dict(ticks=str(p))).encode())
    try:
        os.replace(tmp.name, f)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return p


def publish(path, data):
    """Atomic create without replacement, including on concurrent runs."""
    require(path.resolve() == path, "Redirected output folder")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        require(sim.regular(path).read_bytes() == data, f"Conflict at {path}. Existing file retained.")
    except OSError as exc:
        raise ValueError("Choose storage supporting hard links, e.g. NTFS. No overwrite attempted.") from exc
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def grid(day):
    return sim.clock_for(day).context_ms + np.arange(449, dtype=np.int64)*60000


def bars_ok(day, frame):
    require(list(frame) == COLS and frame.open_ms.dtype.kind == "i"
            and np.array_equal(frame.open_ms, grid(day))
            and all(t.kind in "iuf" for t in frame.dtypes), f"{day} needs 449 native M1 opens")
    a = frame[sim.BARS].to_numpy(float)
    o, h, low, c, v = a.T
    require(np.isfinite(a).all() and (low > 0).all() and (low <= np.minimum(o, c)).all()
            and (h >= np.maximum(o, c)).all() and (v > 0).all() and (v == np.floor(v)).all(),
            f"{day} invalid bid candle or tick volume")
    return frame


def mfile(day, feed=LEGACY_FEED):
    sim.clock_for(day)
    folder = M1 if feed == LEGACY_FEED else M1/"sources"/feed_key(feed)
    return folder/(day+".parquet")


def value_hash(bars):
    return sha256(bars[COLS].to_numpy(dtype="<f8").tobytes()).hexdigest()


def encode(day, bars, source, feed=LEGACY_FEED):
    table = pa.Table.from_pandas(bars_ok(day, bars), preserve_index=False)
    meta = dict(INFO, broker_company=feed[0], server=feed[1], session=day, clock="UTC_ms", source=source, values=value_hash(bars))
    buf = BytesIO()
    pq.write_table(table.replace_schema_metadata({b"history": json.dumps(meta).encode()}), buf)
    return buf.getvalue()


def read_m1(day, feed=LEGACY_FEED):
    table = pq.ParquetFile(sim.regular(mfile(day, feed))).read()
    meta = json.loads((table.schema.metadata or {}).get(b"history", b"{}"))
    if feed == LEGACY_FEED:
        meta.setdefault("broker_company", LEGACY_FEED[0])
    expected = dict(INFO, broker_company=feed[0], server=feed[1], session=day, clock="UTC_ms")
    require(all(meta.get(k) == v for k, v in expected.items()), f"{day} check M1 metadata")
    frame = bars_ok(day, table.to_pandas())
    require(meta.get("values") == value_hash(frame), f"{day} local M1 content changed")
    return frame, meta["source"]


def read_json(path):
    data = json.loads(sim.regular(path).read_text("utf-8-sig"))
    require(isinstance(data, dict), f"Invalid {path.name}")
    return data


class Archive:
    def __init__(self, folder):
        self.root = external(folder)
        self.plan = None
        self.feed = LEGACY_FEED
        plan = self.root/"plan.json"
        if plan.exists():
            body = sim.regular(plan).read_bytes()
            require(sha256(body).hexdigest() == ny_admission.KEY, "Unrecognised archive plan.")
            data = json.loads(body)
            require(data["symbol"] == INFO["symbol"], "Wrong instrument")
            self.plan = data["dates"]
            self.clock = RAW
        else:
            require((self.root/"dataset.json").is_file(),
                    "Select the folder containing plan.json or dataset.json. Use an empty folder only for a new download.")
            meta = read_json(self.root/"dataset.json")
            self.feed = dataset_feed(meta)
            require(all(meta.get(k) == v for k, v in INFO.items() if k != "server")
                    and meta.get("clock") in (RAW, "UTC_ms"), "Check symbol, server, native order and clock.")
            self.clock = meta["clock"]
            if self.clock == RAW:
                require_historical_clock(*self.feed)
            self.metadata = meta

    def verify_folder(self):
        if self.plan is None:
            require(read_json(self.root/"dataset.json") == self.metadata,
                    "Dataset source changed. Reload the selected folder.")

    def candle(self, day):
        return mfile(day, self.feed)

    def tick(self, day):
        sim.clock_for(day)
        return self.root/day/("ticks.npy" if self.clock == RAW else "ticks.csv")

    def ticks(self, day, source):
        self.verify_folder()
        f = sim.regular(self.tick(day))
        if self.clock == "UTC_ms":
            return pd.read_csv(f, float_precision="round_trip", skip_blank_lines=False)
        body = f.read_bytes()
        if self.plan is not None:
            spec = self.plan[day]
            meta = read_json(f.parent/"manifest.json")
            require(spec["validated_m1"] == source and spec["offset"] == ny.clock(day)[2]
                    and meta.get("plan") == ny_admission.KEY and meta.get("session") == day
                    and meta.get("sha256") == sha256(body).hexdigest()
                    and meta["result"]["passed"] is True, f"{day} archive hash, M1 source or manifest mismatch")
        return native_ticks(day, np.load(BytesIO(body), allow_pickle=False))

    def load(self, day):
        try:
            frame, source = read_m1(day, self.feed)
            return sim.validate(day, frame, self.ticks(day, source))
        except Exception as exc:
            raise ValueError(f"{day} | check M1 and ticks | {exc}") from exc

    def days(self):
        return [d for d in sim.DAYS if self.candle(d).is_file() and self.tick(d).is_file()]


def native_ticks(day, x):
    sim.clock_for(day)
    lo, hi, shift = ny.clock(day)
    require(isinstance(x, np.ndarray) and x.ndim == 1 and len(x) and x.dtype.names == ny.ny.FIELDS
            and x["time_msc"].dtype.kind in "iu" and x["time"].dtype.kind in "iu"
            and all(x[k].dtype.kind == "f" for k in ("bid", "ask")), "Expected original MT5 tick array")
    ms = x["time_msc"]
    require((ms >= int(lo.timestamp())*1000).all() and (ms < int(hi.timestamp())*1000).all()
            and (ms[1:] >= ms[:-1]).all() and np.array_equal(ms//1000, x["time"]),
            f"{day} invalid broker clock or native sequence")
    utc = ms.astype(np.int64) - shift*3600000
    require(grid(day)[0] == int(lo.timestamp())*1000 - shift*3600000, "Clock disagreement")
    return pd.DataFrame(dict(time_msc=utc, bid=x["bid"], ask=x["ask"]))


def annual(folder, year, days):
    name = "us100_cash_m1_utc_"+year
    folder = directory(folder)
    paths = [p for p in (folder/name/(name+".csv"), folder/(name+".csv")) if p.is_file()]
    require(len(paths) == 1, f"Select validated or the folder containing exactly one {name}.csv")
    body = sim.regular(paths[0]).read_bytes()
    # Select by UTC date before converting any price fields. NY windows stay within the UTC day.
    frame = pd.read_csv(BytesIO(body), usecols=["datetime", *sim.BARS], dtype=str)
    frame = frame.loc[frame.datetime.str[:10].isin(days)].copy()
    dt = pd.to_datetime(frame.pop("datetime"), format="ISO8601", utc=True, errors="raise")
    require(dt.dt.strftime("%Y-%m-%d").isin(days).all()
            and dt.eq(dt.dt.floor("min")).all(), "Check validated UTC M1 timestamps")
    frame["open_ms"] = dt.astype("datetime64[ns, UTC]").astype("int64")//1000000
    groups = {key: part for key, part in frame.groupby(dt.dt.strftime("%Y-%m-%d"), sort=False)}
    return groups, sha256(body).hexdigest()


def import_m1(folder, days, progress=lambda *args: None, archive=None):
    require(bool(days) and set(days) <= set(sim.DAYS), "Select supported NY dates")
    require(archive is None or archive.feed == LEGACY_FEED,
            "Annual CSVs have legacy provenance. Use Download missing for this server.")
    cache, issues = {}, {}
    for i, d in enumerate(days, 1):
        progress(i, len(days), d)
        y = d[:4]
        if y not in cache:
            cache[y] = annual(folder, y, [k for k in days if k[:4] == y])
        groups, source = cache[y]
        try:
            if archive and archive.plan is not None:
                require(source == archive.plan[d]["validated_m1"], "Validated M1 hash differs from archive")
            if mfile(d).exists():
                require(read_m1(d)[1] == source, "Existing M1 is from another source. Retained.")
                continue
            require(d in groups, "No M1 observations for selected date")
            frame = groups[d]
            start = grid(d)[0]
            part = frame.loc[frame.open_ms.between(start, start+448*60000), COLS].reset_index(drop=True)
            for k in sim.BARS:
                part[k] = part[k].astype(float)
            bars_ok(d, part)
            if archive and archive.tick(d).is_file():
                sim.validate(d, part, archive.ticks(d, source))
            publish(mfile(d), encode(d, part, source))
        except Exception as exc:
            issues[d] = str(exc)
    return issues
