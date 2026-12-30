"""In-memory M15 teaching example. No archive, calibration files or feed."""
from datetime import date
from functools import lru_cache
from math import sin
from types import MappingProxyType

import numpy as np

from src.adaptive_clock import SessionClock
from src.adaptive_m15_view import record_issue, release_key
from src.adaptive_path_release import PathRelease
from src.adaptive_terminal import issue_terminal
from src.adaptive_terminal_state import BidOriginFeatures, FineRelease


def _fixtures():
    day = date(2025, 7, 9)
    effective, trained = date(2025, 7, 1), date(2025, 6, 30)
    clock = SessionClock(day)
    # Invented monotone paths, small early moves, then linear.
    end = np.linspace(-4., 4., 81)
    x = np.column_stack((.02*end, .08*end, end))
    events = np.zeros((len(end), 4, 8))
    for k, distance in enumerate((.5, 1., 2., 3.)):
        e = events[:, k]
        e[:, 0:2] = 1
        e[:, 3] = np.nan
        for i, value in enumerate(end):
            if abs(value) <= distance:
                continue
            e[i, 1] = 2 if value > 0 else 0
            e[i, 2] = 1 if value > 0 else 2
            e[i, 3] = 300+600*(distance/abs(value)-.08)/.92
            e[i, 7 if value > 0 else 6] = 1
    path = PathRelease(effective, trained, 1, "synthetic", x, events,
                       source_archive="synthetic", fit_identity="synthetic")
    fine = FineRelease(effective, trained, len(end), 1, "synthetic", "synthetic",
                       6., "Fine direct", 0., (0.,)*3, (0.,)*3, (-10.,)*3, (10.,)*3, 1.)
    return day, path, fine


@lru_cache(maxsize=1)
def _example():
    day, path, fine = _fixtures()
    clock = SessionClock(day)
    rows = []
    for i in range(17):
        origin = BidOriginFeatures(
            day, clock.at(10, i), 5, 1000+2*i+8*sin(i/2), 6., 13.+3*sin(i/3),
            14., 196., 15., i != 7, i not in (3, 7, 12), None)
        rows.extend(record_issue(issue_terminal(origin, (path,), (fine,))))
    releases = MappingProxyType({release_key(r): r for r in (path, fine)})
    return day, tuple(rows), releases


def demo_view(minute):
    """Return only the selected synthetic prefix, including expired records."""
    if type(minute) is not int or not 0 <= minute <= 16:
        raise ValueError("Choose a synthetic minute from 10:00 through 10:16 NY")
    day, rows, releases = _example()
    return day, SessionClock(day).at(10, minute), rows[:2*(minute+1)], releases


def synthetic_session(folder, reopen=False, *, launch="10:00", show_saved=False, output=None):
    """Yield warmup progress, then one verified publication at each display cut."""
    from pathlib import Path
    from scripts.adaptive_display import ArchiveRefresh
    from scripts.adaptive_playback import advance_archive, ny_start, reconcile_prefix
    from scripts.adaptive_publication import ArchiveDisplay
    from src.adaptive_calibration import SessionCalibration
    from src.adaptive_clock import BidBar
    from src.adaptive_journal import JournalSession
    from src.adaptive_m15_view import M15Record, read_short
    from src.adaptive_seasonality import SeasonalProfile

    day, path, fine = _fixtures()
    c = SessionClock(day)
    profile = SeasonalProfile(day, date(2025, 7, 8), 100, "synthetic",
                              (1.,)*26, (1.,)*26, (1.,)*20)
    cal = SessionCalibration(
        session=day, profile=profile, status="synthetic", contact_scale=None,
        occupancy=(), economic_shapes=(), held_shapes=(), har=(), fine=(fine,),
        common_path=(path,), reach=(), reach_marginals=(), midpoint=(),
        midpoint_atoms=(), completed_laws=(), raw_competing=(), scheduled_midpoint=(),
        scheduled_bid=(), held_ghost=(), held_structural=(), empirical_archive_sha256="synthetic")
    releases = MappingProxyType({release_key(r): r for r in (fine, path)})
    start = c.context_ms
    ms = range(start, c.at(10, 16)+6000, 1000)
    bid = [round(1000+8*sin(k/71)+4*sin(k/19)+.002*k, 2) for k in range(len(ms))]
    ask = [x+.1 for x in bid]
    bars = []
    for i in range(0, len(ms)-59, 60):
        x = bid[i:i+60]
        bars.append(BidBar(ms[i], x[0], max(x), min(x), x[-1], 60))
    folder = Path(folder)
    db = folder/"synthetic.sqlite"
    if db.exists() != reopen:
        raise ValueError("Use a fresh temporary session or explicitly reopen its journal")
    starts = {s: c.at(*map(int, s.split(":")))
              for s in ("09:25", "09:30", "09:38", "10:00", "10:12")}
    if launch != "auto" and launch not in starts:
        raise ValueError("Unsupported synthetic start")
    requested = starts["10:00"] if launch == "auto" else starts[launch]
    from hashlib import sha256
    signature = sha256(repr((profile, fine, path)).encode()+path.endpoints.tobytes()+path.events.tobytes())
    guard = ArchiveRefresh()
    with JournalSession(db, cal, symbol="US100.cash", source_id="synthetic-clock-v2:"+signature.hexdigest(),
                        model_id="synthetic-desk-v1") as j:
        if reopen:
            tail = reconcile_prefix(j, ms, bid, ask, bars)
            if launch == "auto":
                # Keep the original reconstruction boundary, even between minutes.
                if (tail is None or type(tail.synthetic_before_ms) is not int
                        or tail.synthetic_before_ms not in starts.values()):
                    raise ValueError("Cannot verify the saved synthetic launch clock")
                requested = tail.synthetic_before_ms
        first = ny_start(c, requested, j.watermark)
        if first > c.at(10, 16)+5000:
            raise ValueError("Journal outside synthetic support")
        display = ArchiveDisplay(j, output if output is not None else folder)

        def advance(cut):
            advance_archive(j, ms, bid, ask, bars, cut, synthetic_before_ms=requested)

        for minute in range(5, 170, 5):
            cut = start+minute*60000
            if cut >= first:
                break
            if cut > j.watermark:
                advance(cut)
                yield minute
        for minute in range(47):
            for offset in range(0, 60000 if minute < 46 else 10000, 5000):
                cut = c.at(9, 30)+minute*60000+offset
                if cut < first or (cut == j.watermark and not show_saved):
                    continue
                if cut > j.watermark:
                    advance(cut)
                display.publish(history_minutes=None)
                v, f = display.read_pair()
                guard.read(v)
                rows = tuple(M15Record(**r) for r in v["m15_issuances"])
                if (v["candidate_id"] is not None or v["calibration_status"] != "synthetic"
                        or read_short(v, rows) != j.short_bid_issuances
                        or rows != j.m15_issuances or v["journal_digest"] != j.last_digest
                        or f[:6] != ["P7OV3", "A", "US100.cash", str(day),
                                     str(j.last_id), str(cut)] or int(f[6]) != v["generated_utc_ms"]):
                    raise ValueError("Synthetic display generation mismatch")
                if set(v.get("synthetic_origins", {})) != {str(r.origin_ms) for r in rows}:
                    raise ValueError("Missing synthetic forecast origin labels")
                completed = tuple(b for b in bars if b.completion_ms <= cut)
                yield v, f, rows, releases, completed

def desk_session(root, launch="auto", *, rebuild=False):
    """Own one synthetic writer. Select a new journal only after its first verified pair."""
    from contextlib import closing
    from pathlib import Path
    import sqlite3
    from tempfile import TemporaryDirectory
    from uuid import uuid4
    from src.adaptive_snapshot import write_atomic_text

    home = Path(root)/"synthetic-ny-v2"
    home.mkdir(parents=True, exist_ok=True)
    marker = home/"current.txt"
    lock = home/"writer.sqlite"
    if home.is_symlink() or marker.is_symlink() or lock.is_symlink():
        raise ValueError("Unexpected synthetic runtime link")
    with closing(sqlite3.connect(lock, timeout=0)) as owner:
        try:
            owner.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("Cannot lock the demo. Check for another running notebook.") from exc
        resume = marker.exists() and not rebuild
        if not rebuild and not resume and any(home.glob("*/synthetic.sqlite")):
            raise ValueError("No current journal selected. Use Rebuild session to start a separate run.")
        token = marker.read_text(encoding="ascii") if resume else uuid4().hex
        if len(token) != 32 or any(ch not in "0123456789abcdef" for ch in token):
            raise ValueError("Invalid synthetic journal selection")
        folder = home/token
        db = folder/"synthetic.sqlite"
        if resume:
            if folder.is_symlink() or db.is_symlink() or not db.is_file() or db.stat().st_size == 0:
                raise ValueError("Saved journal missing or invalid. Original selection preserved.")
            yield "RECOVERING"
        else:
            yield "REBUILDING" if rebuild else "PREPARING"
            folder.mkdir()
        with TemporaryDirectory() as output, closing(synthetic_session(
                folder, reopen=resume, launch=launch, show_saved=True, output=output)) as stream:
            published = False
            try:
                for item in stream:
                    if isinstance(item, int):
                        yield item
                        continue
                    if not published:
                        if not resume:
                            write_atomic_text(marker, token)
                        published = True
                    yield item
            finally:
                stream.close()
                # Keep every selected journal. Remove only our own incomplete new attempt.
                if not resume and not published and not marker.is_symlink() and (
                        not marker.exists() or marker.read_text(encoding="ascii") != token):
                    for suffix in ("-wal", "-shm", ""):
                        Path(str(db)+suffix).unlink(missing_ok=True)
                    folder.rmdir()


def synthetic_packet(publication):
    v, fields, _, _, bars = publication
    if (v["journal_model_id"] != "synthetic-desk-v1" or v["candidate_id"] is not None
            or v["calibration_status"] != "synthetic" or v["session"] != "2025-07-09"
            or fields[:4] != ["P7OV3", "A", "US100.cash", v["session"]]
            or fields[4:7] != [str(v[k]) for k in ("sequence", "watermark_ms", "generated_utc_ms")]
            or fields[7:10] != ["0"]*3 or fields[11] != "archive"
            or not bars or fields[-1] != "END"
            or (len(fields)-46) % 8 or len(fields) < 46
            or any(b.completion_ms > v["watermark_ms"] for b in bars)
            or bars[-1].completion_ms != int(fields[14])):
        raise ValueError("Synthetic source or cutoff mismatch")
    from scripts.adaptive_publication import check_archive_ghost
    from src.adaptive_snapshot import activity_fields
    from src.adaptive_overlay import number
    clock = SessionClock(date(2025, 7, 9))
    cut = v["watermark_ms"]
    active = cut-cut%60000
    opening = clock.at(9, 30)
    count = (active-clock.context_ms)//60000
    solid = v["structural"]
    if (v["mode"] != "archive_replay" or v["symbol"] != "US100.cash"
            or not opening <= cut <= clock.at(10, 16)+5000 or cut%5000
            or not count+1 <= v["sequence"] <= 121+(cut-opening)//5000
            or len(bars) != count or any(
                b.open_ms != clock.context_ms+i*60000 or b.tick_volume != 60
                for i, b in enumerate(bars))
            or fields[12] != "1" or not v["structural_ready"] or solid is None
            or solid["publication_ms"] != active or fields[14] != str(active)
            or fields[16:23] != [number(x) for x in (solid["centre"], *solid["levels"])]
            or fields[45:-1:8] != [str(x) for x in range(opening, active, 60000)]):
        raise ValueError("Inconsistent synthetic session clock, bars or structure")
    check_archive_ghost(v, fields)
    if v["ghost_ready"] and fields[44] != "GAUSS":
        raise ValueError("Unexpected synthetic ghost method")
    panel = ",".join(activity_fields(v))
    key = "#".join(["SYN2", v["journal_digest"], *fields[4:7]])
    series = ";".join(f"{b.open_ms//1000},{b.open:.2f},{b.high:.2f},{b.low:.2f},{b.close:.2f},60"
                      for b in bars)
    return key, key+"#"+"|".join(fields)+"#"+series+"#"+panel


class PreviewLink:
    """One local synthetic preview in a dedicated, already isolated terminal."""
    def __init__(self, directory):
        from pathlib import Path
        p = Path(directory)
        if (not p.is_absolute() or not p.is_dir() or p.resolve() != p
                or p.name.lower() != "files" or p.parent.name.lower() != "mql5"
                or str(p).startswith(("//", chr(92)*2))):
            raise ValueError("Select the isolated local MQL5/Files directory")
        self.frame = p/"VWAP_SYN2.frame"
        self.ack = p/"VWAP_SYN2.ack"
        if self.ack.exists() or self.ack.is_symlink() or self.frame.is_symlink():
            raise FileExistsError("Remove old isolated preview files after stopping the old session")
        self.frame.touch(exist_ok=False)
        self.key = None
        self.generated = None

    def publish(self, publication):
        from src.adaptive_snapshot import write_atomic_text
        key, packet = synthetic_packet(publication)
        if self.frame.is_symlink() or self.ack.is_symlink():
            raise ValueError("Unexpected preview link")
        if len(packet.encode("ascii")) > 262144:
            raise ValueError("Oversized preview")
        write_atomic_text(self.frame, packet)
        self.key = key
        self.expected = packet.encode("ascii")
        self.generated = publication[0]["generated_utc_ms"]

    def status(self):
        import time
        try:
            if self.ack.is_symlink() or self.ack.stat().st_size > 256:
                return "chart unverified"
            key, stamp = self.ack.read_text(encoding="ascii").strip().rsplit("#", 1)
            now = time.time()
            if (key == self.key and self.generated is not None
                    and -2 <= now-self.generated/1000 <= 15 and stamp.isdecimal()
                    and int(stamp) >= self.generated//1000 and -2 <= now-int(stamp) <= 3):
                if (self.frame.is_symlink() or not self.frame.is_file()
                        or self.frame.stat().st_size != len(self.expected)
                        or self.frame.read_bytes() != self.expected):
                    return "chart frame missing or changed"
                return "chart batch acknowledged"
        except (OSError, ValueError):
            pass
        return "chart absent, stale or different batch"

    def close(self):
        self.frame.unlink(missing_ok=True)
        self.ack.unlink(missing_ok=True)
