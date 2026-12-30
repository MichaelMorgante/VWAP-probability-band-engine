"""Committed display files. Caller admits the source and owns the journal."""
import json
from pathlib import Path
from tempfile import mkdtemp

from scripts.adaptive_display import replay_header
from src.adaptive_overlay import archive_steps, invalidate_overlay
from src.adaptive_snapshot import snapshot, write_atomic_text, write_snapshot


def read_shadow_pair(state, overlay, *, session, model_id, candidate_id,
                     policy, offset_minutes, now_ms):
    """Read only an already authorised local publication. Never connect or fit."""
    from src.adaptive_clock import SessionClock
    from src.adaptive_m15_view import read_m15_snapshot, read_short
    from src.adaptive_overlay import publication_digest
    from src.adaptive_snapshot import activity_fields
    from scripts.adaptive_display import archive_m15_rows, issue_sources

    state, overlay = Path(state), Path(overlay)
    if (state.is_symlink() or overlay.is_symlink() or not overlay.is_file()
            or not 0 < overlay.stat().st_size <= 196608):
        raise ValueError("Missing or redirected publication")
    before = state.stat()
    frame = overlay.read_bytes()
    v, rows, asof = read_m15_snapshot(state, model_id=model_id,
                                      candidate_id=candidate_id, now_ms=now_ms)
    if (v["mode"] != "provisional_shadow" or v["session"] != session.isoformat()
            or v.get("publication_sha256") != publication_digest(v, frame.decode("ascii"))):
        raise ValueError("Mismatched provisional publication")
    clock = SessionClock(session)
    cut, made = v["watermark_ms"], v["generated_utc_ms"]
    if (type(now_ms) is not int or not clock.at(9,30) <= cut <= made <= now_ms < clock.at(14,0)
            or not v["quote_ready"] or not 0 <= cut-v["quote_timestamp_ms"] <= policy.freshness_ms
            or v["publication_delay_ms"] != policy.delay_ms
            or v["transport_freshness_ms"] != policy.freshness_ms
            or not policy.delay_ms <= made-cut <= now_ms-cut <= policy.delay_ms+policy.freshness_ms
            or v["operational_latency_ms"] != made-cut or v["broker_offset_minutes"] != offset_minutes):
        raise ValueError("Stale or incompatible provisional display")
    tag, digest, opening, freshness, panel, core = frame.decode("ascii").split("#")
    f = core.split("|")
    expected = [v["symbol"],v["session"],str(v["sequence"]),str(cut),str(made),
                str(offset_minutes),str(made-cut),str(policy.delay_ms),str(v["age_limit_s"]*1000),
                candidate_id,str(int(v["structural_ready"])),str(int(v["ghost_ready"]))]
    if (tag != "P9S1" or digest != v["journal_digest"] or opening != str(clock.at(9,30))
            or freshness != str(policy.freshness_ms) or panel != ",".join(activity_fields(v))
            or len(f)<46 or (len(f)-46)%8 or f[-1]!="END" or f[1]!="S"
            or f[0] != ("P7OV3" if v["structural_ready"] else "P7OV1")
            or f[2:14] != expected):
        raise ValueError("Inconsistent provisional frame")
    check_archive_ghost(v,f)
    if archive_m15_rows(v,session) != rows:
        raise ValueError("Inconsistent terminal release")
    read_short(v,rows)
    issue_sources(v)
    after = state.stat()
    if (overlay.read_bytes() != frame or not before.st_ino == after.st_ino
            or before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size):
        raise ValueError("Publication changed during read")
    return v, rows, asof


def shadow_chart_status(overlay, v, now_ms):
    """Best-effort receipt for a pair already validated by read_shadow_pair."""
    from src.adaptive_overlay import publication_digest
    missing = "MT5 | current batch unconfirmed"
    if overlay is None or v.get("mode") != "provisional_shadow":
        return missing
    frame = Path(overlay)
    ack = frame.with_name("VWAP_P9S1.ack")
    try:
        if (ack.is_symlink() or frame.is_symlink() or not ack.is_file()
                or not frame.is_file() or not 0 < ack.stat().st_size <= 256
                or not 0 < frame.stat().st_size <= 196608):
            return missing
        text = ack.read_bytes()
        key, stamp = text.decode("ascii").rsplit("#", 1)
        expected = "#".join(["P9ACK1", v["session"], v["candidate_id"], v["journal_digest"],
                             str(v["sequence"]), str(v["watermark_ms"]), str(v["generated_utc_ms"])])
        made = v["generated_utc_ms"]
        if (key != expected or not stamp.isdecimal() or len(stamp) != 10
                or not made//1000 <= int(stamp) <= now_ms//1000
                or not 0 <= now_ms-int(stamp)*1000 <= 3000
                or not 0 <= now_ms-made <= 5000
                or now_ms-v["watermark_ms"] > v["publication_delay_ms"]+v["transport_freshness_ms"]):
            return missing
        if (publication_digest(v,frame.read_bytes().decode("ascii")) != v["publication_sha256"]
                or ack.read_bytes() != text):
            return missing
        return "MT5 | indicator acknowledged batch "+str(v["sequence"])
    except (OSError, ValueError, TypeError, KeyError):
        return missing


class ArchiveDisplay:
    def __init__(self, journal, output):
        identity = json.loads(journal.identity)
        if (journal.failed or identity["symbol"] != "US100.cash"
                or journal.engine.clock.session.year != 2025
                or identity["candidate_id"] is not None):
            raise ValueError("Expected an offline US100 archive journal")
        self.journal = journal
        self.folder = Path(mkdtemp(prefix="display-", dir=output))
        self.state = self.folder/"state.json"
        self.frame = self.folder/"adaptive_overlay.frame"
        self._last = None

    def publish(self, *, history_minutes=30, london_open=None):
        j = self.journal
        key = (j.last_id, j.last_digest, history_minutes, london_open)
        if j.failed:
            invalidate_overlay(self.frame)
            raise RuntimeError("Failed journal. Reopen committed history.")
        if history_minutes is not None and (type(history_minutes) is not int or not 0 <= history_minutes <= 30):
            raise ValueError("Use None for the NY session or 0 to 30 minutes")
        if self._last == key:
            self.read_pair()
            return False
        self._last = None
        try:
            v = snapshot(j)
            replay_header(v)
            payload = archive_steps(j, v, history_minutes=history_minutes,
                                    london_open=london_open)
            self._expected = json.dumps(v, sort_keys=True, allow_nan=False)
            write_snapshot(self.state, v)
            write_atomic_text(self.frame, payload)
        except Exception:
            invalidate_overlay(self.frame)
            raise
        self._payload = payload
        self._last = key
        return True

    def read_pair(self):
        """Return only a matching current pair, including this journal digest."""
        j = self.journal
        if (j.failed or self._last is None
                or self._last[:2] != (j.last_id, j.last_digest)):
            raise ValueError("No current committed display")
        v = json.loads(self.state.read_text(encoding="utf-8"))
        if json.dumps(v, sort_keys=True, allow_nan=False) != self._expected:
            raise ValueError("Snapshot differs from committed display")
        expected = self._payload
        raw = self.frame.read_text(encoding="ascii")
        if raw != expected:
            raise ValueError("Display frame and snapshot differ")
        fields = raw.split("|")
        check_archive_ghost(v, fields)
        return v, fields


def check_archive_ghost(v, fields):
    """Check the wire snapshot against the committed descriptive layer."""
    from datetime import date
    from math import isfinite
    from src.adaptive_occupancy import MODEL

    ghost = v["ghost"]
    if ghost is None:
        if (v["ghost_ready"] or fields[13] != "0" or fields[15] != "0"
                or fields[23:29] != ["NA"]*6 or fields[44] != "N/A"):
            raise ValueError("Residual ghost fields on unavailable layer")
        return
    t = v["watermark_ms"]
    q = v["quote_timestamp_ms"]
    at = ghost["publication_ms"]
    if (not v["ghost_ready"] or not v["quote_ready"] or v["session_complete"]
            or q is None or not 0 <= t-q <= v["age_limit_s"]*1000
            or at % 5000 or not 0 <= t-at < 5000
            or fields[13] != "1" or fields[15] != str(at)
            or ghost["model"] != MODEL or ghost["native_price"] != "midpoint"
            or ghost["target"] != "descriptive_occupancy"):
        raise ValueError("Invalid archive ghost timing or source")
    release = ghost["release_date"]
    if ghost["status"] == "raw_gaussian_fallback" and release is None:
        shape = "GAUSS"
    elif (ghost["status"] == "empirical_descriptive" and release is not None
          and date.fromisoformat(release) <= date.fromisoformat(v["session"])):
        shape = "EMP"
    else:
        raise ValueError("Unrecognised or future occupancy release")
    levels = ghost["levels"]
    if (fields[44] != shape or len(levels) != 6
            or not all(isfinite(x) and x > 0 for x in levels)
            or fields[23:29] != [format(x, ".10f") for x in levels]):
        raise ValueError("Ghost levels or method differ from snapshot")
