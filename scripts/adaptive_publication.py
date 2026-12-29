"""Single-writer offline display. Caller admits the source and owns the journal."""
import json
from pathlib import Path
from tempfile import mkdtemp

from scripts.adaptive_display import replay_header
from src.adaptive_overlay import archive_steps, invalidate_overlay
from src.adaptive_snapshot import snapshot, write_atomic_text, write_snapshot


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
