"""Read-only display strings for an already validated committed replay."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from src.adaptive_clock import NY, SessionClock

UK = ZoneInfo("Europe/London")


def replay_header(v):
    """The caller owns admission and snapshot validation. No asset reads."""
    if (v["mode"] != "archive_replay" or v["candidate_id"] is not None
            or v["feed_status"] != "admitted_archive_prefix"
            or v["symbol"] != "US100.cash"):
        raise ValueError("Expected the committed archive view")
    t = v["watermark_ms"]
    q = v["quote_timestamp_ms"]
    limit = v["age_limit_s"]

    def stamp(ms, zone=timezone.utc):
        if type(ms) is not int or ms <= 0:
            raise ValueError("Invalid millisecond timestamp")
        s, rem = divmod(ms, 1000)
        return datetime.fromtimestamp(s, zone).replace(microsecond=rem*1000)

    def clock(ms, zone=timezone.utc):
        return stamp(ms, zone).isoformat(timespec="milliseconds")[11:]

    day = stamp(t, NY).date()
    session = SessionClock(day)
    end = session.at(14, 0)
    if (day.year != 2025 or day.isoformat() != v["session"]
            or not session.context_ms <= t <= end
            or v["session_complete"] is not (t == end)
            or type(limit) is not int or limit not in (2, 5)):
        raise ValueError("Inconsistent replay clock")
    if q is not None and (type(q) is not int or not session.context_ms <= q <= t):
        raise ValueError("Quote outside the replay prefix")
    age = None if q is None else t-q
    fresh = age is not None and age <= limit*1000
    if v["quote_ready"] is not (fresh and t < end):
        raise ValueError("Inconsistent quote readiness")
    quote = ("missing" if q is None else
             f"{clock(q)} | age {age} ms | {'fresh' if fresh else 'stale'}")

    def layer(key, period, native):
        p = v[key]
        if v[key+"_ready"] is not (p is not None):
            raise ValueError("Inconsistent layer flag")
        if p is None:
            return "unavailable"
        at = p["publication_ms"]
        if (type(at) is not int or at % period or not 0 <= t-at < period
                or t == end or p["native_price"] != native
                or (key == "ghost" and not fresh)):
            raise ValueError("Inconsistent publication clock or price")
        return "ready " + clock(at, NY)

    solid = layer("structural", 60000, "bid")
    ghost = layer("ghost", 5000, "midpoint")
    g = v["ghost"]
    method = "Ghost occupancy unavailable"
    if g is not None:
        from datetime import date
        from src.adaptive_occupancy import MODEL

        if g.get("target") != "descriptive_occupancy" or g.get("model") != MODEL:
            raise ValueError("Unexpected ghost source")
        release = g["release_date"]
        if g["status"] == "raw_gaussian_fallback" and release is None:
            method = "Ghost occupancy | GAUSS | Gaussian fallback"
        elif (g["status"] == "empirical_descriptive" and isinstance(release, str)
              and date.fromisoformat(release) <= day):
            method = f"Ghost occupancy | EMP | effective {release}"
        else:
            raise ValueError("Inconsistent ghost release")
        method += " | descriptive only"
    if "m15_issuances" in v:
        summary = (m15_summary(archive_m15_rows(v, day), t),)
    else:
        summary = ()
    when = stamp(v["generated_utc_ms"]).isoformat(timespec="milliseconds")
    return (
        f"ARCHIVE REPLAY | {v['symbol']} | {day} NY | batch {v['sequence']}"
        + (" | session closed" if t == end else ""),
        f"As of UTC {clock(t)} | NY {clock(t, NY)} | UK {clock(t, UK)}",
        "Broker clock unavailable (no verified offset in snapshot)",
        f"Last quote UTC {quote} | limit {limit*1000} ms",
        f"M1 bid {solid} | 5s midpoint {ghost} | publication times NY",
        f"Snapshot written UTC {when}",
        *summary,
        method,
    )
def archive_m15_rows(v, session):
    """Validate both channels before filtering by route or expiry."""
    from dataclasses import replace
    from datetime import date
    from src.adaptive_m15_view import M15Record

    clock = SessionClock(session)
    rows = tuple(M15Record(**row) for row in v["m15_issuances"])
    pairs = {}
    prior = -1
    for row in rows:
        if (row.origin_ms < prior or row.origin_ms < clock.at(9, 30)
                or row.origin_ms > v["watermark_ms"] or row.expiry_ms > clock.at(14, 0)
                or (row.effective is not None and date.fromisoformat(row.effective) > session)):
            raise ValueError("M15 origin or release outside the archive prefix")
        prior = row.origin_ms
        pair = pairs.setdefault(prior, {})
        if row.channel in pair:
            raise ValueError("Duplicate M15 channel")
        pair[row.channel] = row
    for pair in pairs.values():
        if len(pair) != 2:
            raise ValueError("Missing M15 channel")
        standalone, path = pair["standalone"], pair["common_path"]
        if standalone.origin_bid != path.origin_bid:
            raise ValueError("Different bid prices at one M15 origin")
        if standalone.route == "Empirical fallback":
            if path.status != "ready" or standalone != replace(
                    path, channel="standalone", route="Empirical fallback"):
                raise ValueError("M15 fallback differs from the common-path law")
        elif standalone.route == "Fine direct":
            if standalone.status != "ready":
                raise ValueError("Fine direct was not ready")
        elif path.status == "ready" or standalone.release_id is not None:
            raise ValueError("Inconsistent unavailable M15 route")
    return rows


def m15_summary(rows, as_of):
    """Show active ready counts and earliest ready expiry per route."""
    from src.adaptive_m15_view import select_m15

    def describe(channel, label):
        active = select_m15(rows, as_of, channel=channel)
        ready = [r for r in active if r.status == "ready"]
        if not active:
            return label + " no active issues"
        if not ready:
            return f"{label} 0/{len(active)} ready"
        expiry = min(r.expiry_ms for r in ready)
        clock = datetime.fromtimestamp(expiry//1000, NY).strftime("%H:%M")
        return f"{label} {len(ready)}/{len(active)} ready, first expiry {clock} NY"

    return "M15 terminal | " + " | ".join((
        describe("standalone", "Standalone"), describe("common_path", "Common path")))


def issue_sources(v):
    """Validate one label per origin shared by the routes and short endpoints."""
    shadow = v["mode"] == "provisional_shadow"
    if shadow:
        key, other = "shadow_origins", "synthetic_origins"
        allowed = ("During run", "Reconstructed", "Unknown")
    else:
        key, other = "synthetic_origins", "shadow_origins"
        allowed = ("During replay", "Reconstructed")
        if key not in v and other not in v and v.get("calibration_status") != "synthetic":
            return {}
    labels = v.get(key)
    if (other in v or not isinstance(labels, dict)
            or set(labels) != {str(r["origin_ms"]) for r in v["m15_issuances"]}
            or any(label not in allowed for label in labels.values())):
        raise ValueError("Inconsistent terminal issue sources")
    return labels


class ArchiveRefresh:
    """One in-memory replay selection. Caller verifies assets and snapshot first."""

    def __init__(self):
        self._last = None

    def read(self, v):
        header = replay_header(v)
        self.check_prefix(v)
        return header

    def check_prefix(self, v):
        """Call after validating the snapshot and both short endpoints."""
        import json
        identity = (v["session"], v["symbol"], v["journal_model_id"],
                    v.get("mode"), v.get("candidate_id"))
        seq, t, digest = v["sequence"], v["watermark_ms"], v["journal_digest"]
        if (type(seq) is not int or seq < 0 or not isinstance(digest, str)
                or len(digest) != 64 or any(x not in "0123456789abcdef" for x in digest)):
            raise ValueError("Invalid replay batch or journal digest")
        rows = v["m15_issuances"]
        labels = issue_sources(v)
        frozen = tuple((json.dumps(r, sort_keys=True, allow_nan=False),
                        labels.get(str(r["origin_ms"]))) for r in rows)
        if self._last is not None:
            key, batch, prior, previous_digest, issued = self._last
            if identity != key or seq < batch or t < prior:
                raise ValueError("Replay changed or rewound. Reset to start a new replay.")
            if seq == batch and (digest != previous_digest or t != prior or frozen != issued):
                raise ValueError("Conflicting publication for the same replay batch")
            if seq > batch and digest == previous_digest:
                raise ValueError("Journal digest did not advance")
            if frozen[:len(issued)] != issued:
                raise ValueError("An earlier M15 issuance changed or disappeared")
            if any(r["origin_ms"] <= prior for r in rows[len(issued):]):
                raise ValueError("A new M15 issuance predates the last committed cutoff")
        self._last = identity, seq, t, digest, frozen