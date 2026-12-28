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
    when = stamp(v["generated_utc_ms"]).isoformat(timespec="milliseconds")
    return (
        f"ARCHIVE REPLAY | {v['symbol']} | {day} NY | batch {v['sequence']}"
        + (" | session closed" if t == end else ""),
        f"As of UTC {clock(t)} | NY {clock(t, NY)} | UK {clock(t, UK)}",
        "Broker clock unavailable (no verified offset in snapshot)",
        f"Last quote UTC {quote} | limit {limit*1000} ms",
        f"M1 bid {solid} | 5s midpoint {ghost} | publication times NY",
        f"Snapshot written UTC {when}",
        method,
    )