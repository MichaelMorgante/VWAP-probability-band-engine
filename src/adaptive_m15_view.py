"""Compact committed bid terminal issuance records and exact absolute-price projections."""
from dataclasses import dataclass
from datetime import date
from math import ceil, floor, isfinite
import json
from pathlib import Path

import numpy as np

from .adaptive_path_release import PathRelease
from .adaptive_terminal_state import FineRelease
from .dynamic_distribution import TwoPieceStudentT
from .price_probability import PriceDistribution

CHANNELS = ("standalone", "common_path")


def release_key(r):
    if isinstance(r, PathRelease):
        return "path:" + r.identity
    if isinstance(r, FineRelease):
        return f"fine:{r.fit_identity}:{r.model}:{r.effective.isoformat()}:{r.archive_sha256}"
    raise TypeError("Unsupported M15 release")


@dataclass(frozen=True)
class _BidRecord:
    origin_ms: int
    expiry_ms: int
    channel: str
    route: str
    status: str
    origin_bid: float
    location: float | None
    scale: float | None
    release_id: str | None
    effective: str | None
    trained_through: str | None

    @property
    def horizon_s(self):
        return (self.expiry_ms - self.origin_ms) // 1000

    def __post_init__(self):
        if (type(self.origin_ms) is not int or type(self.expiry_ms) is not int
                or self.origin_ms % 60000
                or self.expiry_ms - self.origin_ms not in self.allowed_durations
                or self.channel not in CHANNELS
                or not isfinite(self.origin_bid) or self.origin_bid <= 0):
            raise ValueError("Invalid native bid terminal origin")
        routes = (("Fine direct", "Empirical fallback", "Unavailable")
                  if self.channel == "standalone" else ("Common-path empirical",))
        if self.route not in routes or self.status not in (
                "ready", "release_unavailable", "state_unavailable"):
            raise ValueError("Invalid M15 route/readiness")
        if self.status == "ready":
            if (self.release_id is None or self.location != self.origin_bid
                    or self.scale is None or not isfinite(self.scale) or self.scale <= 0
                    or self.route == "Unavailable"):
                raise ValueError("Malformed ready M15 law")
        elif self.location is not None or self.scale is not None:
            raise ValueError("Unavailable law must not expose parameters")
        if self.release_id is None:
            if self.effective is not None or self.trained_through is not None:
                raise ValueError("Incomplete release provenance")
        else:
            if not date.fromisoformat(self.trained_through) < date.fromisoformat(self.effective):
                raise ValueError("Noncausal M15 provenance")


@dataclass(frozen=True)
class M15Record(_BidRecord):
    allowed_durations = (900000,)


@dataclass(frozen=True)
class ShortBidRecord(_BidRecord):
    allowed_durations = (60000, 300000)

    def __post_init__(self):
        super().__post_init__()
        if self.channel != "common_path" or (self.release_id is not None
                                             and not self.release_id.startswith("path:")):
            raise ValueError("Short bid laws require the common path")


def _compact(f, channel, kind):
    """Copy only scalar parameters from an already-issued immutable law."""
    r, law = f.release, f.law
    if f.ready != (law is not None):
        raise ValueError("Inconsistent issued law")
    return kind(
        int(f.origin.origin_ms), int(f.expiry_ms), channel, f.route, f.status,
        float(f.origin.native_bid),
        None if law is None else law.location,
        None if law is None else law.scale,
        None if r is None else release_key(r),
        None if r is None else r.effective.isoformat(),
        None if r is None else r.latest_training_session.isoformat())


def compact_m15(f, channel):
    return _compact(f, channel, M15Record)


def record_short(issue):
    if (issue.m1.horizon_s, issue.m5.horizon_s) != (60, 300):
        raise ValueError("Unexpected common-path endpoints")
    return tuple(_compact(f, "common_path", ShortBidRecord) for f in (issue.m1, issue.m5))


def read_short(snapshot, m15):
    """Check the short endpoints against each already verified common-path M15 origin."""
    if snapshot.get("short_bid_version") != 1:
        raise ValueError("Missing short bid release")
    rows = tuple(ShortBidRecord(**r) for r in snapshot["short_bid_issuances"])
    common = tuple(r for r in m15 if r.channel == "common_path")
    if len(rows) != 2*len(common):
        raise ValueError("Missing short bid origin")
    for i, base in enumerate(common):
        for j, seconds in enumerate((60, 300)):
            if rows[2*i+j] != ShortBidRecord(
                    base.origin_ms, base.origin_ms+1000*seconds, base.channel, base.route,
                    base.status, base.origin_bid, base.location, base.scale, base.release_id,
                    base.effective, base.trained_through):
                raise ValueError("Inconsistent common-path origin or release")
    return rows


def record_issue(issue):
    return (compact_m15(issue.standalone_m15, "standalone"),
            compact_m15(issue.path_m15, "common_path"))


def release_index(catalogue):
    rows = (*catalogue.common_path, *catalogue.fine)
    by_id = {release_key(r): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate M15 release identities")
    return by_id


def restore_law(record, releases, session):
    """Resolve the exact original release, never run the router or variance fit."""
    r = None
    if record.release_id is not None:
        r = releases.get(record.release_id)
        if (r is None or release_key(r) != record.release_id or r.effective.isoformat() != record.effective
                or r.latest_training_session.isoformat() != record.trained_through
                or not r.latest_training_session < r.effective <= session):
            raise ValueError("Issued M15 release identity or chronology differs")
        if ((record.route in ("Common-path empirical", "Empirical fallback")
                and not isinstance(r, PathRelease))
                or (record.route == "Fine direct"
                    and (not isinstance(r, FineRelease) or r.model != "Fine direct"))):
            raise ValueError("M15 route and release disagree")
    if record.status != "ready":
        return None
    if isinstance(r, PathRelease):
        innovation = r.marginal(record.horizon_s)
    elif isinstance(r, FineRelease):
        innovation = TwoPieceStudentT(r.df).freeze()
    else:
        raise ValueError("Invalid ready M15 release")
    return PriceDistribution(record.location, record.scale, innovation)


def select_m15(records, as_of_ms, *, channel="standalone", active=True):
    if channel not in CHANNELS:
        raise ValueError("Unknown M15 channel")
    return tuple(r for r in records if r.horizon_s == 900 and r.channel == channel
                 and r.origin_ms <= as_of_ms and (not active or as_of_ms < r.expiry_ms))


def select_terminal(snapshot, m15, seconds, *, channel="standalone", active=True,
                    as_of_ms=None):
    # Expire on the display clock. Never advance the publication or issue rows.
    t = snapshot["watermark_ms"]
    if snapshot.get("mode") == "provisional_shadow":
        from .adaptive_clock import SessionClock
        generated = snapshot["generated_utc_ms"]
        delay = snapshot["publication_delay_ms"]
        fresh = snapshot["transport_freshness_ms"]
        clock = SessionClock(date.fromisoformat(snapshot["session"]))
        if (type(as_of_ms) is not int or snapshot["session_complete"]
                or snapshot["feed_status"] != "observational_agreement_only"
                or not 1000 <= fresh <= 5000 or not 1000 <= delay <= 60000
                or not t+delay <= generated <= as_of_ms < clock.at(14,0)
                or as_of_ms-generated > 5000 or as_of_ms-t > delay+fresh):
            raise ValueError("Missing or stale provisional display clock")
        t = as_of_ms
    elif as_of_ms is not None and as_of_ms != t:
        raise ValueError("Playback must use its committed cutoff")
    if seconds == 900:
        return select_m15(m15, t, channel=channel, active=active)
    if seconds not in (60, 300) or channel != "common_path":
        raise ValueError("Unsupported native bid view")
    return tuple(r for r in read_short(snapshot, m15) if r.horizon_s == seconds
                 and r.origin_ms <= t and (not active or t < r.expiry_ms))


def absolute_edges(records, step=5., *, lower=None, upper=None):
    """Absolute lattice; automatic range is a display choice, not a law."""
    step = float(step)
    if not isfinite(step) or step <= 0:
        raise ValueError("Positive finite price interval required")
    if not records:
        raise ValueError("No issued forecasts for this view")
    lo = min(r.origin_bid for r in records)-100 if lower is None else float(lower)
    hi = max(r.origin_bid for r in records)+100 if upper is None else float(upper)
    if not all(isfinite(x) for x in (lo, hi)) or lo >= hi:
        raise ValueError("Ordered finite price bounds required")
    if not all(isfinite(x/step) for x in (lo, hi)):
        raise ValueError("Price interval too small")
    a, b = floor(lo/step), ceil(hi/step)
    if not 1 <= b-a <= 800:
        raise ValueError("Choose a wider interval or smaller price range (800 bins maximum)")
    edges = np.asarray([k*step for k in range(a,b+1)], float)
    if not np.isfinite(edges).all() or not (np.diff(edges)>0).all():
        raise ValueError("Invalid absolute price lattice")
    return edges


def project_terminal(records, edges, releases, session):
    z = np.asarray(edges, float)
    if z.ndim != 1 or len(z)<2 or not np.isfinite(z).all() or not (np.diff(z)>0).all():
        raise ValueError("Strict finite ordered price boundaries required")
    rows = []
    for record in records:
        law = restore_law(record, releases, session)
        rows.append(np.full(len(z)+1, np.nan) if law is None else law.partition_masses(z))
    return np.asarray(rows,float).reshape(-1,len(z)+1)


def project_m15(records, edges, releases, session):
    records = tuple(records)
    if any(r.horizon_s != 900 for r in records):
        raise ValueError("Expected M15 records")
    return project_terminal(records, edges, releases, session)


def read_m15_snapshot(path, *, model_id, candidate_id, now_ms):
    """Read one atomic publication, with explicit archive/provisional clock semantics."""
    v = json.loads(Path(path).read_text(encoding="utf-8"))
    if (v.get("schema_version") != 1 or v.get("m15_schema_version") != 1
            or v.get("journal_model_id") != model_id or v.get("symbol") != "US100.cash"):
        raise ValueError("No compatible committed M15 snapshot")
    d = date.fromisoformat(v["session"])
    watermark = v["watermark_ms"]
    if v["mode"] == "archive_replay":
        if d.year != 2025 or v["candidate_id"] is not None or v["feed_status"] != "admitted_archive_prefix":
            raise ValueError("Invalid archive provenance")
        as_of = watermark
    elif v["mode"] == "provisional_shadow":
        if (d.year < 2027 or not candidate_id or v["candidate_id"] != candidate_id
                or v["feed_status"] != "observational_agreement_only"
                or not -2000 <= now_ms-v["generated_utc_ms"] <= 5000
                or not 0 <= v["generated_utc_ms"]-watermark <= v["publication_delay_ms"]+5000
                or v["session_complete"]):
            raise ValueError("Stopped, stale or unauthorised provisional publication")
        as_of = max(now_ms,watermark)
    else:
        raise ValueError("Unknown snapshot mode")
    from .adaptive_clock import SessionClock
    clock = SessionClock(d)
    if not clock.context_ms <= watermark <= clock.at(14,0):
        raise ValueError("Invalid committed watermark")
    rows = tuple(M15Record(**r) for r in v["m15_issuances"])
    seen = set()
    prior = -1
    for r in rows:
        key = (r.origin_ms,r.channel)
        if (key in seen or r.origin_ms < prior
                or not clock.at(9,30) <= r.origin_ms <= watermark
                or r.expiry_ms > clock.at(14,0)):
            raise ValueError("Duplicate or out-of-prefix M15 issuance")
        prior = r.origin_ms
        seen.add(key)
    if len(seen) != 2*len({r.origin_ms for r in rows}):
        raise ValueError("Incomplete M15 route pair")
    return v, rows, as_of
