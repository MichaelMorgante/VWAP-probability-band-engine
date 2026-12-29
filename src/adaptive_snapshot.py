"""Versioned operational presentation of the single committed native state."""
from datetime import datetime, timezone
from dataclasses import asdict
import json
from math import isfinite, sqrt
import os
from pathlib import Path
import tempfile

from .adaptive_coordinator import PRIMARY_LOCAL


def _activity_change(rv, baseline):
    if (rv is None or baseline is None or not isfinite(rv) or rv < 0
            or not isfinite(baseline) or baseline <= 0):
        return None
    result = 100*(sqrt(rv/baseline)-1)
    return result if isfinite(result) else None


def _activity_view(records, day, cutoff, fresh):
    """Use the last native issue only. Never resurrect an older ready forecast."""
    view = {}
    for name in ("m1", "m5", "m15"):
        f, recent = records.get(name, (None, None))
        row = dict(origin_ms=None, expiry_ms=None, points=None,
                   vs_recent=None, vs_seasonal=None, status="unavailable")
        view[name] = row
        if (f is None or f.session != day or not f.origin_ms <= cutoff < f.expiry_ms
                or (name != "m15" and cutoff-f.origin_ms >= 15000)):
            continue
        row.update(origin_ms=f.origin_ms, expiry_ms=f.expiry_ms,
                   status=f.status if fresh else "stale")
        rv = f.expected_rv
        if not fresh or f.status != "ready":
            continue
        if rv is None or not isfinite(rv) or rv < 0:
            row["status"] = "invalid"
            continue
        row["points"] = sqrt(rv)
        if name != "m1":
            row["vs_recent"] = _activity_change(rv, recent)
        if name == "m5":
            base, _ = records.get("seasonal", (None, None))
            if (base is not None and base.status == "ready" and base.session == day
                    and base.origin_ms == f.origin_ms and base.expiry_ms == f.expiry_ms
                    and base.target == f.target and base.age_limit_s == f.age_limit_s):
                row["vs_seasonal"] = _activity_change(rv, base.expected_rv)
    return view


def activity_fields(v):
    """Presentation only. The M15 time is its spaced issue in New York."""
    from .adaptive_clock import NY
    rows = v["activity"]
    def show(name, field="points"):
        r = rows[name]
        value = r[field]
        if (value is None or r["status"] != "ready" or not v["quote_ready"]
                or not r["origin_ms"] <= v["watermark_ms"] < r["expiry_ms"]
                or not isfinite(value)):
            return "NA"
        return format(value, ".2f" if field == "points" else "+.1f")
    stamp = rows["m15"]["origin_ms"]
    m15 = show("m15")
    issued = ("NA" if m15 == "NA" else
              datetime.fromtimestamp(stamp//1000, NY).strftime("%H:%M"))
    recent = show("m5", "vs_recent")
    note = "NA"
    if recent != "NA" and float(recent) != 0:
        note = "ABOVE" if float(recent) > 0 else "BELOW"
    elif v["quote_ready"] and v["structural_ready"]:
        change = v["structural"]["width_shift_points"]
        if change is not None and isfinite(change) and change != 0:
            note = "WIDER" if change > 0 else "NARROWER"
    return (show("m1"), show("m5"), m15, issued, recent,
            show("m5", "vs_seasonal"), show("m15", "vs_recent"), note)


def snapshot(session, *, shadow_delay_ms=None):
    """Read only a committed JournalSession. Never issue/recompute a forecast."""
    if session.failed:
        raise ValueError("Invalid committed snapshot context")
    a=session.engine
    candidate=getattr(a.calibration,"candidate_id",None)
    if (candidate is None)!=(shadow_delay_ms is None):
        raise ValueError("Snapshot mode and provisional transport disagree")
    t=session.watermark
    p=a.solid["RMS15"].last
    local=a.latest_local.get(PRIMARY_LOCAL)
    occ=a.latest_occupancy
    q=a.tape.last(t) if a.tape.watermark is not None else None
    quote_ready=q is not None and 0<=t-q.timestamp_ms<=a.age_limit_s*1000
    structural_ready=(p is not None and p.post_anchor
                      and 0<=t-p.publication_ms<60000
                      and all(isfinite(x) and x>0 for x in (p.reference,*p.levels)))
    ghost_ready=(local is not None and local.ready and occ is not None
                 and occ.levels is not None and occ.publication_ms==local.publication_ms
                 and local.segment==a.grids[5].segment
                 and 0<=t-local.publication_ms<5000 and quote_ready
                 and all(isfinite(x) and x>0 for x in (local.centre,*occ.levels)))
    # At session expiry neither drawing is a current actionable snapshot.
    active=t<a.events.end
    solid=None
    ghost=None
    if structural_ready and active:
        delta=None if p.anchor_reset or p.delta_reference is None or p.delta_width is None else (
            [p.delta_reference+k*p.delta_width for k in (-3,-2,-1,1,2,3)])
        solid=dict(publication_ms=p.publication_ms, model=p.model, native_price="bid",
            centre=p.reference,width=p.width,levels=p.levels,close=p.close,
            signed_displacement=p.signed_displacement,shift_points=delta,
            centre_shift_points=None if p.anchor_reset else p.delta_reference,
            width_shift_points=None if p.anchor_reset else p.delta_width)
    if ghost_ready and active:
        ghost=dict(publication_ms=local.publication_ms,model=local.model,native_price="midpoint",
            centre=local.centre,width=local.width,levels=occ.levels,
            midpoint=local.midpoint,signed_displacement=local.signed_displacement,
            status=occ.status,release_date=None if occ.release is None else occ.release.effective.isoformat(),
            target="descriptive_occupancy")
    from .adaptive_features import CONTEXT
    ctx = session.activity_context
    efficiency = None
    if (ctx is not None and ctx.ready and ctx.session == a.clock.session and active
            and quote_ready and 0 <= t-ctx.origin_ms < 15000):
        efficiency = dict(origin_ms=ctx.origin_ms, value=ctx.values[CONTEXT.index("eff60")])
    return dict(schema_version=1,m15_schema_version=1,
        midpoint_efficiency_60s=efficiency,
        activity=_activity_view(session.activity, a.clock.session, t, quote_ready and active),
        journal_model_id=json.loads(session.identity)["model"],journal_digest=session.last_digest,
        **({"synthetic_origins": dict(session.synthetic_origins)} if session.synthetic_origins else {}),
        short_bid_version=1,
        short_bid_issuances=[asdict(r) for r in session.short_bid_issuances],
        m15_issuances=[asdict(r) for r in session.m15_issuances],
        mode="provisional_shadow" if candidate else "archive_replay",
        candidate_id=candidate,publication_delay_ms=shadow_delay_ms,
        feed_status="observational_agreement_only" if candidate else "admitted_archive_prefix",symbol=json.loads(session.identity)["symbol"],session=a.clock.session.isoformat(),
        watermark_ms=t,sequence=session.last_id,source_quote_sequence=None if q is None else q.sequence,
        generated_utc_ms=int(datetime.now(timezone.utc).timestamp()*1000),
        age_limit_s=a.age_limit_s,calibration_status=a.calibration.status,
        quote_timestamp_ms=None if q is None else q.timestamp_ms,
        quote_ready=quote_ready and active,structural_ready=solid is not None,ghost_ready=ghost is not None,
        session_complete=not active,structural=solid,ghost=ghost)


def write_snapshot(path, value):
    """Fsync a same-directory temporary file, then atomically replace."""
    payload=json.dumps(value,allow_nan=False,separators=(",",": "))+ "\n"
    write_atomic_text(path,payload)


def write_atomic_text(path,payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
