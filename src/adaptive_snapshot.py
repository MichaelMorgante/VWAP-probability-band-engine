"""Versioned operational presentation of the single committed native state."""
from datetime import datetime, timezone
from dataclasses import asdict
import json
from math import isfinite
import os
from pathlib import Path
import tempfile

from .adaptive_coordinator import PRIMARY_LOCAL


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
    return dict(schema_version=1,m15_schema_version=1,
        journal_model_id=json.loads(session.identity)["model"],journal_digest=session.last_digest,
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
