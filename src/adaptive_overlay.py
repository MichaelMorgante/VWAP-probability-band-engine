"""Single projection of committed adaptive state for the MQL presentation.

ASCII framed display protocol, distinct from the canonical JSON snapshot.
No market-data queries or probability fitting in the renderer.
"""
from datetime import datetime,time,timezone
from math import isfinite
from zoneinfo import ZoneInfo
from .adaptive_clock import utc_ms
from .adaptive_snapshot import write_atomic_text


def london_open_ms(clock):
    return utc_ms(datetime.combine(clock.session,time(8),ZoneInfo("Europe/London")))


def movement(x):
    if x is None:
        return "N/A"
    return f"{'FLAT' if abs(x)<.005 else 'UP' if x>0 else 'DN'} {abs(x):.2f}"


def number(x):
    if x is None:
        return "NA"
    if not isfinite(x):
        raise ValueError("Nonfinite overlay value")
    return f"{x:.10f}"


def overlay_payload(j,v,*,offset_minutes,london_open=None,latency_ms=None):
    a=j.engine; t=j.watermark
    if v["watermark_ms"]!=t or v["sequence"]!=j.last_id or j.failed:
        raise ValueError("Overlay requires current committed snapshot")
    mode=v["mode"]
    if mode not in ("archive_replay","provisional_shadow"):
        raise ValueError("Invalid overlay mode")
    if type(offset_minutes) is not int or abs(offset_minutes)>840 or offset_minutes%15:
        raise ValueError("Verified chart timestamp convention required")
    solid,ghost=v["structural"],v["ghost"]
    q=a.tape.last(t) if a.tape.watermark is not None and v["quote_ready"] else None
    shift5=None
    history=j.solid_publications
    if solid is not None and len(history)==6 and all(p.post_anchor for p in history):
        if history[-1].publication_ms-history[0].publication_ms==300000:
            shift5=history[-1].reference-history[0].reference
    def open_move(value):
        return movement(q.bid-value) if q is not None and value is not None else "N/A"
    ldn=london_open if t>=london_open_ms(a.clock)+60000 else None
    ny=j.ny_open if t>=a.clock.at(9,30)+60000 else None
    rows=[]
    if solid:
        shifts=solid["shift_points"] or [None]*6
        labels=("+3s","+2s","+1s","VW","-1s","-2s","-3s")
        vals=[solid["levels"][i] for i in (5,4,3)]+[solid["centre"]]+[solid["levels"][i] for i in (2,1,0)]
        ds=[shifts[i] for i in (5,4,3)]+[solid["centre_shift_points"]]+[shifts[i] for i in (2,1,0)]
        rows=[f"{label} {price:.2f}  {movement(delta)}" for label,price,delta in zip(labels,vals,ds)]
    else:
        rows=["N/A"]*7
    count="N/A"
    if not v["session_complete"]:
        seconds=(60000-t%60000+999)//1000
        count=f"{seconds//60:02d}:{seconds%60:02d}"
        if q is not None:
            group=a.tape.window(t-t%60000,t)
            if group:
                count+=" "+movement(q.bid-group[0].bid).split()[0]
    context1=("Structural RMS15: unavailable" if solid is None else
              f"Structural RMS15 {solid['width']:.2f} pts; close z {solid['signed_displacement']:+.2f}")
    context2=("Ghost: unavailable" if ghost is None else
              f"Ghost midpoint RMS {ghost['width']:.2f} pts; z {ghost['signed_displacement']:+.2f}")
    context3="M15 terminal: unavailable"
    f=j.latest_bid_terminal
    if q is not None and f is not None and 0<=t-f.origin.origin_ms<60000 and f.ready:
        law=f.require_law()
        mass=law.interval_mass(law.location-10,law.location+10,lower_inclusive=True,upper_inclusive=True)
        context3=f"M15 {f.route}: P(origin +/-10) {mass:.1%}"
    context4=("Descriptive bands; terminal law is separate" if mode=="archive_replay" else
              "UNVALIDATED provisional feed and frozen 2025 calibration")
    shape="N/A" if ghost is None else ("EMP" if ghost["status"]=="empirical_descriptive" else "GAUSS")
    fields=["P7OV1","A" if mode=="archive_replay" else "S",v["symbol"],v["session"],
        str(v["sequence"]),str(t),str(v["generated_utc_ms"]),str(offset_minutes),
        str(latency_ms if latency_ms is not None else 0),str(v["publication_delay_ms"] or 0),
        str(v["age_limit_s"]*1000),v["candidate_id"] or "archive",
        "1" if solid else "0","1" if ghost else "0",
        str(solid["publication_ms"] if solid else 0),str(ghost["publication_ms"] if ghost else 0),
        number(solid["centre"] if solid else None)]
    fields += [number(x) for x in (solid["levels"] if solid else [None]*6)]
    fields += [number(x) for x in (ghost["levels"] if ghost else [None]*6)]
    fields += rows+["S5 VWAP: "+movement(shift5),"LDN open: "+open_move(ldn),
        "NY open: "+open_move(ny),"Candle close: "+count,
        context1,context2,context3,context4,shape,"END"]
    if len(fields)!=46 or any("|" in x or "\n" in x or "\r" in x or not x.isascii() for x in fields):
        raise ValueError("Malformed overlay wire frame")
    return "|".join(fields)


def write_overlay(path,j,v,**kwargs):
    write_atomic_text(path,overlay_payload(j,v,**kwargs))


def invalidate_overlay(path):
    write_atomic_text(path,"P7OV1|INVALID|END")

def archive_steps(j, v, *, history_minutes=30, london_open=None):
    """UTC archive frame with completed historical slots, oldest first."""
    if (v["mode"] != "archive_replay" or v["candidate_id"] is not None
            or getattr(j.engine.calibration, "candidate_id", None) is not None
            or v["session"] != j.engine.clock.session.isoformat()
            or v["journal_digest"] != j.last_digest
            or (history_minutes is not None and
                (type(history_minutes) is not int or not 0 <= history_minutes <= 30))):
        raise ValueError("Invalid archive history request")
    base = overlay_payload(j, v, offset_minutes=0, london_open=london_open)
    return _steps(j, v, base, history_minutes)


def _steps(j, v, base, history_minutes):
    """Append completed slots to one active level set. All times stay UTC."""
    if history_minutes == 0 or v["structural"] is None:
        return base
    active = v["structural"]
    at = active["publication_ms"]
    history = j.structural_history
    if (not history or history[-1].publication_ms != at or at % 60000
            or not 0 <= j.watermark-at < 60000
            or history[-1].reference != active["centre"]
            or history[-1].levels != tuple(active["levels"])):
        raise ValueError("Structural history and active publication disagree")
    fields = base.split("|")[:-1]
    if history_minutes is None:
        fields[0] = "P7OV3"
        lower = j.engine.clock.at(9, 30)
        if not lower <= at < j.engine.clock.end_ms:
            raise ValueError("Outside New York operating window")
    else:
        fields[0] = "P7OV2"
        lower = max(j.engine.clock.anchor_ms+60000, at-history_minutes*60000)
    previous = lower-60000
    for p in history[:-1]:
        if p.publication_ms < lower:
            continue
        if (p.model != "RMS15" or p.session != j.engine.clock.session or not p.post_anchor
                or p.publication_ms % 60000 or not previous < p.publication_ms < at):
            raise ValueError("Invalid historical publication")
        previous = p.publication_ms
        values = [number(x) for x in (p.reference, *p.levels)]
        ordered = list(map(float, values[1:4]+values[:1]+values[4:]))
        if len(ordered) != 7 or ordered[0] <= 0 or any(
                left >= right for left, right in zip(ordered, ordered[1:])):
            raise ValueError("Invalid historical geometry")
        fields.extend([str(previous), *values])
    payload = "|".join([*fields, "END"])
    if len(payload) > (196608 if history_minutes is None else 10000):
        raise ValueError("Archive frame exceeds indicator limit")
    return payload


def shadow_publication(j, *, policy, offset_minutes, london_open=None):
    """Build both projections of the same committed provisional cut. No I/O."""
    import re
    from .adaptive_snapshot import activity_fields, snapshot
    from .adaptive_release_policy import FIRST_SHADOW
    from .adaptive_shadow import ShadowPolicy

    if not isinstance(policy, ShadowPolicy):
        raise ValueError("Missing transport policy")
    v = snapshot(j, shadow_delay_ms=policy.delay_ms)
    clock = j.engine.clock
    opening = clock.at(9, 30)
    t = v["watermark_ms"]
    latency = v["generated_utc_ms"] - t
    if (v["mode"] != "provisional_shadow" or clock.session < FIRST_SHADOW
            or v["calibration_status"] != "prospective_shadow_unvalidated"
            or not re.fullmatch("[0-9a-f]{64}", v["candidate_id"] or "")
            or v["symbol"] != "US100.cash" or v["session_complete"]
            or not opening <= t <= v["generated_utc_ms"] < j.engine.events.end or not v["quote_ready"]
            or not 0 <= t-v["quote_timestamp_ms"] <= policy.freshness_ms
            or not policy.delay_ms <= latency <= policy.delay_ms+policy.freshness_ms):
        raise ValueError("Unsupported shadow source, cutoff or freshness")
    v.update(shadow_origins=j.shadow_origins,
             operational_latency_ms=latency, broker_offset_minutes=offset_minutes,
             transport_freshness_ms=policy.freshness_ms)
    base = overlay_payload(j, v, offset_minutes=offset_minutes,
                           london_open=london_open, latency_ms=latency)
    core = _steps(j, v, base, None)
    if j.failed or j.last_digest != v["journal_digest"] or j.last_id != v["sequence"]:
        raise ValueError("Journal changed during publication")
    frame = "#".join(("P9S1", v["journal_digest"], str(opening), str(policy.freshness_ms),
                      ",".join(activity_fields(v)), core))
    if not frame.isascii() or frame.count("#") != 5 or len(frame) > 196608:
        raise ValueError("Invalid shadow frame")
    v["publication_sha256"] = publication_digest(v, frame)
    return v, frame


def publication_digest(v, frame):
    """Match the two files across replacements. This is not approval evidence."""
    from hashlib import sha256
    import json
    body = {k: value for k, value in v.items() if k != "publication_sha256"}
    text = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256((text+"\n"+frame).encode("utf-8")).hexdigest()


def write_archive_steps(path, j, v, **kwargs):
    write_atomic_text(path, archive_steps(j, v, **kwargs))
