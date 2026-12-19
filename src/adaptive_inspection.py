"""Read-only inspection of immutable already-issued native replay forecasts."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class IssuedRecord:
    timestamp_ms: int
    origin: object | None
    held: tuple
    structural: object | None
    ghost: object | None


def issued_records(updates):
    """Retain only issuing events, with their contemporaneous geometry.

    Do not retain outcome labels in the forecast view. No state lookup after
    the replay cursor is advanced and no recomputation of earlier forecasts.
    """
    solid=ghost=None
    for u in updates:
        for p in u.structural:
            if p.model=="RMS15":
                solid=p
        if u.occupancy is not None:
            ghost=u.occupancy
        if u.forecasts is not None or u.held_forecasts:
            yield IssuedRecord(u.timestamp_ms,u.forecasts,u.held_forecasts,solid,ghost)


def terminal_choices(record):
    """Every law retains its own native price and original family."""
    o=record.origin
    if o is None:
        return ()
    rows=[]
    if o.bid_terminal is not None:
        b=o.bid_terminal
        rows.extend((name,f) for name,f in (
            ("Bid M1 common path",b.m1),("Bid M5 common path",b.m5),
            ("Bid M15 common path",b.path_m15),("Bid M15 standalone router",b.standalone_m15)))
        rows.extend((f"Bid M15 alternative — {f.route}",f) for f in b.fine_alternatives)
        rows.extend((f"Bid {h//60}m same-history Gaussian control",b.gaussian_control(h))
                    for h in (60,300,900))
    rows.extend((f"Midpoint {f.horizon_s}s — {f.model}",f) for f in o.midpoint_terminal)
    return tuple(rows)


def terminal_bins(f, offsets=tuple(range(-100,101,5))):
    """Relative-to-origin finite bin edges plus both explicit tail masses."""
    law=f.law
    if f.status!="ready" or law is None:
        return None
    z=np.asarray(offsets,float)
    if z.ndim!=1 or len(z)<2 or not np.isfinite(z).all() or not (np.diff(z)>0).all():
        raise ValueError("Strict finite ordered diagnostic boundaries required")
    return np.asarray(law.partition_masses(law.location+z),float)


def m15_heatmap(records, *, route="standalone"):
    """Rolling issued M15 law on a fixed 5-point relative diagnostic grid.

    Rows are forecasts at origin time, not future outcomes or subsequently
    re-estimated laws. Unavailable rows are NaN, including their tails.
    """
    if route not in ("standalone","common_path"):
        raise ValueError("Unknown M15 route")
    times,rows=[],[]
    for r in records:
        if r.origin is None or r.origin.bid_terminal is None:
            continue
        b=r.origin.bid_terminal
        f=b.standalone_m15 if route=="standalone" else b.path_m15
        mass=terminal_bins(f)
        times.append(r.timestamp_ms)
        rows.append(np.full(42,np.nan) if mass is None else mass)
    return tuple(times),np.asarray(rows,float).reshape(-1,42)


def structural_zones(record,forecast):
    p=record.structural
    if (p is None or not p.post_anchor or p.publication_ms!=record.timestamp_ms
            or getattr(forecast,"native_price",None)!="bid" or forecast.status!="ready"):
        return None
    return forecast.structural_zones(p)