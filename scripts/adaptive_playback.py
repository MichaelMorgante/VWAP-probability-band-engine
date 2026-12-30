"""Advance an admitted single-session journal to an exact offline display cut."""
from bisect import bisect_right
from numbers import Integral

from src.adaptive_clock import Quote
from src.adaptive_journal import FeedBatch


def advance_archive(j, ms, bid, ask, bars, stop, *, synthetic_before_ms=None):
    """Caller guarantees a verified complete source matching the journal identity.

    Times are UTC milliseconds. Preserve the existing minute batch boundaries
    for identical calls. An extra display cut can change the batch digest.
    """
    clock = j.engine.clock
    if (j.failed or clock.session.year != 2025
            or getattr(j.engine.calibration, "candidate_id", None) is not None):
        raise ValueError("A healthy historical journal is required")
    if type(stop) is not int or not clock.context_ms <= stop <= j.engine.events.end:
        raise ValueError("Invalid replay cutoff")
    if synthetic_before_ms is not None and (
            j.engine.calibration.status != "synthetic" or type(synthetic_before_ms) is not int
            or not clock.context_ms <= synthetic_before_ms < j.engine.events.end):
        raise ValueError("Invalid synthetic start")
    if stop < j.watermark:
        raise ValueError("Cannot rewind a durable session")
    if not len(ms) == len(bid) == len(ask):
        raise ValueError("Quote arrays differ in length")
    i = bisect_right(ms, j.watermark)
    k = bisect_right(bars, j.watermark, key=lambda b: b.completion_ms)
    while j.watermark < stop:
        t = min(stop, j.watermark + 60000)
        n = bisect_right(ms, t, lo=i)
        end = bisect_right(bars, t, lo=k, key=lambda b: b.completion_ms)
        if any(not isinstance(ms[x], Integral) for x in range(i, n)):
            raise ValueError("Native millisecond timestamps required")
        quotes = tuple(Quote(int(ms[x]), x, float(bid[x]), float(ask[x]))
                       for x in range(i, n))
        j.append(FeedBatch(t, quotes, tuple(bars[k:end]), synthetic_before_ms))
        i, k = n, end
    return i

def reconcile_prefix(j, ms, bid, ask, bars):
    """Compare all committed observations, including quote groups at the watermark."""
    if j.failed or not len(ms) == len(bid) == len(ask):
        raise ValueError("Cannot reconcile this prefix")
    tail = None
    i = k = count = 0
    for batch in j.iter_batches():
        n = bisect_right(ms, batch.through_ms, lo=i)
        end = bisect_right(bars, batch.through_ms, lo=k, key=lambda b: b.completion_ms)
        if (batch.quotes != tuple(Quote(int(ms[x]), x, float(bid[x]), float(ask[x]))
                                  for x in range(i, n)) or batch.bars != tuple(bars[k:end])):
            raise ValueError("Committed observations differ. Recovery stopped.")
        i, k = n, end
        tail = batch
        count += 1
    if count != j.last_id:
        raise ValueError("Journal changed during reconciliation")
    return tail


def ny_start(clock, requested, committed):
    """Wall-clock conversion belongs to the caller. All arguments are UTC milliseconds."""
    if (type(requested) is not int or type(committed) is not int
            or not clock.context_ms-1 <= committed < clock.end_ms
            or not clock.context_ms <= requested < clock.end_ms):
        raise ValueError("Outside session")
    opening = clock.at(9, 30)
    return max(opening, requested, committed)


def check_native_prefix(clock, ms, bid, ask, bars, end):
    """Check a complete [context, end) quote slice against completed M1 bars.

    The caller must separately verify provenance, sequence and permissions.
    Return diagnostics only. Never rebuild or reweight the native bars.
    """
    import numpy as np
    from src.adaptive_clock import BidBar

    start = clock.context_ms
    if (type(end) is not int or end % 60000 or not start < end <= clock.at(13, 59)
            or clock.session.year != 2025):
        raise ValueError("Expected a completed native minute within replay support")
    times, b, a = map(np.asarray, (ms, bid, ask))
    if (times.ndim != 1 or times.dtype.kind != "i" or not len(times)
            or b.shape != times.shape or a.shape != times.shape
            or times[0] < start or times[-1] >= end
            or np.any(times[1:] < times[:-1])):
        raise ValueError("Invalid native prefix or ordering")
    if (not np.isfinite(b).all() or not np.isfinite(a).all()
            or np.any(b <= 0) or np.any(a < b)):
        raise ValueError("Invalid native prices")
    grid = np.arange(start, end, 60000, dtype=np.int64)
    if (len(bars) != len(grid) or any(not isinstance(x, BidBar) or x.open_ms != t
                                     for x, t in zip(bars, grid))):
        raise ValueError("Missing or misaligned native M1 bar")
    edges = np.searchsorted(times, np.append(grid, end), side="left")
    counts = np.diff(edges)
    if np.any(counts == 0):
        raise ValueError("Unoccupied minute")
    i = edges[:-1]
    observed = np.column_stack((b[i], np.maximum.reduceat(b, i),
                                np.minimum.reduceat(b, i), b[edges[1:]-1]))
    native = np.array([(x.open, x.high, x.low, x.close) for x in bars])
    if not np.allclose(observed, native, rtol=0, atol=1e-7):
        raise ValueError("Native bid OHLC mismatch")
    return dict(minutes=len(grid), quotes=len(times),
                repeated_ms=int(np.sum(times[1:] == times[:-1])),
                gaps_over_5s=int(np.sum(np.diff(times) > 5000)),
                count_differences=int(np.sum(counts != [x.tick_volume for x in bars])))
