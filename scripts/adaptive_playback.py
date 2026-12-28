"""Advance an admitted single-session journal to an exact offline display cut."""
from bisect import bisect_right
from numbers import Integral

from src.adaptive_clock import Quote
from src.adaptive_journal import FeedBatch


def advance_archive(j, ms, bid, ask, bars, stop):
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
        j.append(FeedBatch(t, quotes, tuple(bars[k:end])))
        i, k = n, end
    return i