"""Native observation contracts for independent intraday estimators."""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from functools import cached_property
from numbers import Integral
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
UTC = timezone.utc
MINUTE_MS = 60_000


def utc_ms(stamp: datetime) -> int:
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    stamp = stamp.astimezone(UTC)
    if stamp.microsecond % 1000 or getattr(stamp, "nanosecond", 0):
        raise ValueError("Native clock requires exact milliseconds")
    delta = stamp - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000


@dataclass(frozen=True)
class SessionClock:
    session: date

    def at(self, hour, minute):
        return utc_ms(datetime.combine(self.session, time(hour, minute), NY))

    @cached_property
    def context_ms(self):
        return self.at(7, 30)

    @cached_property
    def anchor_ms(self):
        return self.at(9, 0)

    @cached_property
    def end_ms(self):
        return utc_ms(datetime.combine(self.session + timedelta(days=1), time(0), NY))


@dataclass(frozen=True)
class BidBar:
    open_ms: int
    open: float
    high: float
    low: float
    close: float
    tick_volume: float

    def __post_init__(self):
        if not isinstance(self.open_ms, Integral) or self.open_ms % MINUTE_MS:
            raise ValueError("M1 open must be minute-aligned")
        if (not all(isfinite(x) and x > 0 for x in
                    (self.open, self.high, self.low, self.close))
                or self.low > min(self.open, self.close)
                or self.high < max(self.open, self.close)
                or not isfinite(self.tick_volume) or self.tick_volume < 0):
            raise ValueError("Invalid native bid OHLC/activity")

    @property
    def completion_ms(self):
        return self.open_ms + MINUTE_MS


@dataclass(frozen=True)
class Quote:
    timestamp_ms: int
    sequence: int
    bid: float
    ask: float

    def __post_init__(self):
        if (not isinstance(self.timestamp_ms, Integral)
                or not isinstance(self.sequence, Integral) or self.sequence < 0):
            raise ValueError("Quote timestamp/sequence must be native integer identifiers")
        if not (isfinite(self.bid) and isfinite(self.ask)
                and 0 < self.bid <= self.ask):
            raise ValueError("Invalid bid/ask quote")

    @property
    def midpoint(self):
        return (self.bid + self.ask) / 2.0


@dataclass(frozen=True)
class GridSample:
    session: date
    cutoff_ms: int
    segment: int
    quote: Quote | None
    valid: bool
    age_limit_s: int = 5
    strict_before: bool = False

    @property
    def midpoint(self):
        return self.quote.midpoint if self.quote is not None else None


class PreviousQuoteGrid:
    """Publish after the admitted timestamp group is closed.

    Inclusive grids use quotes <= cutoff; strict grids use quotes < cutoff.

    Tied timestamps retain original sequence for estimator sampling only;
    this does not identify competing-event order within a timestamp group.
    """
    def __init__(self, clock, *, age_limit_s=5, step_s=5, strict_before=False):
        if age_limit_s not in (5, 2) or step_s not in (1, 3, 5):
            raise ValueError("Unsupported research clock or support convention")
        self.clock = clock
        self.strict_before = bool(strict_before)
        self.limit_ms = age_limit_s * 1000
        self.step_ms = step_s * 1000
        self.next_ms = clock.context_ms
        self.last = None
        self.segment = 0

    def observe(self, quote):
        if not (self.clock.context_ms <= quote.timestamp_ms < self.clock.end_ms):
            raise ValueError("Quote outside current session context")
        t = quote.timestamp_ms
        if t > self.next_ms or (self.strict_before and t == self.next_ms):
            raise ValueError("Publish earlier grid cutoffs before this quote")
        previous = self.next_ms - self.step_ms
        if t < previous or (not self.strict_before and t == previous):
            raise ValueError("Late quote for an already published cutoff")
        if self.last is not None:
            if (quote.timestamp_ms < self.last.timestamp_ms
                    or quote.sequence <= self.last.sequence):
                raise ValueError("Quotes must retain chronological source sequence")
        if self.last is None or quote.timestamp_ms - self.last.timestamp_ms > self.limit_ms:
            self.segment += 1
        self.last = quote

    def publish(self, cutoff_ms):
        if cutoff_ms != self.next_ms or cutoff_ms >= self.clock.end_ms:
            raise ValueError("Grid cutoff skipped, repeated or outside session")
        valid = (self.last is not None
                 and 0 <= cutoff_ms - self.last.timestamp_ms <= self.limit_ms)
        sample = GridSample(self.clock.session, cutoff_ms, self.segment, self.last,
                            valid, self.limit_ms//1000, self.strict_before)
        self.next_ms += self.step_ms
        return sample