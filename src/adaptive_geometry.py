"""Independent native bid structural and native midpoint local state."""
from dataclasses import dataclass
from math import ceil, exp, log, sqrt
from datetime import date

from .adaptive_clock import MINUTE_MS

MULTIPLIERS = (-3, -2, -1, 1, 2, 3)
LOCAL_MODELS = {
    "m60_H60_5s": (60, 60, 5),
    "m30_H60_5s": (30, 60, 5),
    "m60_H60_3s": (60, 60, 3),
    "m60_H300_5s": (60, 300, 5),
    # Original scheduled comparison support only; not promoted overlay variants.
    "m10_H60_5s": (10, 60, 5),
    "m20_H60_5s": (20, 60, 5),
    "m120_H60_5s": (120, 60, 5),
    "m60_H60_1s": (60, 60, 1),
}


@dataclass(frozen=True)
class StructuralPublication:
    session: date
    publication_ms: int
    model: str
    close: float
    reference: float
    width: float
    levels: tuple
    post_anchor: bool
    anchor_reset: bool
    delta_reference: float | None
    delta_width: float | None

    native_price = "bid"
    point_units = "price_points"
    schema_version = 1

    @property
    def signed_displacement(self):
        return (self.close - self.reference) / self.width


class StructuralState:
    """Exact inherited EngineState VWAP/RMS recurrence, without legacy signals."""
    def __init__(self, clock, *, half_life=15):
        if half_life not in (5, 15, 30):
            raise ValueError("Unsupported structural memory")
        self.clock = clock
        self.model = f"RMS{half_life}"
        self.rho = exp(-log(2) / half_life)
        self.next_open_ms = clock.context_ms
        self.cum_pv = self.cum_v = 0.0
        self.q = None
        self.last = None

    def update(self, bar, *, as_of_ms):
        if bar.open_ms != self.next_open_ms:
            raise ValueError("Missing/repeated minute: recover exact context first")
        if as_of_ms != bar.completion_ms or as_of_ms >= self.clock.end_ms:
            raise ValueError("Requires logical completed-minute event time")
        reset = bar.open_ms == self.clock.anchor_ms
        if reset:
            self.cum_pv = self.cum_v = 0.0
        weight = max(bar.tick_volume, 1.0)
        typical = (bar.high + bar.low + bar.close) / 3.0
        self.cum_pv += typical * weight
        self.cum_v += weight
        reference = self.cum_pv / self.cum_v
        square = (bar.close - reference) ** 2
        self.q = square if self.q is None else (1-self.rho)*square + self.rho*self.q
        # Frozen engine.py floors RMS after the square root.
        width = max(sqrt(self.q), 1e-10)
        prior = self.last
        self.last = StructuralPublication(
            self.clock.session, as_of_ms, self.model, bar.close, reference, width,
            tuple(reference + k*width for k in MULTIPLIERS),
            bar.open_ms >= self.clock.anchor_ms, reset,
            None if prior is None else reference - prior.reference,
            None if prior is None else width - prior.width,
        )
        self.next_open_ms += MINUTE_MS
        return self.last


@dataclass(frozen=True)
class LocalPublication:
    session: date
    publication_ms: int
    model: str
    segment: int
    midpoint: float | None
    centre: float | None
    width: float | None
    quote_timestamp_ms: int | None = None
    quote_sequence: int | None = None
    age_limit_s: int = 5

    native_price = "midpoint"
    point_units = "price_points"
    schema_version = 1

    @property
    def ready(self):
        return self.centre is not None and self.width is not None

    @property
    def signed_displacement(self):
        return (self.midpoint-self.centre)/self.width if self.ready else None


class LocalState:
    """Prior-ready-centre residual; uninterrupted positive RMS support."""
    def __init__(self, clock, *, model="m60_H60_5s"):
        mu, half, step = LOCAL_MODELS[model]
        self.clock, self.model = clock, model
        self.gain = step / (mu + step)
        self.rho = 2.0 ** (-step / half)
        self.warm_ms = 5000 * mu
        self.seed_n = ceil(300 / step)
        self.step_ms = step * 1000
        self.next_ms = clock.context_ms
        self.age_limit_s = None
        self._clear()

    def _clear(self):
        self.segment = None
        self.start_ms = None
        self.centre = self.prior = self.q = None
        self.seed = []

    def update(self, sample):
        if sample.strict_before:
            raise ValueError("Local geometry requires inclusive midpoint sampling")
        if sample.session != self.clock.session or sample.cutoff_ms != self.next_ms:
            raise ValueError("Wrong session or skipped/repeated local publication")
        if sample.age_limit_s not in (5, 2) or (self.age_limit_s is not None
                and sample.age_limit_s != self.age_limit_s):
            raise ValueError("Support convention changed within local state")
        self.age_limit_s = sample.age_limit_s
        self.next_ms += self.step_ms
        if not sample.valid:
            self._clear()
            return LocalPublication(sample.session, sample.cutoff_ms, self.model,
                                    sample.segment, None, None, None,
                                    None if sample.quote is None else sample.quote.timestamp_ms,
                                    None if sample.quote is None else sample.quote.sequence,
                                    sample.age_limit_s)
        price = sample.midpoint
        if self.segment != sample.segment:
            self._clear()
            self.segment = sample.segment
            self.start_ms = sample.cutoff_ms
            self.centre = price
        else:
            self.centre += self.gain * (price - self.centre)
        if self.prior is None:
            self.seed = []
            self.q = None
        else:
            square = (price-self.prior)**2
            if len(self.seed) < self.seed_n:
                self.seed.append(square)
                if len(self.seed) == self.seed_n:
                    self.q = sum(self.seed) / self.seed_n
            else:
                self.q = self.rho*self.q + (1-self.rho)*square
        self.prior = self.centre if sample.cutoff_ms-self.start_ms >= self.warm_ms else None
        width = sqrt(self.q) if self.q is not None and self.q > 0 else None
        return LocalPublication(sample.session, sample.cutoff_ms, self.model,
                                sample.segment, price, self.prior, width,
                                sample.quote.timestamp_ms, sample.quote.sequence, sample.age_limit_s)