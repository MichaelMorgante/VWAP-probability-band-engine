"""Causal scheduled native price and independent geometry features."""
from collections import deque
from dataclasses import dataclass
from math import isfinite, log, log1p, sqrt
from statistics import NormalDist

import numpy as np

from .adaptive_geometry import LOCAL_MODELS, LocalPublication, StructuralPublication

END_S, SCORE_START_S = 23340, 7200
CONTEXT = ("ret5", "ret60", "ret300", "log_rv", "log_spread", "eff60", "clock")
OWN = ("centre_gap", "log_width", "velocity", "acceleration", "width_change")


def scheduled_origin(clock, origin_ms, cadence_s, horizon_s):
    t = origin_ms-clock.context_ms
    return (SCORE_START_S*1000 <= t <= (END_S-horizon_s)*1000
            and t % (cadence_s*1000) == 0)


class NativeReturns:
    """One native grid, no bridged gap or repeated cutoff; bounded causal history."""
    def __init__(self, clock, *, step_s, age_limit_s, native_price, strict_before=False,
                 history_seconds=900):
        if (step_s not in (1, 5) or age_limit_s not in (2, 5)
                or native_price not in ("bid", "midpoint")
                or history_seconds < 300 or history_seconds % step_s):
            raise ValueError("Unsupported return grid")
        self.clock, self.step_s = clock, step_s
        self.age_limit_s, self.native_price = age_limit_s, native_price
        self.strict_before = strict_before
        self.next_ms = clock.context_ms
        self.samples = deque(maxlen=history_seconds//step_s+1)
        self.returns = deque(maxlen=history_seconds//step_s+1)

    def price(self, sample):
        if not sample.valid:
            return None
        return sample.quote.bid if self.native_price == "bid" else sample.quote.midpoint

    def update(self, sample):
        if (sample.session != self.clock.session or sample.cutoff_ms != self.next_ms
                or sample.age_limit_s != self.age_limit_s
                or sample.strict_before != self.strict_before):
            raise ValueError("Incompatible native return publication")
        p = self.price(sample)
        previous = self.samples[-1] if self.samples else None
        r = None
        if (p is not None and previous is not None and previous.valid
                and previous.segment == sample.segment):
            r = p-self.price(previous)
        self.samples.append(sample)
        self.returns.append(r)
        self.next_ms += self.step_s*1000
        return r

    def tail_returns(self, seconds):
        if seconds <= 0 or seconds % self.step_s:
            raise ValueError("Unsupported elapsed return window")
        n = seconds//self.step_s
        if n > len(self.returns):
            return None
        arr = tuple(self.returns)[-n:]
        return arr if all(x is not None for x in arr) else None

    def rv(self, seconds):
        r = self.tail_returns(seconds)
        return None if r is None else float(np.square(r).sum())

    def net(self, seconds):
        if seconds % self.step_s or seconds < 0:
            raise ValueError("Unsupported elapsed price window")
        n = seconds//self.step_s
        if len(self.samples) <= n:
            return None
        now, old = self.samples[-1], self.samples[-1-n]
        if not (now.valid and old.valid and now.segment == old.segment):
            return None
        return self.price(now)-self.price(old)


@dataclass(frozen=True)
class PriceContext:
    session: object
    origin_ms: int
    native_price: str
    age_limit_s: int
    target_distance: float
    horizon_s: int
    price: float | None
    segment: int | None
    values: tuple

    @property
    def ready(self):
        return all(x is not None and isfinite(x) for x in self.values)


def scheduled_price_context(history, origin_ms):
    """Original local 10pt/60s or structural 25pt/300s price group."""
    if history.step_s != 1 or history.strict_before:
        raise ValueError("Scheduled context requires inclusive 1s observations")
    d, h, cadence = (10., 60, 15) if history.native_price == "midpoint" else (25., 300, 60)
    if not scheduled_origin(history.clock, origin_ms, cadence, h):
        raise ValueError("Outside original scheduled context domain")
    if not history.samples or history.samples[-1].cutoff_ms != origin_ms:
        raise ValueError("Context requires the current cutoff")
    sample = history.samples[-1]
    p = history.price(sample)
    values = tuple(None for _ in CONTEXT)
    if p is not None:
        net = [history.net(k) for k in (5, 60, 300)]
        rv = history.rv(300)
        path = history.tail_returns(60)
        travel = None if path is None else sum(abs(x) for x in path)
        values = (
            *(None if v is None else v/d for v in net),
            None if rv is None or rv <= 0 else log(sqrt(rv*h/300)/d),
            log1p((sample.quote.ask-sample.quote.bid)/d),
            None if not travel or net[1] is None else net[1]/travel,
            ((origin_ms-history.clock.context_ms)/1000-SCORE_START_S)/(END_S-SCORE_START_S),
        )
    return PriceContext(history.clock.session, origin_ms, history.native_price,
                        history.age_limit_s, d, h, p, sample.segment, values)


class GeometryContext:
    """Original scheduled own-geometry group; no empirical-width substitution."""
    def __init__(self, model):
        if model in LOCAL_MODELS:
            self.local = True
            self.step = LOCAL_MODELS[model][2]
        elif model in ("RMS5", "RMS15", "RMS30"):
            self.local, self.step = False, 60
        else:
            raise ValueError("Unknown geometry")
        self.model = model
        self.rows = deque(maxlen=120//self.step+1)

    def update(self, publication):
        expected = LocalPublication if self.local else StructuralPublication
        if not isinstance(publication, expected) or publication.model != self.model:
            raise ValueError("Incompatible geometry publication")
        if self.rows:
            prior = self.rows[-1]
            if (prior.session != publication.session
                    or publication.publication_ms-prior.publication_ms != 1000*self.step):
                raise ValueError("Geometry context requires continuous publication clock")
        self.rows.append(publication)

    def features(self, context):
        if context.native_price != ("midpoint" if self.local else "bid"):
            raise ValueError("Native geometry/price mismatch")
        if not context.ready or len(self.rows) != self.rows.maxlen:
            return None
        a = self.rows[-1]
        if a.session != context.session or a.publication_ms != context.origin_ms:
            return None
        b, c = self.rows[-1-60//self.step], self.rows[0]
        if self.local:
            if not all(x.ready and x.segment == context.segment
                       and x.age_limit_s == context.age_limit_s for x in self.rows):
                return None
            v, w, z = a.centre, b.centre, c.centre
            width = 2*NormalDist().inv_cdf(.95)*a.width
        else:
            if not c.post_anchor:
                return None
            v, w, z = a.reference, b.reference, c.reference
            width = 2*a.width
        if min(a.width, b.width, c.width) <= 0:
            return None
        d = context.target_distance
        return ((context.price-v)/d, log(width/d), (v-w)/60,
                (v-2*w+z)/3600, log(a.width/b.width))