"""The original scheduled common-origin executable-risk availability gate."""
from collections import deque
from csv import DictReader
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

import numpy as np

from .adaptive_clock import Quote
from .adaptive_geometry import StructuralPublication, LocalPublication
from .adaptive_occupancy import LEVELS, OccupancyRelease, occupancy_at
from .adaptive_path_release import RELEASES

CE_SHAPE_ARCHIVE = "artifacts/research_tables/structural_strategy_benchmark/warmup_shape_releases.csv"
CE_SHAPE_SHA = "7f929f52392a261c3c5cdd1bf191a809680ffc1b98fde878c2fa1b6bb70ea472"
CE_START_MS, CE_END_MS, CE_CAP_MS = 7200000, 23340000, 5000
CE_LAST_MS = CE_END_MS-300000-CE_CAP_MS


def load_economic_shapes(path):
    # This is the earlier benchmark's G5_full release, not the later
    # descriptive occupancy calibration used by the overlay.
    raw=Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=CE_SHAPE_SHA:
        raise ValueError("Original economic geometry release differs")
    records=[]
    for row in DictReader(StringIO(raw.decode("utf-8"))):
        if row["model"]!="G5_full":
            continue
        d=date.fromisoformat(row["refit_date"])
        latest=date.fromisoformat(row["latest_training_session"])
        n=int(row["training_observations"]); ns=int(row["training_sessions"])
        a=float(row["rms_correction"])
        m=tuple(a*float(row[f"empirical_q_{p:g}"]) for p in LEVELS)
        if (latest>=d or n<1000 or ns<1 or not isfinite(a) or a<=0
                or not all(isfinite(x) for x in m) or tuple(sorted(m))!=m or m[0]>=m[-1]):
            raise ValueError("Malformed original economic geometry release")
        records.append(OccupancyRelease(d,latest,ns,n,CE_SHAPE_SHA,m))
    if tuple(r.effective.isoformat() for r in records)!=RELEASES:
        raise ValueError("Original economic release schedule differs")
    return tuple(records)


@dataclass(frozen=True)
class CommonOrigin:
    session: date
    origin_ms: int
    age_limit_s: int
    quote: Quote | None
    spread: float | None
    bid_price_ready: bool
    mid_price_ready: bool
    solid_geometry_ready: bool
    ghost_state_ready: bool
    ghost_geometry_ready: bool
    ghost_release: OccupancyRelease | None

    target="original_common_origin_economic_readiness"
    native_price="bid_and_midpoint"
    point_units="price_points"

    @property
    def ordinary_ready(self):
        return self.bid_price_ready and self.mid_price_ready

    @property
    def structural_ready(self):
        return self.bid_price_ready and self.solid_geometry_ready

    @property
    def ghost_ready(self):
        return self.mid_price_ready and self.ghost_geometry_ready

    @property
    def common_ready(self):
        return self.ordinary_ready and self.solid_geometry_ready and self.ghost_geometry_ready


class CommonOriginGeometry:
    """Bounded current/prior publications; consume shared estimators, never refit."""
    def __init__(self,clock,age_limit_s,economic_shapes):
        if age_limit_s not in (2,5):
            raise ValueError("Unsupported support convention")
        self.clock=clock
        self.age_limit_s=age_limit_s
        self.economic_shapes=tuple(economic_shapes)
        self.solid=deque(maxlen=2)
        self.ghost=deque(maxlen=13)

    def _append(self, rows, publication, model, step):
        if (publication.session!=self.clock.session or publication.model!=model
                or (rows and publication.publication_ms!=rows[-1].publication_ms+step)):
            raise ValueError("Incompatible or incomplete geometry clock")
        rows.append(publication)

    def update_solid(self, publication):
        if not isinstance(publication,StructuralPublication):
            raise TypeError("Structural publication required")
        self._append(self.solid,publication,"RMS15",60000)

    def update_ghost(self, publication):
        if not isinstance(publication,LocalPublication) or publication.age_limit_s!=self.age_limit_s:
            raise ValueError("Local publication on matching support required")
        self._append(self.ghost,publication,"m60_H60_5s",5000)

    def issue(self, bid, mid, origin_ms):
        elapsed=origin_ms-self.clock.context_ms
        if not CE_START_MS<=elapsed<=CE_LAST_MS or elapsed%60000:
            raise ValueError("Outside original common-origin schedule")
        for history,price in ((bid,"bid"),(mid,"midpoint")):
            if (history.clock.session!=self.clock.session or history.native_price!=price
                    or history.step_s!=1 or history.strict_before
                    or history.age_limit_s!=self.age_limit_s or not history.samples
                    or history.samples[-1].cutoff_ms!=origin_ms):
                raise ValueError("Requires current inclusive native 1s state")
        b,m=bid.samples[-1],mid.samples[-1]
        if b!=m:
            raise ValueError("Both prices must use the same inclusive quote")
        if (not self.solid or not self.ghost or self.solid[-1].publication_ms!=origin_ms
                or self.ghost[-1].publication_ms!=origin_ms):
            raise ValueError("Current geometry publications required")
        q=b.quote if b.valid else None
        # The research used log1p(spread), then expm1 for executable transfer.
        spread=float(np.expm1(np.log1p(q.ask-q.bid))) if q else None
        # Original bprimitive and gprice gates: 300 uninterrupted 1s returns.
        # Midpoint additionally requires a positive 60s realised variation
        # for its log_scale. Flat bid efficiency is exactly zero, not missing.
        b300,m300,r60=bid.rv(300),mid.rv(300),mid.rv(60)
        bp=bool(q is not None and b300 is not None and isfinite(b300))
        mp=bool(q is not None and m300 is not None and isfinite(m300)
                and r60 is not None and isfinite(r60) and r60>0)

        def valid_solid(p):
            return p.post_anchor and p.width>0 and all(isfinite(x) for x in
                    (p.reference,p.width,*p.levels))
        sg=bool(q is not None and len(self.solid)==2 and all(valid_solid(p) for p in self.solid))
        if sg:
            p,old=self.solid[-1],self.solid[0]
            sg=bool(all(isfinite(v) for v in ((q.bid-p.reference)/p.width,
                    np.log(p.width),p.reference-old.reference,np.log(p.width/old.width))))
        current=self.ghost[-1]
        if current.ready and q is not None and (current.quote_timestamp_ms!=q.timestamp_ms
                or current.quote_sequence!=q.sequence or current.midpoint!=q.midpoint
                or current.segment!=b.segment):
            raise ValueError("Local and inclusive native clocks disagree")
        shape=occupancy_at(current,self.economic_shapes)
        gs=bool(q is not None and current.ready and current.segment==b.segment
                and shape.levels is not None and all(isfinite(x) for x in shape.levels)
                and shape.levels[0]<shape.levels[-1])
        # The original geometry projection requires current, t-15s and
        # t-60s local states in one segment, not a new history-ready gate.
        gg=False
        if gs and len(self.ghost)==13:
            older=(self.ghost[-4],self.ghost[0])
            gg=all(p.ready and p.segment==current.segment and p.width>0 and
                   isfinite(p.width) and isfinite(p.centre) for p in older)
            if gg:
                levels=(*shape.levels,current.centre)
                nearest=min(levels,key=lambda level:abs(q.midpoint-level))
                gg=bool(all(isfinite(v) for v in (
                    (q.midpoint-current.centre)/current.width,np.log(current.width),
                    current.centre-older[0].centre,current.centre-older[1].centre,
                    np.log(current.width/older[0].width),(q.midpoint-nearest)/current.width)))
        return CommonOrigin(self.clock.session,origin_ms,self.age_limit_s,q,spread,
                            bp,mp,sg,gs,gg,shape.release)