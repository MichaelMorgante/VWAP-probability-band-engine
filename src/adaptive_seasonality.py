"""Immutable session-specific earlier-only seasonal clocks."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

PROFILE_ARCHIVE = "artifacts/model_releases/seasonal_profiles_2025.csv"
COLUMNS = tuple(f"mid{step}_{k}" for step in (1, 5) for k in range(26)) + tuple(
    f"bid60_{k}" for k in range(20))


@dataclass(frozen=True)
class SeasonalProfile:
    session: date
    latest_training_session: date
    training_sessions: int
    archive_sha256: str
    mid1: tuple
    mid5: tuple
    bid60: tuple

    def __post_init__(self):
        if (self.latest_training_session >= self.session or self.training_sessions < 20
                or len(self.mid1)!=26 or len(self.mid5)!=26 or len(self.bid60)!=20
                or not all(isfinite(x) and x>0 for x in (*self.mid1, *self.mid5, *self.bid60))):
            raise ValueError("Invalid earlier-only seasonal profile")

    def midpoint_variance(self, elapsed_s, step_s):
        if step_s not in (1, 5) or not 0 <= elapsed_s <= 23340:
            raise ValueError("Outside seasonal grid")
        return (self.mid1 if step_s==1 else self.mid5)[max(0,(elapsed_s-1)//900)]

    def midpoint_clock(self, elapsed_s, horizon_s):
        if horizon_s not in (30,60,300) or not 0<=elapsed_s<=23340-horizon_s:
            raise ValueError("Outside midpoint variation target")
        return sum(self.midpoint_variance(elapsed_s+j,1) for j in range(1,horizon_s+1))

    def bid_profile(self, clock):
        if clock.session != self.session:
            raise ValueError("Seasonal session mismatch")
        idx = pd.date_range(pd.Timestamp(clock.anchor_ms, unit="ms", tz="UTC"),
                            periods=300, freq="min")
        v = np.repeat(self.bid60,15)
        return pd.Series(v/v[1:].mean(),index=idx)


def load_seasonal_profiles(path):
    content = Path(path).read_bytes()
    from io import BytesIO
    f = pd.read_csv(BytesIO(content),float_precision="round_trip")
    if tuple(f.columns) != ("session","latest_training_session","training_sessions",*COLUMNS):
        raise ValueError("Invalid seasonal archive schema")
    profiles = {}
    digest = sha256(content).hexdigest()
    for row in f.itertuples(index=False,name=None):
        d,latest,n,*v = row
        d,latest = date.fromisoformat(d),date.fromisoformat(latest)
        if d in profiles:
            raise ValueError("Duplicate seasonal profile")
        profiles[d] = SeasonalProfile(d,latest,int(n),digest,tuple(v[:26]),tuple(v[26:52]),tuple(v[52:]))
    if not profiles:
        raise ValueError("Empty seasonal archive")
    return profiles