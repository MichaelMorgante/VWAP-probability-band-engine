"""Earlier-effective descriptive occupancy releases; no terminal-law semantics."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from csv import DictReader
from io import StringIO
from math import isfinite
from statistics import NormalDist

LEVELS = (.005, .05, .15, .85, .95, .995)
MODEL = "m60_H60_5s"
ARCHIVE = "artifacts/research_tables/adaptive_boundary/occupancy_shape_monthly_parameters.csv"
GAUSSIAN = tuple(NormalDist().inv_cdf(p) for p in LEVELS)


@dataclass(frozen=True)
class OccupancyRelease:
    effective: date
    latest_training_session: date
    training_sessions: int
    training_observations: int
    archive_sha256: str
    multipliers: tuple


@dataclass(frozen=True)
class OccupancyPublication:
    session: date
    publication_ms: int
    model: str
    status: str
    release: OccupancyRelease | None
    levels: tuple | None
    age_limit_s: int = 5

    native_price = "midpoint"
    point_units = "price_points"
    target = "descriptive_occupancy"
    schema_version = 1


def load_occupancy_releases(path):
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    records = []
    for row in DictReader(StringIO(content.decode("utf-8-sig"))):
        effective = date.fromisoformat(row["refit_date"])
        latest = date.fromisoformat(row["latest_training_session"])
        n_sessions = int(row["training_sessions"])
        n = int(row["training_observations"])
        correction = float(row["rms_correction"])
        q = tuple(float(row[f"empirical_q_{p:g}"]) for p in LEVELS)
        if (not latest < effective or n_sessions < 1 or n < 1000
                or not isfinite(correction) or correction <= 0
                or not all(isfinite(x) for x in q)
                or tuple(sorted(q)) != q
                or (records and effective <= records[-1].effective)):
            raise ValueError("Malformed occupancy release")
        records.append(OccupancyRelease(effective, latest, n_sessions, n, digest,
                                        tuple(correction*x for x in q)))
    if not records:
        raise ValueError("Empty occupancy archive")
    return tuple(records)


def occupancy_at(local, releases):
    if local.model != MODEL:
        raise ValueError("Primary occupancy release requires the original local state")
    if not local.ready:
        return OccupancyPublication(local.session, local.publication_ms, local.model,
                                    "state_unavailable", None, None, local.age_limit_s)
    release = max((r for r in releases if r.effective <= local.session),
                  key=lambda r: r.effective, default=None)
    mult = GAUSSIAN if release is None else release.multipliers
    return OccupancyPublication(
        local.session, local.publication_ms, local.model,
        "raw_gaussian_fallback" if release is None else "empirical_descriptive",
        release, tuple(local.centre + local.width*x for x in mult), local.age_limit_s,
    )