"""Explicit prospective capability; never authorises protected 2026 sessions."""
from dataclasses import dataclass
from datetime import date
import re

FIRST_SHADOW=date(2027,1,1)

@dataclass(frozen=True)
class ProspectiveReleases:
    session: date
    candidate_id: str
    values: tuple

    def __post_init__(self):
        if (self.session<FIRST_SHADOW or not re.fullmatch(r"[0-9a-f]{64}", self.candidate_id)
                or any(not r.latest_training_session<r.effective<=self.session
                       or r.effective.year!=2025 for r in self.values)):
            raise ValueError("Invalid frozen prospective releases")

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)


def release_allowed(session,releases):
    return releases.session==session if isinstance(releases,ProspectiveReleases) else session.year==2025


def preserve_selection(releases):
    return releases if isinstance(releases,ProspectiveReleases) else tuple(releases)