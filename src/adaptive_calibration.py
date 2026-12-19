"""Single verified calibration catalogue for the adaptive operational engine."""
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from . import adaptive_boundary_reach as reach
from . import adaptive_completed_contacts as completed
from . import adaptive_contact_law as contact
from . import adaptive_economic_context as economic
from . import adaptive_empirical_releases as empirical
from . import adaptive_held_release as held
from . import adaptive_midpoint_terminal as midpoint
from . import adaptive_occupancy as occupancy
from . import adaptive_path_release as path
from . import adaptive_raw_competing as competing
from . import adaptive_scheduled_release as scheduled
from . import adaptive_seasonality as seasonal
from . import adaptive_terminal_state as terminal
from . import adaptive_variation as variation
from . import adaptive_structural_transition as transition

OCCUPANCY_SHA="5b593e758de2a3db5173a84c909d34774487a4f3aa2cd9b81fa224c8cdfaa5fa"


@dataclass(frozen=True)
class SessionCalibration:
    session: date
    profile: seasonal.SeasonalProfile | None
    status: str
    contact_scale: completed.ContactScaleRelease | None
    occupancy: tuple
    economic_shapes: tuple
    held_shapes: tuple
    har: tuple
    fine: tuple
    common_path: tuple
    reach: tuple
    reach_marginals: tuple
    midpoint: tuple
    midpoint_atoms: tuple
    completed_laws: tuple
    raw_competing: tuple
    scheduled_midpoint: tuple
    scheduled_bid: tuple
    held_ghost: tuple
    held_structural: tuple
    empirical_archive_sha256: str
    structural_transition: transition.TransitionRelease | None = None
    candidate_id: str | None = None


@dataclass(frozen=True)
class CalibrationCatalogue:
    profiles: Mapping
    contact_scales: Mapping
    occupancy: tuple
    economic_shapes: tuple
    held_shapes: tuple
    har: tuple
    fine: tuple
    common_path: tuple
    reach: tuple
    midpoint: tuple
    empirical: empirical.EmpiricalCalibrations
    completed_laws: tuple
    raw_competing: tuple
    scheduled_midpoint: tuple
    scheduled_bid: tuple
    held_ghost: tuple
    held_structural: tuple
    transition_releases: Mapping = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self,"profiles",MappingProxyType(dict(self.profiles)))
        object.__setattr__(self,"contact_scales",MappingProxyType(dict(self.contact_scales)))
        object.__setattr__(self,"transition_releases",MappingProxyType(dict(self.transition_releases)))

    def for_session(self, d):
        """Pass only eligible earlier-effective objects to component issuers.

        No extrapolation to 2026 or to sessions without the exact admitted
        seasonal profile. Component state/release readiness is still separate.
        The objects themselves are shared; no reloading or refitting.
        """
        if type(d) is not date:
            raise TypeError("New York session date required")
        p=self.profiles.get(d) if d.year==2025 else None
        def eligible(values):
            return tuple(r for r in values if p is not None and r.effective<=d
                         and r.latest_training_session<r.effective)
        r=eligible(self.reach)
        m=eligible(self.midpoint)
        return SessionCalibration(
            d,p,"profile_available" if p is not None else "calibration_unavailable",
            self.contact_scales.get(d) if p is not None else None,
            eligible(self.occupancy),eligible(self.economic_shapes),
            eligible(self.held_shapes),eligible(self.har),eligible(self.fine),
            eligible(self.common_path),r,
            tuple(a for a in self.empirical.reach if a.release in r),m,
            tuple(a for a in self.empirical.midpoint if a.release in m),
            eligible(self.completed_laws),eligible(self.raw_competing),
            eligible(self.scheduled_midpoint),eligible(self.scheduled_bid),
            eligible(self.held_ghost),eligible(self.held_structural),
            self.empirical.archive_sha256,
            self.transition_releases.get(d) if d.year==2025 else None)


def load_calibrations(root):
    """Fail closed on missing/corrupt required assets; never run historical research."""
    root=Path(root)
    p=seasonal.load_seasonal_profiles(root/seasonal.PROFILE_ARCHIVE)
    ds=sorted(p)
    if (len(ds)!=224 or ds[0]!=date(2025,2,3) or any(d.year!=2025 for d in ds)
            or any(p[d].training_sessions!=20+i for i,d in enumerate(ds))
            or any(p[d].latest_training_session!=ds[i-1] for i,d in enumerate(ds) if i)):
        raise ValueError("Admitted seasonal profile calendar differs")
    raw=(root/occupancy.ARCHIVE).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=OCCUPANCY_SHA:
        raise ValueError("Frozen occupancy archive differs")
    r=reach.load_reach_releases(root/reach.PARAMETERS)
    m=midpoint.load_midpoint_releases(root/midpoint.PARAMETERS)
    e=empirical.load_empirical_calibrations(root/empirical.ARCHIVE,r,m)
    if (len(e.reach),len(e.midpoint))!=(52,17):
        raise ValueError("Missing native empirical calibrations")
    scales=completed.load_contact_scales(root/completed.SCALE_ARCHIVE)
    if any(d not in p or x.session!=d or x.latest_training_session>=d for d,x in scales.items()):
        raise ValueError("Contact scale outside admitted calibration calendar")
    return CalibrationCatalogue(
        p,scales,occupancy.load_occupancy_releases(root/occupancy.ARCHIVE),
        economic.load_economic_shapes(root/economic.CE_SHAPE_ARCHIVE),
        held.load_held_ghost_shapes(root/held.GHOST_TIMING_SHAPES),
        variation.load_har_releases(root/variation.HAR_ARCHIVE),
        terminal.load_fine_releases(root/terminal.FINE_ARCHIVE),
        path.load_path_releases(root/path.ATOM_ARCHIVE,root/path.PARAMETERS),r,m,e,
        contact.load_contact_laws(root/contact.ATOMS,root/contact.RELEASES),
        competing.load_competing_releases(root/reach.PARAMETERS,root/competing.GROUP_ARCHIVE),
        scheduled.load_scheduled_releases(root/scheduled.GHOST_ARCHIVE,"midpoint"),
        scheduled.load_scheduled_releases(root/scheduled.SOLID_ARCHIVE,"bid"),
        held.load_held_releases(root/held.GHOST_HELD_ARCHIVE,"ghost"),
        held.load_held_releases(root/held.SOLID_HELD_ARCHIVE,"structural"),
        transition.load_transition_releases(root/transition.ARCHIVE))