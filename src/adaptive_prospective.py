"""Freeze already released 2025 parameters, not a new fit or performance claim."""
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256,file_digest
import json
from pathlib import Path

from . import adaptive_calibration as cal
from .adaptive_release_policy import FIRST_SHADOW, ProspectiveReleases

MANIFEST="artifacts/model_releases/prospective_frozen_2025_v1.json"
POLICY="frozen-earlier-released-2025-v1"


def release_paths():
    return tuple(sorted(set((
        cal.seasonal.PROFILE_ARCHIVE,cal.occupancy.ARCHIVE,cal.reach.PARAMETERS,
        cal.midpoint.PARAMETERS,cal.empirical.ARCHIVE,cal.completed.SCALE_ARCHIVE,
        cal.economic.CE_SHAPE_ARCHIVE,cal.held.GHOST_TIMING_SHAPES,cal.variation.HAR_ARCHIVE,
        cal.terminal.FINE_ARCHIVE,cal.path.ATOM_ARCHIVE,cal.path.PARAMETERS,
        cal.contact.ATOMS,cal.contact.RELEASES,cal.competing.GROUP_ARCHIVE,
        cal.scheduled.GHOST_ARCHIVE,cal.scheduled.SOLID_ARCHIVE,
        cal.held.GHOST_HELD_ARCHIVE,cal.held.SOLID_HELD_ARCHIVE,cal.transition.ARCHIVE))))


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)


def file_sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def manifest_for(root, catalogue):
    """Bind every release asset and exact last earlier-only session objects."""
    def last(mapping):
        d=max(mapping)
        if d.year!=2025:
            raise ValueError("Candidate source must be 2025")
        return d
    dates=dict(seasonal=last(catalogue.profiles),contact_scale=last(catalogue.contact_scales),
               transition=last(catalogue.transition_releases))
    profile=catalogue.profiles[dates["seasonal"]]
    scale=catalogue.contact_scales[dates["contact_scale"]]
    tr=catalogue.transition_releases[dates["transition"]]
    if not tr.fits or any(not x.latest_training_session<x.session or x.session.year!=2025
                          for x in (*tr.fits,tr.profile,profile,scale)):
        raise ValueError("Invalid frozen session calibration chronology")
    body=dict(schema=1,policy=POLICY,first_possible_session=FIRST_SHADOW.isoformat(),
              source_sessions={k:d.isoformat() for k,d in dates.items()},
              training_through=dict(seasonal=profile.latest_training_session.isoformat(),
                  contact_scale=scale.latest_training_session.isoformat(),
                  transition=tr.profile.latest_training_session.isoformat()),
              assets={p:file_sha(Path(root)/p) for p in release_paths()},
              limitation="Unvalidated frozen prospective shadow candidate; no 2026 fitting or validation.")
    return dict(body,candidate_id=sha256(canonical(body).encode()).hexdigest())


def freeze(root):
    root=Path(root)
    c=cal.load_calibrations(root)
    m=manifest_for(root,c)
    # Validate all frozen component selections and rebinding using a synthetic
    # future clock only. This never opens a feed or grants activation.
    _session_for(c,m["candidate_id"],*(date.fromisoformat(m["source_sessions"][k])
        for k in ("seasonal","contact_scale","transition")),FIRST_SHADOW)
    path=root/MANIFEST
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=canonical(m)+"\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=m:
            raise ValueError("Existing frozen candidate differs; version separately")
    else:
        with path.open("x",encoding="utf-8") as f:
            f.write(payload)
    return m


@dataclass(frozen=True)
class ApprovedCandidate:
    catalogue: object
    candidate_id: str
    seasonal_source: date
    contact_source: date
    transition_source: date
    approved_from: date
    approved_until: date
    approval_reference: str

    def for_session(self,d):
        if type(d) is not date or not self.approved_from<=d<=self.approved_until or d<FIRST_SHADOW:
            raise ValueError("Session outside explicit shadow approval")
        return _session_for(self.catalogue,self.candidate_id,self.seasonal_source,
                            self.contact_source,self.transition_source,d)


def _session_for(c,candidate_id,seasonal_source,contact_source,transition_source,d):
    """Internal immutable projection; callers must enforce activation before feeds."""
    def frozen(values):
        return ProspectiveReleases(d,candidate_id,tuple(values))
    p=replace(c.profiles[seasonal_source],session=d)
    s=replace(c.contact_scales[contact_source],session=d)
    tr=c.transition_releases[transition_source]
    tr=replace(tr,profile=replace(tr.profile,session=d),
               fits=tuple(replace(x,session=d) for x in tr.fits))
    return cal.SessionCalibration(
        d,p,"prospective_shadow_unvalidated",s,
        frozen(c.occupancy),frozen(c.economic_shapes),frozen(c.held_shapes),
        frozen(c.har),frozen(c.fine),frozen(c.common_path),frozen(c.reach),c.empirical.reach,
        frozen(c.midpoint),c.empirical.midpoint,frozen(c.completed_laws),frozen(c.raw_competing),
        frozen(c.scheduled_midpoint),frozen(c.scheduled_bid),frozen(c.held_ghost),
        frozen(c.held_structural),c.empirical.archive_sha256,tr,candidate_id)


def load_approved(root,activation):
    """Activation is a local explicit operator gate, not cryptographic authorisation."""
    root=Path(root)
    if activation is None:
        raise PermissionError("Master Audit Part IV approval required")
    a=json.loads(Path(activation).read_text(encoding="utf-8"))
    expected={"schema","candidate_id","approval_reference","approved_from","approved_until",
              "mode","master_audit_part_iv_approved"}
    if (set(a)!=expected or a["schema"]!=1 or a["mode"]!="provisional_shadow"
            or a["master_audit_part_iv_approved"] is not True
            or not isinstance(a["approval_reference"],str) or not a["approval_reference"].strip()):
        raise PermissionError("Explicit Master Audit Part IV shadow approval required")
    start,end=(date.fromisoformat(a[k]) for k in ("approved_from","approved_until"))
    if not FIRST_SHADOW<=start<=end:
        raise PermissionError("Protected dates or invalid approval window")
    c=cal.load_calibrations(root)
    m=manifest_for(root,c)
    if json.loads((root/MANIFEST).read_text(encoding="utf-8"))!=m or a["candidate_id"]!=m["candidate_id"]:
        raise ValueError("Candidate identity or release integrity differs")
    s=m["source_sessions"]
    return ApprovedCandidate(c,m["candidate_id"],*(date.fromisoformat(s[k]) for k in
        ("seasonal","contact_scale","transition")),start,end,a["approval_reference"])