"""Completed-contact coherent ordered joint and independent Fine terminal law."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from math import sqrt,isfinite
from .adaptive_contact_law import issue_contact
from .adaptive_clock import SessionClock
from .adaptive_features import scheduled_origin
from .adaptive_terminal_state import fine_variances
from .dynamic_distribution import TwoPieceStudentT
from .price_probability import PriceDistribution


@dataclass(frozen=True)
class ContactTerminalIssue:
    contact: object
    origin: object
    recross: object
    joint_variance: object
    fine_variance: object
    joint_status: str
    joint_probabilities: tuple | None
    fine_status: str
    fine_law: PriceDistribution | None

    categories=("no_recross","recross_without_terminal_penetration","terminal_penetration")
    horizon_s=900
    native_price="bid"
    point_units="price_points"

    @property
    def expiry_ms(self):
        return self.contact.origin_ms+900000


def joint_masses(q,p):
    if not all(isfinite(x) for x in (q,p)) or not 0<=p<=.5 or not p<=q<=1:
        raise ValueError("Terminal penetration must be a subset of recross")
    return (1-q,q-p,p)


def issue_contact_terminal(contact,origin,contact_releases,fine_releases):
    recross=issue_contact(contact,"recross",900,contact_releases)
    if (not scheduled_origin(SessionClock(contact.session),contact.origin_ms,60,900)
            or origin.session!=contact.session or origin.origin_ms!=contact.origin_ms
            or origin.profile!=contact.profile or abs(origin.native_bid-contact.price)>1e-8):
        raise ValueError("Completed contact and scheduled bid origin must coincide")
    if contact.initial*contact.direction!=int(contact.price>contact.level)-int(contact.price<contact.level):
        raise ValueError("Inconsistent initial contact side")
    values=fine_variances(origin,fine_releases if release_allowed(origin.session,fine_releases) else ())
    c=next(v for v in values if v.model=="C-SC")
    f=next(v for v in values if v.model=="Fine direct")
    masses=law=None
    if contact.initial==0:
        return ContactTerminalIssue(contact,origin,recross,c,f,"ineligible",None,"ineligible",None)
    fine_status=f.status
    # Original contact-terminal risk set begins with the June E0 release.
    if recross.release is None:
        fine_status="release_unavailable"
    elif f.status=="ready":
        if f.release.effective!=recross.release.effective:
            raise ValueError("Contact and Fine release calendars disagree")
        law=PriceDistribution(origin.native_bid,sqrt(f.variance),TwoPieceStudentT(f.release.df).freeze())
    status=recross.status if recross.status!="ready" else c.status
    if status=="ready":
        if c.release.effective!=recross.release.effective:
            raise ValueError("Contact and C-SC release calendars disagree")
        q=recross.probabilities[1]
        p=float(TwoPieceStudentT(c.release.df).cdf(-abs(contact.price-contact.level)/sqrt(c.variance)))
        masses=joint_masses(q,p)
    return ContactTerminalIssue(contact,origin,recross,c,f,status,masses,fine_status,law)