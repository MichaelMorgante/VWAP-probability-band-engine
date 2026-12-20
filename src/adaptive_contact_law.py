"""Released pooled E0 completed-contact ordered event atoms and coarse control."""
from .adaptive_release_policy import release_allowed
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from .adaptive_completed_contacts import SYSTEMS

BASE="artifacts/research_tables/stochastic_boundary/"
ATOMS=BASE+"contact_law_atoms.csv"
RELEASES=BASE+"contact_law_releases.csv"
ATOMS_SHA="0342f7ac9d7712c59a344fafbe016a235ef3bf22e1921e876e76198d26231890"
RELEASES_SHA="ce5cad776bfe2abb3b96d2ed40fb4da4f5d68196e46a72c7a7bfff0fbb328d28"
DATES=tuple(date.fromisoformat(x) for x in ("2025-06-02","2025-07-01","2025-08-01",
       "2025-09-02","2025-10-01","2025-11-03","2025-12-01"))
CAUSES={"recross":("recross",),"competition":("contacted","neighbour","ambiguous")}


@dataclass(frozen=True)
class ContactLawRelease:
    effective: date
    latest_training_session: date
    training_sessions: int
    training_paths: int
    system: str
    family: str
    operator: str
    atoms: tuple
    archive_identity: str

    def __post_init__(self):
        if (self.latest_training_session>=self.effective or self.training_sessions<40
                or self.training_paths<=0 or self.system not in SYSTEMS
                or self.operator not in ("ordered","coarse")
                or len(self.atoms)!=1+15*len(CAUSES[self.family])
                or not all(0<=x<=1 for x in self.atoms)
                or abs(sum(self.atoms)-1)>1e-12):
            raise ValueError("Malformed E0 law")

    def projection(self,horizon_s):
        if horizon_s not in (60,900):
            raise ValueError("Unsupported completed-contact horizon")
        j=len(CAUSES[self.family])
        k=horizon_s//60
        a=np.asarray(self.atoms[1:]).reshape(15,j)
        return (float(self.atoms[0]+a[k:].sum()),*map(float,a[:k].sum(axis=0)))


def _read(path,digest):
    raw=Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Frozen contact-law archive differs")
    return pd.read_csv(BytesIO(raw),float_precision="round_trip")


def load_contact_laws(atoms_path,releases_path):
    a,r=_read(atoms_path,ATOMS_SHA),_read(releases_path,RELEASES_SHA)
    keys=["release","system","family","operator"]
    a=a.loc[a.state.eq("all")]
    r=r.loc[r.state.eq("all")]
    if len(r)!=56 or r.duplicated(keys).any():
        raise ValueError("Frozen pooled release population differs")
    records=[]
    for row in r.itertuples(index=False):
        d,l=date.fromisoformat(row.release),date.fromisoformat(row.latest)
        g=a.loc[a.release.eq(row.release)&a.system.eq(row.system)&a.family.eq(row.family)&a.operator.eq(row.operator)].sort_values("atom")
        n=1+15*len(CAUSES[row.family])
        if (not row.ready or not np.array_equal(g.atom.to_numpy(),np.arange(n))
                or g["count"].sum()!=row.n or (g["count"]<0).any()
                or not np.allclose(g.probability,g["count"]/row.n,atol=1e-12,rtol=0)):
            raise ValueError("Frozen E0 atom population differs")
        records.append(ContactLawRelease(d,l,int(row.sessions),int(row.n),row.system,row.family,row.operator,
                       tuple(g.probability),ATOMS_SHA+":"+RELEASES_SHA))
    if set(x.effective for x in records)!=set(DATES):
        raise ValueError("Frozen E0 release dates differ")
    return tuple(records)


@dataclass(frozen=True)
class ContactForecast:
    contact: object
    family: str
    operator: str
    horizon_s: int
    release: ContactLawRelease | None
    status: str
    probabilities: tuple | None

    @property
    def expiry_ms(self):
        return self.contact.origin_ms+1000*self.horizon_s

    @property
    def causes(self):
        return ("none",*CAUSES[self.family])


def issue_contact(contact,family,horizon_s,releases,*,operator="ordered"):
    if family not in CAUSES or horizon_s not in (60,900) or operator not in ("ordered","coarse"):
        raise ValueError("Unsupported E0 query")
    r=max((r for r in releases if release_allowed(contact.session,releases) and r.effective<=contact.session
           and r.system==contact.system and r.family==family and r.operator==operator),
          key=lambda r:r.effective,default=None)
    eligible=contact.initial!=0 if family=="recross" else contact.pair_eligible
    status="ineligible" if not eligible else ("release_unavailable" if r is None else "ready")
    return ContactForecast(contact,family,operator,horizon_s,r,status,r.projection(horizon_s) if status=="ready" else None)