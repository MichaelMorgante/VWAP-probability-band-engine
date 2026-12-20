"""Immutable released multinomial probability operators (no fit or label input)."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from math import isfinite
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def frozen_table(path, expected_sha):
    raw=Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(raw).hexdigest()!=expected_sha:
        raise ValueError(f"Frozen release differs: {path}")
    return pd.read_csv(BytesIO(raw),float_precision="round_trip")


@dataclass(frozen=True)
class ReleasedSoftmax:
    """All three columns in declared cause order; fixed offsets included."""
    features: tuple
    centre: tuple
    scale: tuple
    coefficients: tuple
    intercept: tuple

    def __post_init__(self):
        n=len(self.features)
        b=np.asarray(self.coefficients,float).reshape(n,3)
        if (len(set(self.features))!=n or len(self.centre)!=n or len(self.scale)!=n
                or len(self.intercept)!=3 or not all(isfinite(x) for x in
                  (*self.centre,*self.scale,*self.intercept,*b.ravel()))
                or any(x<=0 for x in self.scale)):
            raise ValueError("Invalid released multinomial parameters")
        # Tuples rather than mutable ndarray views.
        object.__setattr__(self,"coefficients",tuple(tuple(map(float,row)) for row in b))

    def log_probabilities(self,values):
        x=np.asarray(values,dtype=float)
        if x.shape!=(len(self.features),) or not np.isfinite(x).all():
            raise ValueError("Finite ordered released feature vector required")
        z=(x-np.asarray(self.centre))/np.asarray(self.scale)
        b=np.asarray(self.coefficients).reshape(len(x),3)
        eta=np.asarray(self.intercept)+z@b
        if not np.isfinite(eta).all():
            raise ValueError("Nonfinite released event logits")
        return tuple(map(float,eta-logsumexp(eta)))

    def probabilities(self,values):
        return tuple(map(float,np.exp(self.log_probabilities(values))))


def probability_vector(values):
    p=tuple(map(float,values))
    if len(p)!=3 or any(not isfinite(x) or not 0<=x<=1 for x in p) or abs(sum(p)-1)>1e-12:
        raise ValueError("Invalid three-cause probability mass")
    return p


def conditional_direction(probabilities):
    """For none/up/down or none/continuation/rejection only."""
    if probabilities is None:
        return None
    _,a,b=probability_vector(probabilities)
    return (a/(a+b),b/(a+b)) if a+b>0 else None