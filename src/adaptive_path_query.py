"""One issued common empirical path law: no independent event or endpoint fits."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .adaptive_path_release import DISTANCES, HORIZONS, PathRelease, immutable, path_at
from .adaptive_terminal_state import BidOriginFeatures, positive

CUTS = (15,30,45,60,300,900)


@dataclass(frozen=True)
class PathQueries:
    release: PathRelease

    def _events(self, distance):
        return self.release.events[:,DISTANCES.index(distance),:]

    def first_event(self, distance, cut_s):
        """Exclusive (survival, upper-first, lower-first, ambiguous-first)."""
        if cut_s not in CUTS:
            raise ValueError("Unsupported first-event cutoff")
        _,_,cause,delay,*_=self._events(distance).T
        event=np.where((cause>0)&(delay<cut_s),cause,0).astype(int)
        return tuple(np.bincount(event,minlength=4)/len(event))

    def reach(self, distance, horizon_s):
        """Inclusive reach, lower/upper/both; these are not exclusive causes."""
        if horizon_s not in (60,900):
            raise ValueError("Reach supported only at 60 and 900 seconds")
        start=4 if horizon_s==60 else 6
        l,u=self._events(distance)[:,start:start+2].T
        return float(l.mean()),float(u.mean()),float((l*u).mean())

    @cached_property
    def _tensors(self):
        tensors=[]
        for d in DISTANCES:
            z0,z1,cause,delay,*_=self._events(d).T
            e=np.zeros(len(z0),dtype=int)
            hit=cause>0
            e[hit]=1+6*(cause[hit].astype(int)-1)+np.searchsorted(CUTS[:-1],delay[hit],side="right")
            ix=(3*z0.astype(int)+z1.astype(int))*19+e
            tensors.append(immutable(np.bincount(ix,minlength=171).reshape(3,3,19)/len(ix)))
        return tuple(tensors)

    def joint_tensor(self, distance):
        """Axes: zone60, zone900, original 19-category first event at 900."""
        return self._tensors[DISTANCES.index(distance)]

    def terminal_event(self, distance, horizon_s):
        tensor=self.joint_tensor(distance)
        if horizon_s==900:
            return immutable(tensor.sum(axis=0))
        if horizon_s!=60:
            raise ValueError("Terminal/event joint supports 60 or 900 seconds")
        p=np.zeros((3,19))
        for j,col in enumerate(tensor.sum(axis=1).T):
            k=j if j==0 or (j-1)%6<4 else 0
            p[:,k]+=col
        return immutable(p)


@dataclass(frozen=True)
class IssuedPath:
    origin: BidOriginFeatures
    release: PathRelease | None
    status: str

    target="common_native_bid_terminal_and_ordered_path"
    horizon_s=900

    @property
    def expiry_ms(self):
        return self.origin.origin_ms+900000

    @property
    def ready(self):
        return self.status=="ready"

    def joint_endpoint_masses(self, partitions):
        """Joint absolute-price bins at distinct supported horizons, with tails.

        partitions: ordered iterable of (horizon_s, finite ordered boundaries).
        Axis order follows the input. Every count uses one original path row.
        """
        if not self.ready:
            raise ValueError(f"Path law unavailable: {self.status}")
        parts=tuple(partitions)
        if not 2<=len(parts)<=3 or len({h for h,_ in parts})!=len(parts):
            raise ValueError("Two or three distinct common-path horizons required")
        indices=[]; shape=[]
        for h,edges in parts:
            if h not in HORIZONS:
                raise ValueError("Unsupported endpoint horizon")
            b=np.asarray(tuple(edges),dtype=float)
            if not np.isfinite(b).all() or b.ndim!=1 or (np.diff(b)<0).any():
                raise ValueError("Finite ordered boundaries required")
            prices=self.origin.native_bid+self.origin.base_m1*self.release.atoms_at(h)
            indices.append(np.searchsorted(b,prices,side="left"))
            shape.append(len(b)+1)
        flat=np.ravel_multi_index(tuple(indices),tuple(shape))
        return immutable(np.bincount(flat,minlength=int(np.prod(shape))).reshape(shape)/len(flat))

    def require_queries(self):
        if not self.ready:
            raise ValueError(f"Path law unavailable: {self.status}")
        return PathQueries(self.release)


def issue_path(origin, releases):
    release=path_at(origin.session,releases)
    status=("release_unavailable" if release is None else
            "state_unavailable" if not origin.path_ready else "ready")
    if status=="ready" and not positive(origin.base_m1):
        raise ValueError("Ready path requires original positive M1 scale")
    return IssuedPath(origin,release,status)