"""Original executable held-risk monthly classifiers, not action policies."""
from dataclasses import dataclass
from datetime import date
import json
import numpy as np
from .adaptive_event_model import ReleasedSoftmax,frozen_table,probability_vector
from .adaptive_scheduled_release import RELEASE_DATES

BASE="artifacts/research_tables/sequential_entry/"
GHOST_HELD_ARCHIVE=BASE+"ghost_timing_forecast_releases.csv"
SOLID_HELD_ARCHIVE=BASE+"structural_timing_forecast_releases.csv"
GHOST_HELD_SHA="1549e03903e25f259fd02f9cbf68c4061453bbfa2197314bb76e41a48ddc1963"
SOLID_HELD_SHA="0d5591c5b2c381ac668aa58d7f57d03e9c46bb043e58a05fba3cf5c43adcd679"

GPRICE=("ret5","ret15","ret60","ret300","log_scale","log_rv300","log_range60","log_range300",
        "eff60","eff300","log_spread","log_activity60","log_activity300","clock","clock2",
        "log_energy_ratio","energy_ratio_available","approach")
SPRICE=("ret5","ret60","ret300","log_scale","log_range","efficiency","log_spread",
        "log_activity","clock","clock2","log_energy_ratio","energy_ratio_available","approach")
COMMON=("elapsed_s","remaining_s","delta_p","path_up","path_down","current_log_scale")
LEVELS=tuple(f"level_{i}" for i in range(7))
GHELD=GPRICE+COMMON+("current_eff60","current_log_spread")
SHELD=SPRICE+COMMON+("current_eff300","current_log_spread")
GGEOM=GHELD+("origin_gap","current_gap","centre_move","log_D_move","boundary_move",
              "relative_progress","prior_occupation",*LEVELS)
SGEOM=SHELD+("origin_gap","current_gap","centre_move","dispersion_move","relative_progress",
              "prior_occupation",*LEVELS)
SPECS={"ghost":{"Pooled":(),"Price":GHELD,"Geometry":GGEOM},
       "structural":{"Pooled":(),"Price":SHELD,"Geometry":SGEOM}}
CATEGORIES=("TARGET","STOP","NEITHER")


@dataclass(frozen=True)
class HeldRelease:
    track: str
    side: str
    scenario: str
    delay_ms: int | None
    effective: date
    latest_training_session: date
    training_sessions: int
    training_observations: int
    class_counts: tuple
    archive_sha256: str
    fits: tuple
    fit_ids: tuple

    def model(self,name):
        return next((v for k,v in self.fits if k==name),None)


def load_held_releases(path,track):
    if track not in SPECS:
        raise ValueError("Unknown held track")
    ghost=track=="ghost"
    digest=GHOST_HELD_SHA if ghost else SOLID_HELD_SHA
    f=frozen_table(path,digest)
    keys=["side","scenario","release"]+(["delay_ms"] if ghost else [])
    if len(f)!=(216 if ghost else 108) or f.duplicated(keys+["model"]).any():
        raise ValueError("Original held fit population differs")
    result=[]
    for key,g in f.groupby(keys,sort=True):
        side,scenario,release=key[:3]; delay=int(key[3]) if ghost else None
        d=date.fromisoformat(release)
        cols=["training_n","training_sessions","last_training_session","class_target","class_stop","class_neither"]
        meta=g[cols].drop_duplicates()
        if (len(meta)!=1 or set(g.model)!=set(SPECS[track]) or side not in ("long","short")
                or scenario not in ("quote","stress") or (ghost and delay not in (5000,15000))):
            raise ValueError("Malformed held release cohort")
        n,ns,latest,*counts=meta.iloc[0]
        latest=date.fromisoformat(latest)
        if (latest>=d or n<100 or ns<20 or min(counts)<30 or sum(counts)!=n
                or not g.fit_available.eq(True).all()):
            raise ValueError("Invalid original held readiness/training support")
        fits=[]; ids=[]
        for name,features in SPECS[track].items():
            row=g.loc[g.model.eq(name)].iloc[0]
            actual=() if not isinstance(row.features,str) else tuple(row.features.split("|"))
            if actual!=features:
                raise ValueError("Frozen held feature schema differs")
            a=json.loads(row.parameters)
            if name=="Pooled":
                if set(a)!={"mu","sd","logp"} or a["mu"] or a["sd"]:
                    raise ValueError("Invalid pooled fit")
                p=probability_vector(np.exp(a["logp"]))
                np.testing.assert_allclose(p,(np.asarray(counts)+1)/(n+3),atol=1e-12,rtol=0)
                model=ReleasedSoftmax((),(),(),(),tuple(a["logp"]))
            else:
                if set(a)!={"mu","sd","beta","intercept"}:
                    raise ValueError("Invalid held multinomial fit")
                model=ReleasedSoftmax(features,tuple(a["mu"]),tuple(a["sd"]),
                        tuple(tuple(v) for v in a["beta"]),tuple(a["intercept"]))
            fits.append((name,model))
            if not ghost:
                if not isinstance(row.fit_id,str) or len(row.fit_id)!=64:
                    raise ValueError("Missing structural fit identity")
                ids.append((name,row.fit_id))
        result.append(HeldRelease(track,side,scenario,delay,d,latest,int(ns),int(n),
                      tuple(map(int,counts)),digest,tuple(fits),tuple(ids)))
    expected={(s,a,d,l) for s in ("long","short") for a in ("quote","stress")
              for d in RELEASE_DATES for l in ((5000,15000) if ghost else (None,))}
    if {(r.side,r.scenario,r.effective,r.delay_ms) for r in result}!=expected:
        raise ValueError("Frozen held calendar differs")
    return tuple(result)

GHOST_TIMING_SHAPES=BASE+"ghost_timing_shape_releases.csv"
GHOST_TIMING_SHA="f8cffe8dc1818fe2e0b159261403be23ab36ef9bc0d8e0f8a7d32901c038baa6"


def load_held_ghost_shapes(path):
    """Own timing-study shape, not the generic ghost display release."""
    from .adaptive_occupancy import OccupancyRelease,LEVELS as QLEVELS
    f=frozen_table(path,GHOST_TIMING_SHA)
    result=[]
    for row in f.itertuples(index=False,name=None):
        d,l,ns,n,correction,*q=row
        d,l=date.fromisoformat(d),date.fromisoformat(l)
        m=tuple(float(correction*x) for x in q)
        if (l>=d or ns<1 or n<1000 or not np.isfinite(correction) or correction<=0
                or len(m)!=len(QLEVELS) or not np.isfinite(m).all()
                or tuple(sorted(m))!=m or m[0]>=m[-1]):
            raise ValueError("Malformed timing-specific ghost shape")
        result.append(OccupancyRelease(d,l,int(ns),int(n),GHOST_TIMING_SHA,m))
    if tuple(r.effective for r in result)!=RELEASE_DATES:
        raise ValueError("Frozen ghost timing shape calendar differs")
    return tuple(result)