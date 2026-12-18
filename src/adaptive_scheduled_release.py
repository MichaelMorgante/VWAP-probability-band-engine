"""Earlier-effective scheduled symmetric first-event fits for native clocks."""
from dataclasses import dataclass
from datetime import date
from math import log
import numpy as np
from .adaptive_event_model import ReleasedSoftmax,frozen_table,probability_vector
from .adaptive_features import CONTEXT,OWN

BASE="artifacts/research_tables/adaptive_architecture/"
GHOST_ARCHIVE=BASE+"ghost_forecast_monthly_parameters.csv"
SOLID_ARCHIVE=BASE+"structural_forecast_monthly_parameters.csv"
GHOST_SHA="9060cd554747251902267acdf323d6eb009f302d0c358f67029003f2b579861b"
SOLID_SHA="fe7de26ef51acc2d0f52dbf7eb6417b8e7fec3cc2116c844b263a91248a4c129"
RELEASE_DATES=tuple(date.fromisoformat(x) for x in ("2025-04-03","2025-05-01","2025-06-02",
            "2025-07-01","2025-08-01","2025-09-02","2025-10-01","2025-11-03","2025-12-01"))
GHOST_MODELS=("m60_H60_5s","m10_H60_5s","m20_H60_5s","m30_H60_5s","m120_H60_5s",
              "m60_H300_5s","m60_H60_1s","m60_H60_3s")
SOLID_MODELS=("RMS5","RMS15","RMS30")
RETAINED={"midpoint":("m60_H60_5s","m30_H60_5s","m60_H300_5s","m60_H60_3s"),
          "bid":("RMS15","RMS30")}


@dataclass(frozen=True)
class ScheduledRelease:
    native_price: str
    effective: date
    latest_training_session: date
    training_sessions: int
    training_origins: int
    archive_sha256: str
    pooled: tuple
    models: tuple

    def model(self,name):
        return next((m for key,m in self.models if key==name),None)


def load_scheduled_releases(path,native_price):
    if native_price not in RETAINED:
        raise ValueError("Unknown native event track")
    names=GHOST_MODELS if native_price=="midpoint" else SOLID_MODELS
    digest=GHOST_SHA if native_price=="midpoint" else SOLID_SHA
    f=frozen_table(path,digest)
    if f.duplicated(["refit_date","model","feature","category"]).any():
        raise ValueError("Duplicate event parameters")
    result=[]
    for release,g in f.groupby("refit_date",sort=True):
        d=date.fromisoformat(release)
        meta=g[["latest_training_session","training_sessions","training_observations"]].drop_duplicates()
        if len(meta)!=1:
            raise ValueError("Inconsistent scheduled training cohort")
        latest,ns,n=meta.iloc[0]
        latest=date.fromisoformat(latest)
        if latest>=d or ns<1 or n<=0 or set(g.model)!={"Earlier rate","Price context",*names}:
            raise ValueError("Malformed earlier scheduled release")
        p=g.loc[g.model.eq("Earlier rate")].sort_values("category")
        if len(p)!=3 or not np.array_equal(p.category,[0,1,2]) or not p.feature.eq("pooled").all():
            raise ValueError("Invalid pooled release")
        base=probability_vector(p.value)
        if min(base)<=0:
            raise ValueError("Invalid smoothed offset")
        fits=[]
        for model in ("Price context",*names):
            cols=CONTEXT if model=="Price context" else CONTEXT+tuple(model+"__"+c for c in OWN)
            q=g.loc[g.model.eq(model)]
            if len(q)!=2*(len(cols)+1) or set(q.feature)!={"intercept",*cols}:
                raise ValueError("Unexpected original feature schema")
            mu=[]; sd=[]; beta=[]; intercept=None
            for c in ("intercept",*cols):
                z=q.loc[q.feature.eq(c)].sort_values("category")
                if (not np.array_equal(z.category,[1,2]) or z["mean"].nunique()!=1
                        or z.sd.nunique()!=1):
                    raise ValueError("Inconsistent baseline-logit parameter rows")
                b=(0.,*map(float,z.value))
                m=float(z["mean"].iloc[0]); scale=float(z.sd.iloc[0])
                if c=="intercept":
                    if (m,scale)!=(0.,1.):
                        raise ValueError("Invalid intercept transform")
                    intercept=tuple(log(a)+v for a,v in zip(base,b))
                else:
                    mu.append(m); sd.append(scale); beta.append(b)
            fits.append((model,ReleasedSoftmax(cols,tuple(mu),tuple(sd),tuple(beta),intercept)))
        result.append(ScheduledRelease(native_price,d,latest,int(ns),int(n),digest,base,tuple(fits)))
    if tuple(r.effective for r in result)!=RELEASE_DATES:
        raise ValueError("Frozen scheduled release calendar differs")
    return tuple(result)