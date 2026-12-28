"""Issued M5 features only. One immutable discovery checkpoint per session."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.entry_population import origins,calendar
from scripts.entry_pair_archive import checkpoint
from scripts.strategy_support import digest
from src.adaptive_replay import AdaptiveReplay,native_quotes
from src.adaptive_executable_risk import STRESS,SignedPayoffLaw
from src.price_probability import PriceDistribution


def stamp(release,day):
    if release is None:
        return "none"
    if not release.latest_training_session < release.effective <= day:
        raise ValueError("Noncausal forecast release")
    return release.effective.isoformat()


def project(f,day,t):
    if (f.session,f.origin_ms,f.age_limit_s)!=(day,t,5):
        raise ValueError("Forecast clock")
    row=dict(origin=int(t),terminal="outside_domain",risk=f.executable_status,
             path_release="none",event_release="none",event="absent")
    terminal=f.bid_terminal
    if terminal is not None:
        x=terminal.m5
        if x.expiry_ms!=t+300000 or x.origin.session!=day:
            raise ValueError("Terminal deadline")
        row.update(terminal=x.status,path_release=stamp(x.release,day))
        if x.ready:
            law=x.require_law()
            bid=float(x.origin.native_bid)
            q=[float(law.ppf(p))-bid for p in (.05,.5,.95)]
            if not q[0]<=q[1]<=q[2] or q[0]==q[2]:
                raise ValueError("Terminal scale")
            row.update(bid=bid,scale=float(law.scale),q05=q[0],q50=q[1],q95=q[2],
                       shape=(q[2]+q[0]-2*q[1])/(q[2]-q[0]))
    issues=[x for x in f.scheduled if x.origin.price_context.native_price=="bid"]
    target={"Price context":"price","RMS15":"solid"}
    for label,col in target.items():
        x,=[a for a in issues if a.model==label]
        if (x.origin.session!=day or x.origin.origin_ms!=t or x.expiry_ms!=t+300000
                or x.origin.price_context.target_distance!=25):
            raise ValueError("Event definition")
        rel=stamp(x.release,day)
        if col=="solid" and (row["event"],row["event_release"])!=(x.status,rel):
            raise ValueError("Unmatched scheduled issues")
        row.update(event=x.status,event_release=rel)
        if x.status=="ready":
            p=np.array(x.probabilities,float)
            if p.shape!=(3,) or not (p>=0).all() or abs(p.sum()-1)>1e-8:
                raise ValueError("Event simplex")
            row[col+"_hit"]=float(p[1]+p[2])
            row[col+"_tilt"]=float(p[1]-p[2])
    if f.executable:
        x,=[a for a in f.executable if a.scenario==STRESS]
        if x.expiry_ms!=t+300000 or x.context.session!=day:
            raise ValueError("Risk origin")
        row["risk"]=x.status
        if x.ready:
            if row["terminal"]!="ready" or stamp(x.path.release,day)!=row["path_release"]:
                raise ValueError("Risk without terminal")
            spread=float(x.context.spread)
            row["spread"]=spread
            for side in ("long","short"):
                base=x.require_law(side)
                law=base.law
                if not np.isclose(law.location,-STRESS.proxy_cost(spread),rtol=0,atol=1e-10):
                    raise ValueError("Cost mismatch")
                adjusted=PriceDistribution(law.location+STRESS.fee,law.scale,law.distribution)
                downside=SignedPayoffLaw(side,base.model,adjusted).downside()
                row[side+"_loss"]=float(downside.loss_probability)
                row[side+"_es"]=float(downside.lower_expected_shortfall)
    return row


def extract(cal,quotes,bars,times,batch=60000):
    if cal.session.year!=2025 or getattr(cal,"candidate_id",None) is not None:
        raise ValueError("Historical calibration only")
    wanted=set(times)
    out=[]
    engine=AdaptiveReplay(cal,quotes,bars,age_limit_s=5)
    for u in engine.run(times[-1],batch_ms=batch):
        t=u.timestamp_ms
        if t not in wanted:
            continue
        if (u.issuance_mode!="validated_archive" or u.candidate_id is not None
                or u.forecasts is None):
            raise ValueError("Unexpected source")
        out.append(project(u.forecasts,cal.session,t))
    if [r["origin"] for r in out]!=list(times):
        raise ValueError("Incomplete issuance grid")
    return out


def collect(probe=True):
    from scripts.run_adaptive_archive import ROOT,archive_inputs,model_id,M1_HASH
    from scripts.build_adaptive_seasonality import admitted_inventory,digest as sha
    if not __debug__ or type(probe) is not bool:
        raise ValueError("Explicit mode and enabled checks required")
    tab=ROOT/"artifacts/research_tables/strategy_research"
    roles=calendar()
    pd.testing.assert_frame_equal(roles,pd.read_csv(tab/"entry_calendar.csv"),check_dtype=False)
    dates=roles.loc[roles.role.eq("discovery"),"session"].tolist()
    if len(dates)!=111 or dates!=sorted(set(dates)) or any(date.fromisoformat(d).year!=2025 for d in dates):
        raise ValueError("Wrong population")
    days=dates[20:]
    if probe:
        days=[days[0],days[-1]]
    inv=admitted_inventory()
    version=model_id()
    hashes={k:sha(ROOT/"scripts"/(k+".py")) for k in
            ("entry_forecast_panel","entry_population","entry_pair_archive",
             "build_adaptive_seasonality","run_adaptive_archive","strategy_support")}
    folder=Path.home()/"vwap-research-local"/"entry-issued-m5-v1"
    folder.mkdir(parents=True,exist_ok=True)
    parts=[]
    for i,d in enumerate(days,1):
        day=date.fromisoformat(d)
        grid=origins(day)
        source=f'archive:{inv.at[d,"utc_sha256"]}:{M1_HASH}'
        cfg=dict(day=d,source=source,age=5,model=version,code=hashes,grid=grid)
        key=digest(cfg)
        path=folder/(key+".json")
        existed=path.exists()
        def compute():
            cal,ms,bid,ask,bars,observed=archive_inputs(day)
            if observed!=source or cal.session!=day:
                raise ValueError("Archive mismatch")
            return extract(cal,native_quotes(ms,bid,ask),bars,grid)
        x=checkpoint(path,cfg,compute)
        if x.origin.tolist()!=grid:
            raise ValueError("Cached grid mismatch")
        parts.append(x.assign(session=d,run_id=key))
        print(i,len(days),d,"reused" if existed else "saved",flush=True)
    return pd.concat(parts,ignore_index=True)