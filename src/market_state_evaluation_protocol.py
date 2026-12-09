"""Research-only admission and simultaneous chronological inference."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.market_state_scale import paired_scale_intervals

BASE = 'd3f6a25f789a36f0953155fc1427ba5bb344701c'
ART = 'artifacts/research_tables/market_regime'
PROPOSAL = ART + '/chronological_evaluation_proposal.md'
PROVENANCE = ART + '/chronological_evaluation_provenance.json'
FREEZE = ART + '/chronological_executable_specification.json'
NOTEBOOK = 'notebooks/market_regime_chronological_evaluation.ipynb'
VIEWS = ('All minutes', 'M15 grid', 'Between grid')
SYSTEMS = ('Structural VWAP', 'Descriptive occupancy')
CANDIDATES = ('M-I', 'M-H', 'U-I', 'U-H', 'L-I', 'L-H')
TRACKS = ('canonical', 'extended')
MARGINAL = (('M-H', 'M-I'),)
COMMON = (('U-H','U-I'), ('L-H','L-I'), ('L-I','U-I'), ('L-H','U-H'))
CROSS = (('U-I','M-I'), ('U-H','M-H'))
D_NAMES = ('Historical mean','Efficiency','Controls','Persistence','Full direction','Deterioration')
V_NAMES = ('Historical mean','Volatility level','Volatility dynamics','Volatility + structure')
D_PAIRS = tuple(zip(D_NAMES[1:], D_NAMES[:-1]))
V_PAIRS = tuple(zip(V_NAMES[1:], V_NAMES[:-1])) + (('Volatility level','Zero mean'),)
RV_PAIRS = (('Local H15','Seasonal historical'),('Local H15','Inherited base scale'))
RESPONSE_PAIRS = (('R0','Terminal'),('R1','Terminal'),('R1','R0'))
EVENT_PAIRS = (('E1','E0'),)
EVENT_FAMILIES = ('Persistence exit','Strict close recross','Neighbour competition')
KEYS = ['track','session_date','task','view','horizon','boundary_system','contact_horizon','event_family','model']
CONTEXT = KEYS[4:8]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True).strip()


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source_hash(notebook):
    cells = [{'cell_type':c['cell_type'],'source':''.join(c['source'])} for c in notebook['cells']]
    return hashlib.sha256(json.dumps(cells, sort_keys=True, separators=(',',':'), ensure_ascii=False).encode()).hexdigest()


def git_blob(root, ref, path):
    return git(root,'rev-parse',f'{ref}:{path}')


def check_bound(root):
    """Reconfirm the immutable development dependencies without opening prices."""
    for path, sha in ((PROPOSAL,'8d6b3187e484c0023da14e79764fb1ae359e7561'),
                      (PROVENANCE,'42068d1407ac9a5b28b102ee0a4c02315c4e79de')):
        require(git_blob(root,'HEAD',path)==sha, f'Changed bound artifact: {path}')
        require(git(root,'hash-object','--path='+path,path)==sha, f'Changed working file: {path}')
    p=json.loads((root/PROVENANCE).read_text(encoding='utf-8'))
    for path, sha in {**p['source_and_test_blobs'],**p['historical_artifact_blobs'],**{k:v['git_blob'] for k,v in p['notebooks'].items()}}.items():
        require(git_blob(root,'HEAD',path)==sha and git(root,'hash-object','--path='+path,path)==sha, f'Changed inherited source: {path}')
    return p


def verify_freeze(root, approval):
    """An operator-supplied approval is necessary, never inferred from a freeze."""
    require(approval.get('evaluation_access_authorised') is True, 'No evaluation access approval')
    require(approval.get('protected_partition_access_authorised') is False, 'Protected scope forbidden')
    require(approval.get('partition') == '2026-01-01/2026-07-01', 'Wrong partition')
    require(git(root,'status','--porcelain')=='', 'Clean worktree required')
    require(git(root,'rev-parse','HEAD')==approval.get('approved_freeze_commit'), 'Wrong approved freeze commit')
    require(git_blob(root,'HEAD',FREEZE)==approval.get('approved_freeze_blob'), 'Wrong approved freeze blob')
    f=json.loads((root/FREEZE).read_text(encoding='utf-8'))
    require(f['evaluation_access_authorised'] is False and f['protected_partition_access_authorised'] is False, 'Invalid freeze status')
    require(f['executable_evaluation_notebook_bound'] is True, 'Incomplete freeze')
    check_bound(root)
    for path, sha in f['bound_blobs'].items():
        require(git_blob(root,'HEAD',path)==sha and git(root,'hash-object','--path='+path,path)==sha, f'Freeze mismatch: {path}')
    require(source_hash(json.loads((root/NOTEBOOK).read_text(encoding='utf-8')))==f['notebook_cell_source_sha256'], 'Notebook source changed')
    return f


def permitted_paths(raw_dir, validated_dir, admission):
    """Exact external manifest paths only; never glob, scan or inspect other files."""
    import re
    paths={}
    for kind, base in [('raw',raw_dir),('validated',validated_dir)]:
        label=admission[kind+'_label']
        require(isinstance(label,str) and re.fullmatch(r'[A-Za-z0-9_-]+',label) is not None, 'Invalid dataset label')
        directory=Path(base)/label
        for suffix in ('csv','json'):
            p=directory/f'{label}.{suffix}'
            allowed=Path(admission[kind+'_'+suffix+'_path'])
            require(allowed.is_absolute() and p.absolute()==allowed, 'Path not in explicit allowlist')
            # No symlink/junction indirection or alternate path aliases.
            require(p.resolve()==p.absolute(), 'Dataset path redirects')
            paths[kind+'_'+suffix]=p
    require(len(set(paths.values()))==4, 'Dataset aliases')
    return paths


def validate_manifest_pair(raw, val, admission, *, start, end, canonical_source):
    """Validate declared acquisition bounds and provenance before any price hash/read."""
    def stamp(x):
        t=pd.Timestamp(x)
        require(t.tzinfo is not None, 'Acquisition bounds must have explicit timezone')
        return t.tz_convert('UTC')
    require(stamp(raw['requested_start'])==stamp(start) and stamp(raw['requested_end_exclusive'])==stamp(end), 'Wrong acquisition bounds')
    for m, label in ((raw,admission['raw_label']),(val,admission['validated_label'])):
        require(m['symbol']=='US100.cash' and m['timeframe']=='M1', 'Wrong instrument/timeframe')
        require(m['sha256']==admission['raw_sha256' if m is raw else 'validated_sha256'], 'Unapproved data identity')
        require(m['dataset_id']=='sha256:'+m['sha256'], 'Invalid dataset identity')
    require(raw['dataset_label']==admission['raw_label'] and raw['filename']==admission['raw_label']+'.csv', 'Raw label mismatch')
    require(val['source_sha256']==raw['sha256'] and val['source_dataset_id']==raw['dataset_id'], 'Source identity mismatch')
    require(all(val[k] is True for k in ('structural_integrity_passed','timestamp_correction_applied','raw_timestamps_preserved')), 'Unvalidated data')
    require(val['broker_server']==raw['source']['broker_server']==canonical_source['broker_server']=='FTMO-Server', 'Broker mismatch')
    for k in ('provider','broker_company'):
        require(raw['source'][k]==canonical_source[k], 'Acquisition source mismatch')


_ADMISSION_SEAL = object()

@dataclass(frozen=True)
class AdmittedPartition:
    frame: pd.DataFrame
    identities: dict
    seal: object


def admitted_frame(value):
    require(isinstance(value,AdmittedPartition) and value.seal is _ADMISSION_SEAL, 'Partition not admitted by frozen loader')
    return value.frame


def read_partition(root, approval, raw_dir, validated_dir, canonical_source):
    """Only callable after explicit approval of exact freeze and file allowlist."""
    from src.research_dataset_registry import verify_raw_dataset
    from src.research_data_diagnostics import ftmo_us100_utc_from_raw
    from src.research_sessions import validate_timestamp_index
    verify_freeze(root,approval)
    admission=approval['admission']
    paths=permitted_paths(raw_dir,validated_dir,admission)
    raw=json.loads(paths['raw_json'].read_text(encoding='utf-8'))
    val=json.loads(paths['validated_json'].read_text(encoding='utf-8'))
    validate_manifest_pair(raw,val,admission,start='2026-01-01T00:00:00Z',end='2026-07-01T00:00:00Z',canonical_source=canonical_source)
    for k in ('raw','validated'):
        require(digest(paths[k+'_json'])==admission[k+'_manifest_sha256'], 'Manifest hash mismatch')
    # The exact named, bounded, manifest-approved files alone may now be opened.
    require(digest(paths['validated_csv'])==admission['validated_sha256'], 'Validated hash mismatch')
    verified=verify_raw_dataset(paths['raw_csv'].parent)
    require(verified['sha256']==admission['raw_sha256'], 'Raw hash mismatch')
    columns=['datetime','mt5_time_raw','open','high','low','close','tick_volume']
    f=pd.read_csv(paths['validated_csv'],usecols=columns)
    f['datetime']=pd.to_datetime(f.datetime,utc=True,errors='raise')
    ix=validate_timestamp_index(f.datetime)
    require(len(f)==val['rows']==verified['rows'], 'Dataset row count mismatch')
    require(pd.DatetimeIndex(ftmo_us100_utc_from_raw(f.mt5_time_raw)).equals(ix), 'Timestamp correction mismatch')
    raw_clock=pd.to_datetime(f.mt5_time_raw,unit='s',utc=True)
    local=ix.tz_convert('America/New_York').strftime('%Y-%m-%d')
    require(((raw_clock>=pd.Timestamp('2026-01-01T00:00Z')) & (raw_clock<pd.Timestamp('2026-07-01T00:00Z'))).all(), 'Raw clock outside admission')
    require(((local>='2026-01-01') & (local<'2026-07-01')).all(), 'Local date outside admission')
    a=f[['open','high','low','close','tick_volume']].to_numpy(float)
    require(np.isfinite(a).all() and (a[:,:4]>0).all() and (a[:,4]>0).all(), 'Invalid OHLCV')
    require((a[:,1]>=np.maximum(a[:,0],a[:,3])).all() and (a[:,2]<=np.minimum(a[:,0],a[:,3])).all(), 'Invalid extrema')
    return AdmittedPartition(f.set_index('datetime',drop=False),dict(admission),_ADMISSION_SEAL)


def contexts(task):
    if task.startswith('Terminal ' ) and task!='Terminal response':
        return [(h,'Displacement',0,'') for h in (1,15)]
    if task in ('Directional terminal','Directional reach','Zone RPS','Zone Brier'):
        return [(h,s,0,'') for h in (1,15) for s in SYSTEMS]
    if task in ('Directional response','Log variance MSE','QLIKE','RV MSE'):
        return [(15,'Displacement',0,'')]
    if task=='Terminal response':
        return [(h,s,ch,'Terminal response') for ch in (1,15) for s in SYSTEMS for h in (1,15)]
    if task in ('Cause or survival','First event time and cause'):
        return [(h,s,ch,e) for ch in (1,15) for s in SYSTEMS for e in EVENT_FAMILIES
                for h in ((1,15) if task=='Cause or survival' else (15,))]
    raise ValueError(f'Unknown task: {task}')


def family_specs():
    for task in ('Terminal CRPS','Terminal pinball','Terminal NLL','Directional terminal','Directional reach','Zone RPS','Zone Brier'):
        for view in VIEWS:
            yield 'Marginal scale',task,view,MARGINAL
            if task!='Terminal NLL':
                yield 'Common-path factors',task,view,COMMON
                yield 'Cross-law diagnostic',task,view,CROSS
    for task,pairs in [('Directional response',D_PAIRS),('Log variance MSE',V_PAIRS),('QLIKE',RV_PAIRS),('RV MSE',RV_PAIRS)]:
        for view in VIEWS:
            yield 'Diagnostic',task,view,pairs
    for task,pairs in [('Terminal response',RESPONSE_PAIRS),('Cause or survival',EVENT_PAIRS),('First event time and cause',EVENT_PAIRS)]:
        yield 'Interaction',task,'All minutes',pairs


def family_intervals(scores, calendars, *, specs=None, replications=2000, seed=42):
    """Encode contexts as model identities, one dummy horizon per exact family.

    Inherited paired_scale_intervals then makes ONE simultaneous maximum over
    every declared context and contrast, with shared circular session draws.
    Zero-support contexts are explicit rather than silently dropping a family.
    """
    require(not scores.duplicated(KEYS).any(), 'Duplicate session score key')
    require(set(scores.track).issubset(calendars), 'Unknown score track')
    require(np.isfinite(scores.loss_sum).all() and scores.observations.ge(0).all(), 'Invalid finite score')
    draws={}; out=[]
    for family,task,view,pairs in (family_specs() if specs is None else specs):
        cs=contexts(task); required_models=set(m for p in pairs for m in p)
        for track,dates in calendars.items():
            dates=list(dates)
            require(dates==sorted(set(dates)) and len(dates)>0, 'Invalid complete calendar')
            g=scores.loc[scores.track.eq(track)&scores.task.eq(task)&scores.view.eq(view)]
            require(g.session_date.isin(dates).all(), 'Score outside complete calendar')
            blocks=[]; contrast_ids=[]; lookup={}
            for i,c in enumerate(cs):
                q=g
                for k,v in zip(CONTEXT,c): q=q.loc[q[k].eq(v)]
                for m in sorted(required_models):
                    z=q.loc[q.model.eq(m)].set_index('session_date')[['observations','loss_sum']]
                    # Producers must emit each model for every scoring date,
                    # including zero rows. This detects missing model outputs.
                    require(set(z.index)==set(dates), f'Missing score row: {track}/{task}/{view}/{c}/{m}')
                    z=z.reindex(dates)
                    require((z.loc[z.observations.eq(0),'loss_sum']==0).all(), 'Nonzero loss at zero support')
                    ident=f'{i}:{m}'; lookup[ident]=(c,m)
                    blocks.append(z.assign(track=track,task=task,horizon=0,model=ident,
                        nonoverlap_n=z.observations,nonoverlap_loss_sum=z.loss_sum).reset_index(names='session_date'))
                contrast_ids.extend((f'{i}:{a}',f'{i}:{b}') for a,b in pairs)
            result=paired_scale_intervals(pd.concat(blocks,ignore_index=True),{track:dates},contrast_ids,
                                          replications=replications,seed=seed,draws=draws)
            cc=[lookup[v][0] for v in result.candidate]
            result[CONTEXT]=pd.DataFrame(cc,index=result.index)
            result['candidate']=[lookup[v][1] for v in result.candidate]
            result['benchmark']=[lookup[v][1] for v in result.benchmark]
            result['family']=family; result['view']=view
            result=result.drop(columns='nonoverlap_delta')
            out.append(result)
    return pd.concat(out,ignore_index=True)


def promotion_screens(intervals):
    p=intervals.loc[intervals.block.eq(10)&intervals.view.eq('All minutes')&
                    intervals.family.isin(['Marginal scale','Common-path factors'])]
    results=[]
    for screen,pairs in [('Scale',MARGINAL+COMMON[:2]),('Level weighting',COMMON[2:])]:
        q=p.loc[[tuple(v) in pairs for v in p[['candidate','benchmark']].to_numpy()]]
        require(set(q.track)==set(TRACKS), 'Both tracks required')
        key=['family','task',*CONTEXT,'candidate','benchmark']
        require(not q.duplicated(['track',*key]).any(), 'Duplicate screen context')
        table=q.pivot(index=key,columns='track',values='conclusion')
        require(table.notna().all().all(), 'Incomplete track comparison')
        favourable=int(table.eq('candidate').all(axis=1).sum())
        adverse=int(q.conclusion.eq('benchmark').sum())
        results.append(dict(screen=screen,replicated_favourable=favourable,adverse_contrasts=adverse,
                            screen_pass=bool(favourable and not adverse)))
    return pd.DataFrame(results)