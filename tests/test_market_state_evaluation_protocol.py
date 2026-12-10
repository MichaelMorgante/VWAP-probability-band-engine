import json
import numpy as np
import pandas as pd
import pytest
from src.market_state_evaluation_protocol import (family_intervals,contexts,COMMON,
    promotion_screens,read_partition,permitted_paths,admitted_frame,source_hash,KEYS)
from src.market_state_scale import _bootstrap_counts


def test_joint_family_matches_direct_simultaneous_oracle():
    dates=pd.bdate_range('2025-01-02',periods=32).strftime('%Y-%m-%d').tolist()
    rng=np.random.default_rng(827); rows=[]; losses=[]; counts=[]
    task='Directional reach'; cs=contexts(task)
    for i,(h,s,ch,e) in enumerate(cs):
        count=rng.integers(1,20,len(dates)); count[3]=0
        # A zero-support context must be present, not silently discarded.
        if i==3: count[:]=0
        values={m:count*rng.uniform(.03,.8,len(dates)) for m in ('U-I','U-H','L-I','L-H')}
        for m,v in values.items():
            for d,c,l in zip(dates,count,v): rows.append(dict(track='canonical',session_date=d,task=task,view='All minutes',horizon=h,boundary_system=s,contact_horizon=ch,event_family=e,model=m,observations=c,loss_sum=l))
        for a,b in COMMON: losses.append(values[a]-values[b]); counts.append(count)
    out=family_intervals(pd.DataFrame(rows),{'canonical':dates},specs=[('Common-path factors',task,'All minutes',COMMON)])
    assert len(out)==len(cs)*len(COMMON)*3
    loss=np.array(losses).T; count=np.array(counts).T; total=count.sum(0)
    point=np.divide(loss.sum(0),total,out=np.full(len(total),np.nan),where=total>0)
    for block,w in _bootstrap_counts(len(dates),2000,42).items():
        denominator=w@count; boot=np.divide(w@loss,denominator,out=np.full((2000,len(total)),np.nan),where=denominator>0)
        se=boot.std(0,ddof=1); valid=np.isfinite(se)&(se>0)&((count>0).sum(0)>=max(10,2*block))
        half=np.full(len(total),np.nan); half[valid]=np.quantile(np.max(np.abs((boot[:,valid]-point[valid])/se[valid]),axis=1),.95)*se[valid]
        q=out.loc[out.block.eq(block)].reset_index(drop=True)
        np.testing.assert_allclose(q.delta_loss,point,equal_nan=True)
        np.testing.assert_allclose(q.lower,point-half,equal_nan=True)
        np.testing.assert_allclose(q.upper,point+half,equal_nan=True)
        assert q.iloc[-1].conclusion=='inconclusive support'
    # Missing calendar row must fail closed, even if it has zero observations.
    with pytest.raises(ValueError,match='Missing score row'):
        family_intervals(pd.DataFrame(rows).iloc[1:],{'canonical':dates},specs=[('Common-path factors',task,'All minutes',COMMON)])
    corrupted=pd.DataFrame(rows); corrupted.loc[0,'observations']+=1
    with pytest.raises(AssertionError):
        family_intervals(corrupted,{'canonical':dates},specs=[('Common-path factors',task,'All minutes',COMMON)])


def test_screens_use_only_principal_all_minutes():
    rows=[]
    for track in ('canonical','extended'):
        for a,b in [('M-H','M-I'),*COMMON]:
            for view in ('All minutes','M15 grid','Between grid'):
                rows.append(dict(track=track,task='Terminal CRPS',view=view,horizon=1,boundary_system='Displacement',contact_horizon=0,event_family='',
                    block=10,family='Marginal scale' if a=='M-H' else 'Common-path factors',candidate=a,benchmark=b,conclusion='candidate' if view=='All minutes' else 'benchmark'))
    q=pd.DataFrame(rows)
    assert promotion_screens(q).screen_pass.all()
    q.loc[q.track.eq('extended')&q.view.eq('All minutes')&q.candidate.eq('L-H')&q.benchmark.eq('U-H'),'conclusion']='benchmark'
    p=promotion_screens(q).set_index('screen')
    assert bool(p.loc['Scale','screen_pass']) and not bool(p.loc['Level weighting','screen_pass'])
    q.loc[q.track.eq('extended')&q.view.eq('All minutes')&q.candidate.eq('M-H'),'conclusion']='benchmark'
    assert not promotion_screens(q).screen_pass.any()


def test_no_authorisation_stops_before_path_access(monkeypatch,tmp_path):
    from src import market_state_evaluation_protocol as p
    def forbidden(*a,**k): raise AssertionError('Unexpected filesystem access')
    monkeypatch.setattr(p,'permitted_paths',forbidden)
    with pytest.raises(ValueError,match='No evaluation access approval'):
        read_partition(tmp_path,{},tmp_path,tmp_path,{})
    with pytest.raises(ValueError,match='Protected scope'):
        read_partition(tmp_path,{'evaluation_access_authorised':True,'protected_partition_access_authorised':True},tmp_path,tmp_path,{})
    with pytest.raises(ValueError,match='not admitted'):
        admitted_frame(pd.DataFrame())


def test_full_year_manifest_rejected_before_price_hash(monkeypatch,tmp_path):
    from src import market_state_evaluation_protocol as p
    admission={}
    for kind in ('raw','validated'):
        label='synthetic_'+kind; folder=tmp_path/kind/label; folder.mkdir(parents=True)
        admission[kind+'_label']=label
        for suffix in ('csv','json'):
            path=folder/f'{label}.{suffix}'; admission[kind+'_'+suffix+'_path']=str(path)
    # These are synthetic manifests, not any actual 2026 files. No CSV exists.
    open(admission['raw_json_path'],'w').write(json.dumps({'requested_start':'2026-01-01T00:00Z','requested_end_exclusive':'2027-01-01T00:00Z'}))
    open(admission['validated_json_path'],'w').write('{}')
    monkeypatch.setattr(p,'verify_freeze',lambda *a: None)
    def forbidden(*a,**k): raise AssertionError('Unexpected data hash')
    monkeypatch.setattr(p,'digest',forbidden)
    with pytest.raises(ValueError,match='Wrong acquisition bounds'):
        read_partition(tmp_path,{'admission':admission},tmp_path/'raw',tmp_path/'validated',{})
    admission['raw_csv_path']=str(tmp_path/'other.csv')
    with pytest.raises(ValueError,match='allowlist'):
        permitted_paths(tmp_path/'raw',tmp_path/'validated',admission)


def test_source_hash_normalises_cell_source_and_ignores_outputs():
    a={'cells':[{'cell_type':'code','source':['x=1\n','x'],'outputs':[1]}]}
    b={'cells':[{'cell_type':'code','source':'x=1\nx','outputs':[]}]}
    assert source_hash(a)==source_hash(b)
    b['cells'][0]['source']='x=2\nx'; assert source_hash(a)!=source_hash(b)

@pytest.mark.parametrize('start,end,raw_first,raw_last,error', [
    ('07:00', '07:00', '07:00', '06:59', None),
    ('00:00', '00:00', '07:00', '06:59', 'Wrong acquisition bounds'),
    ('00:00', '07:00', '07:00', '06:59', 'Wrong acquisition bounds'),
    ('07:00', '00:00', '07:00', '06:59', 'Wrong acquisition bounds'),
    ('07:00', 'full-year', '07:00', '06:59', 'Wrong acquisition bounds'),
    ('07:00', '07:00', '06:59', '06:59', 'Raw clock outside admission'),
    ('07:00', '07:00', '07:00', '07:00', 'Raw clock outside admission'),
])
def test_broker_clock_partition_admission(monkeypatch, tmp_path, start, end,
                                          raw_first, raw_last, error):
    from pathlib import Path
    from src import market_state_evaluation_protocol as p
    from src import research_dataset_registry as registry

    admission = {}
    for kind in ('raw', 'validated'):
        label = 'synthetic_' + kind
        folder = tmp_path / kind / label
        folder.mkdir(parents=True)
        admission[kind + '_label'] = label
        for suffix in ('csv', 'json'):
            admission[kind + '_' + suffix + '_path'] = str(folder / f'{label}.{suffix}')

    source = dict(provider='MetaTrader5', broker_company='FTMO Global Markets Ltd',
                  broker_server='FTMO-Server')
    raw_times = pd.to_datetime([f'2026-01-01T{raw_first}:00Z',
                                f'2026-07-01T{raw_last}:00Z'], utc=True)
    corrected = raw_times - pd.to_timedelta([2, 3], unit='h')
    frame = pd.DataFrame(dict(datetime=corrected.strftime('%Y-%m-%dT%H:%M:%SZ'),
                              mt5_time_raw=[int(t.timestamp()) for t in raw_times],
                              open=[100., 101.], high=[101., 102.],
                              low=[99., 100.], close=[100., 101.], tick_volume=[10, 10]))
    validated_csv = Path(admission['validated_csv_path'])
    frame.to_csv(validated_csv, index=False)
    admission['raw_sha256'] = 'a' * 64
    admission['validated_sha256'] = p.digest(validated_csv)

    raw = dict(symbol='US100.cash', timeframe='M1', rows=2, source=source,
               dataset_label=admission['raw_label'], filename=admission['raw_label']+'.csv',
               sha256=admission['raw_sha256'], dataset_id='sha256:'+admission['raw_sha256'],
               requested_start=f'2026-01-01T{start}:00Z',
               requested_end_exclusive=('2027-01-01T07:00:00Z' if end=='full-year'
                                        else f'2026-07-01T{end}:00Z'))
    val = dict(symbol='US100.cash', timeframe='M1', rows=2,
               broker_server='FTMO-Server', sha256=admission['validated_sha256'],
               dataset_id='sha256:'+admission['validated_sha256'],
               source_sha256=raw['sha256'], source_dataset_id=raw['dataset_id'],
               structural_integrity_passed=True, timestamp_correction_applied=True,
               raw_timestamps_preserved=True)
    for kind, manifest in [('raw', raw), ('validated', val)]:
        path = Path(admission[kind+'_json_path'])
        path.write_text(json.dumps(manifest), encoding='utf-8')
        admission[kind+'_manifest_sha256'] = p.digest(path)

    monkeypatch.setattr(p, 'verify_freeze', lambda *args: None)
    calls = []

    def verify_synthetic_raw(path):
        assert path == Path(admission['raw_csv_path']).parent
        calls.append(path)
        return dict(sha256=raw['sha256'], rows=2)

    def forbidden(*args, **kwargs):
        raise AssertionError('Incorrect manifest reached price access or hashing')

    if error == 'Wrong acquisition bounds':
        monkeypatch.setattr(p, 'digest', forbidden)
        monkeypatch.setattr(registry, 'verify_raw_dataset', forbidden)
        monkeypatch.setattr(pd, 'read_csv', forbidden)
    else:
        monkeypatch.setattr(registry, 'verify_raw_dataset', verify_synthetic_raw)

    args = (tmp_path, {'admission': admission}, tmp_path/'raw',
            tmp_path/'validated', source)
    if error:
        with pytest.raises(ValueError, match=error):
            read_partition(*args)
    else:
        result = admitted_frame(read_partition(*args))
        assert len(calls) == 1
        assert len(result) == 2
        assert result.index.tz_convert('America/New_York').strftime('%Y-%m-%d %H:%M').tolist() == [
            '2026-01-01 00:00', '2026-06-30 23:59']