import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def original_manifest():
    from balatro_ai.experiments.learning import build_plan
    rows=build_plan(dict(num_envs=4,horizon=8),[1,2,3],1024,'base')
    for row in rows:
        row.update(status='completed',checkpoint_sha256='trusted',training_seconds=1.,timing_complete=True,
                   metrics=dict(quality_valid=True,wins=0,episodes=480,win_rate=0.,reach_ante4=row['prior']/10,
                                mean_ante=2.,mean_rounds=5.))
    return dict(status='completed',jobs=rows,validation_episodes_per_deck=32)


def test_continuation_keeps_two_finalists_all_seeds_and_equal_additional_budget():
    from balatro_ai.experiments.continuation import continuation_plan
    m=original_manifest();jobs=continuation_plan(m,1024,'extended')
    assert len(jobs)==6
    assert {j['seed'] for j in jobs}=={1,2,3}
    assert all(j['prior']==4. for j in jobs)
    assert all(j['updates']==64 and j['decisions']==2048 for j in jobs)
    assert all(j['source_run'].startswith('base-') and j['run'].startswith('extended-') for j in jobs)
    assert len({j['run'] for j in jobs})==6
    assert jobs==continuation_plan(m,1024,'extended')


def test_continuation_is_prespecified_winless_branch_not_unbounded_selection():
    from balatro_ai.experiments.continuation import continuation_plan
    m=original_manifest();m['jobs'][0]['metrics']['wins']=1
    with pytest.raises(ValueError,match='winless'):continuation_plan(m,1024,'extended')
    m=original_manifest();m['jobs'][0]['metrics']['quality_valid']=False
    with pytest.raises(ValueError,match='quality'):continuation_plan(m,1024,'extended')
    with pytest.raises(ValueError):continuation_plan(original_manifest(),1000,'extended')


def test_extension_cannot_overwrite_an_original_run_prefix():
    from balatro_ai.experiments.continuation import continuation_plan
    with pytest.raises(ValueError, match='original'):
        continuation_plan(original_manifest(),1024,'base')


@pytest.mark.parametrize('seed_count',[1,2])
def test_extension_requires_all_twelve_original_jobs_and_three_seeds(seed_count):
    from balatro_ai.experiments.continuation import continuation_plan
    original=original_manifest()
    original['jobs']=[job for job in original['jobs'] if job['seed']<=seed_count]
    with pytest.raises(ValueError, match='12|three'):
        continuation_plan(original,1024,'extended')


def test_extension_rejects_unequal_original_checkpoint_budgets():
    from balatro_ai.experiments.continuation import continuation_plan
    original=original_manifest()
    original['jobs'][0]['updates']+=1
    original['jobs'][0]['decisions']+=32
    with pytest.raises(ValueError, match='equal'):
        continuation_plan(original,1024,'extended')


def test_existing_checkpoint_requires_matching_continuation_origin(tmp_path):
    from balatro_ai.experiments import continuation as c
    job=c.continuation_plan(original_manifest(),1024,'extended')[0]
    root=tmp_path/'runs';source=root/job['source_run']/'checkpoints/latest.pt'
    source.parent.mkdir(parents=True);source.write_bytes(b'immutable original')
    job['source_checkpoint_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    directory=root/job['run'];ck=directory/'checkpoints/latest.pt'
    ck.parent.mkdir(parents=True);ck.write_bytes(b'unrelated checkpoint')
    with pytest.raises(ValueError,match='unbound'):
        c._lineage_checkpoint(root,directory,job,'protocol','experiments/extension/manifest.json')
    assert ck.read_bytes()==b'unrelated checkpoint' and source.read_bytes()==b'immutable original'
    ck.unlink()
    c._lineage_checkpoint(root,directory,job,'protocol','experiments/extension/manifest.json')
    assert ck.read_bytes()==source.read_bytes()
    c._lineage_checkpoint(root,directory,job,'protocol','experiments/extension/manifest.json')
    with pytest.raises(ValueError,match='binding'):
        c._lineage_checkpoint(root,directory,job,'protocol','experiments/different/manifest.json')
    source.write_bytes(b'changed original')
    with pytest.raises(ValueError,match='original'):
        c._lineage_checkpoint(root,directory,job,'protocol','experiments/extension/manifest.json')


def test_persisted_checkpoint_budget_and_completed_hash_are_verified(tmp_path):
    import torch
    from balatro_ai.experiments import continuation as c
    job=c.continuation_plan(original_manifest(),1024,'extended')[0]
    ck=tmp_path/'latest.pt'
    saved=dict(format_version=1,config=job['config'],model={'w':torch.tensor([1.])},
               progress=dict(update=job['source_updates'],steps=job['source_decisions']-1))
    torch.save(saved,ck)
    with pytest.raises(ValueError,match='decision'):
        c._checkpoint_progress(ck,job)
    saved['progress'].update(update=job['updates'],steps=job['decisions'])
    torch.save(saved,ck)
    job.update(status='completed',checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    assert c._checkpoint_progress(ck,job)['steps']==job['decisions']
    saved['model']['w'][0]=2.
    torch.save(saved,ck)
    with pytest.raises(ValueError,match='completed checkpoint'):
        c._checkpoint_progress(ck,job)


def test_resume_rechecks_immutable_job_fields_even_with_matching_fingerprint():
    from balatro_ai.experiments import continuation as c
    expected=c.continuation_plan(original_manifest(),1024,'extended')
    actual=copy.deepcopy(expected)
    actual[0].update(status='training',training_seconds=5.)
    c._validate_resume_jobs(expected,actual)
    actual[0]['source_checkpoint_sha256']='another-source'
    with pytest.raises(ValueError,match='identity'):
        c._validate_resume_jobs(expected,actual)
    with pytest.raises(ValueError,match='identity'):
        c._validate_resume_jobs(expected,copy.deepcopy(expected[:-1]))


def test_final_summary_cannot_drop_an_unfavorable_seed():
    from balatro_ai.experiments import continuation as c
    rows=c.continuation_plan(original_manifest(),1024,'extended')
    for row in rows:
        row.update(status='completed',metrics=dict(row['source_metrics']))
    assert len(c.summarize(rows)['arms'])==2
    with pytest.raises(ValueError,match='paired|seed'):
        c.summarize(rows[:-1])


def test_original_manifest_definition_is_bound_to_its_preregistered_fingerprint():
    from balatro_ai.experiments import continuation as c
    from balatro_ai.experiments.learning import PROTOCOL,SEED_SCHEMA,_fingerprint
    original=original_manifest()
    original.update(protocol=PROTOCOL,seed_schema=SEED_SCHEMA,source={'schema':3},validation_split='validation')
    fields=('seed','credit','prior','run','config','updates','decisions')
    identity={key:original[key] for key in ('protocol','seed_schema','source','validation_episodes_per_deck','validation_split')}
    identity['jobs']=[{key:job[key] for key in fields} for job in original['jobs']]
    original['fingerprint']=_fingerprint(identity)
    c._verify_original_manifest(original)
    original['jobs'][0]['config']['minibatch']=999
    with pytest.raises(ValueError,match='original.*identity'):
        c._verify_original_manifest(original)


@pytest.mark.parametrize('lost_parent_status',['training','pending'])
def test_driver_preserves_originals_rechecks_evidence_and_marks_lost_timing(monkeypatch,tmp_path,lost_parent_status):
    """Exercise orchestration with real checkpoint/evaluation files and simulated children."""
    import torch
    from balatro_ai.evaluation_utils import DECKS,SEED_SCHEMA,seed_for,summarize_cell
    from balatro_ai.experiments.learning import PROTOCOL,_fingerprint
    from balatro_ai.experiments import continuation as c
    root=tmp_path/'runs';original=original_manifest();source={'pinned':'test-source'}
    original.update(protocol=PROTOCOL,seed_schema=SEED_SCHEMA,source=source,validation_split='validation')
    for job in original['jobs']:
        ck=root/job['run']/'checkpoints/latest.pt';ck.parent.mkdir(parents=True)
        torch.save(dict(format_version=1,config=job['config'],model={'w':torch.tensor([float(job['seed'])])},
                        progress=dict(update=job['updates'],steps=job['decisions'])),ck)
        job['checkpoint_sha256']=hashlib.sha256(ck.read_bytes()).hexdigest()
    fields=('seed','credit','prior','run','config','updates','decisions')
    identity={key:original[key] for key in ('protocol','seed_schema','source','validation_episodes_per_deck','validation_split')}
    identity['jobs']=[{key:job[key] for key in fields} for job in original['jobs']]
    original['fingerprint']=_fingerprint(identity)
    original_path=tmp_path/'original.json';original_path.write_text(json.dumps(original))
    original_bytes=original_path.read_bytes()
    output=root/'experiments/extension/manifest.json'
    args=SimpleNamespace(from_manifest=str(original_path),decisions=1024,prefix='extended',
                         output=str(output),runs=str(root),eval_envs=16,eval_threads=1,eval_device='cpu')
    monkeypatch.setattr(c,'source_identity',lambda _:source)
    calls=[]

    def child(command,**kwargs):
        module=command[2];calls.append(module)
        directory=Path(command[command.index('--run')+1]);ck=directory/'checkpoints/latest.pt'
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        if module=='balatro_ai.train':
            remaining=int(command[command.index('--updates')+1]);cfg=saved['config']
            saved['progress']['update']+=remaining
            saved['progress']['steps']+=remaining*cfg['num_envs']*cfg['horizon']
            torch.save(saved,ck)
            c._save(directory/'latest.json',dict(saved['progress'],status='completed',stats={},
                                                train=dict(censored_episodes=0,episodes=10,wins=0)))
        else:
            assert module=='balatro_ai.evaluate'
            n=int(command[command.index('--episodes')+1]);eid='validation-'+directory.name
            rows=[dict(deck=d,stake=1,index=i,split='validation',seed=seed_for('validation',d,1,i),
                       reason='loss',won=False,truncated=False,ante=2,rounds=1) for d in DECKS for i in range(n)]
            cells=[summarize_cell(d,1,[r for r in rows if r['deck']==d]) for d in DECKS]
            result=dict(eval_id=eid,split='validation',stake=1,seed_schema=SEED_SCHEMA,
                        search_budget=0,search_simulations=0,checkpoint_update=saved['progress']['update'],
                        checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),quality_valid=True,
                        censored=0,episodes=len(rows),attempts=len(rows),wins=0,cells=cells,seconds=.1)
            c._save(directory/'evaluation.json',result)
            (directory/f'{eid}-episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(c.subprocess,'run',child)
    c.run(args)
    manifest=c._read(output)
    assert manifest['status']=='completed' and len(manifest['jobs'])==6
    assert calls.count('balatro_ai.train')==calls.count('balatro_ai.evaluate')==6
    assert all(j['metrics']['decisions']==2048 and j['updates']==64 for j in manifest['jobs'])
    # Simulate the parent losing its duration after the final child checkpoint was saved.
    manifest['jobs'][0].update(status=lost_parent_status,training_seconds=0.,timing_complete=True)
    c._save(output,manifest)
    c.run(args)
    recovered=c._read(output)
    assert recovered['jobs'][0]['metrics']['seconds'] is None
    assert recovered['jobs'][0]['metrics']['training_dps'] is None
    assert calls.count('balatro_ai.train')==6
    # A completed cached evaluation with the wrong checkpoint hash must be refreshed.
    job=recovered['jobs'][0];directory=root/job['run']
    evidence=c._read(directory/'evaluation.json');evidence['checkpoint_sha256']='stale'
    c._save(directory/'evaluation.json',evidence)
    c.run(args)
    assert calls.count('balatro_ai.evaluate')==7 and calls.count('balatro_ai.train')==6
    # A completed checkpoint itself may not be silently adopted/re-evaluated after replacement.
    ck=directory/'checkpoints/latest.pt';saved=torch.load(ck,map_location='cpu',weights_only=False)
    saved['model']['w'][0]+=1;torch.save(saved,ck)
    with pytest.raises(ValueError,match='completed checkpoint'):
        c.run(args)
    assert original_path.read_bytes()==original_bytes
    assert all(hashlib.sha256((root/j['run']/'checkpoints/latest.pt').read_bytes()).hexdigest()==j['checkpoint_sha256']
               for j in original['jobs'])
