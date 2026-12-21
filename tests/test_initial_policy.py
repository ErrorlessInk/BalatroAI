"""Initial-policy controls must preserve the frozen E2 source and its paired evidence."""
import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import pytest
import torch

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, summarize_cell
from balatro_ai.experiments.learning import PROTOCOL, _fingerprint, build_plan


def module():
    assert importlib.util.find_spec('balatro_ai.experiments.initial_policy') is not None, 'initial-policy control is missing'
    return importlib.import_module('balatro_ai.experiments.initial_policy')


def original_manifest():
    cfg = json.loads(Path('configs/smoke.json').read_text())
    jobs = build_plan(cfg, [1, 2, 3], 128, 'original')
    identity = dict(protocol=PROTOCOL, seed_schema=SEED_SCHEMA,
                    source=dict(python_sha256={'train.py': 'frozen'}, native_sha256={'native': 'frozen'},
                                schema=dict(schema_version=3, action_version=2, global_dim=1092,
                                            entity_count=96, entity_dim=56, candidate_dim=32,
                                            candidates=24, center_count=324, tactical_phase=1)),
                    validation_episodes_per_deck=32, validation_split='validation', jobs=copy.deepcopy(jobs))
    for job in jobs:
        job.update(status='completed', checkpoint_sha256='source-checkpoint', eval_id='validation-source',
                   metrics=dict(quality_valid=True, wins=0, episodes=480, win_rate=0.,
                                reach_ante4=.2 if job['credit']=='macro' else .1,
                                mean_ante=2., mean_rounds=5.))
    return dict(identity, fingerprint=_fingerprint(identity), jobs=jobs, status='completed')


def refingerprint(original):
    fields = ('seed', 'credit', 'prior', 'run', 'config', 'updates', 'decisions')
    identity = {k:original[k] for k in ('protocol', 'seed_schema', 'source',
                                      'validation_episodes_per_deck', 'validation_split')}
    identity['jobs'] = [{k:j[k] for k in fields} for j in original['jobs']]
    original['fingerprint'] = _fingerprint(identity)


def test_initial_plan_has_six_paired_controls_without_editing_original():
    m = module(); original = original_manifest(); before = copy.deepcopy(original)
    jobs = m.initial_plan(original, 'initial')
    assert len(jobs) == 6
    assert {(j['seed'], j['prior']) for j in jobs} == {(1,.7),(1,4.),(2,.7),(2,4.),(3,.7),(3,4.)}
    assert len({j['run'] for j in jobs}) == 6
    assert all(j['updates'] == j['decisions'] == 0 for j in jobs)
    for job in jobs:
        sources = [j for j in original['jobs'] if (j['seed'],j['prior']) == (job['seed'],job['prior'])]
        assert set(job['trained_runs']) == {j['run'] for j in sources}
        assert job['config'] == next(j['config'] for j in sources if j['credit']=='primitive')
    assert original == before


@pytest.mark.parametrize('change', ['missing_seed', 'unfinished', 'unequal_budget', 'changed_config', 'edited_fingerprint'])
def test_initial_plan_rejects_incomplete_or_unpaired_original(change):
    m=module(); original=original_manifest()
    if change=='missing_seed': original['jobs']=[j for j in original['jobs'] if j['seed']!=3]
    elif change=='unfinished': original['jobs'][0]['status']='training'
    elif change=='unequal_budget':
        original['jobs'][0]['updates']+=1;original['jobs'][0]['decisions']+=16
    elif change=='changed_config': original['jobs'][0]['config']['width']=64
    else: original['jobs'][0]['config']['width']=64
    if change!='edited_fingerprint': refingerprint(original)
    with pytest.raises(ValueError): m.initial_plan(original, 'initial')


def test_original_manifest_hash_and_parse_use_one_atomic_read():
    m=module(); original=original_manifest(); payload=json.dumps(original).encode()
    class ReplacedFile:
        def __init__(self): self.first=True
        def read_bytes(self):
            value=payload if self.first else b'{"replaced":true}'
            self.first=False
            return value
    parsed, digest=m.read_original(ReplacedFile())
    assert parsed==original
    assert digest==hashlib.sha256(payload).hexdigest()


def test_core_or_native_change_is_rejected_before_creating_controls():
    m=module(); cfg=original_manifest()['jobs'][0]['config']
    source=m.source_identity(cfg)
    m.require_source(source,cfg)
    for field in ('python_sha256','native_sha256','schema'):
        changed=copy.deepcopy(source);changed[field]={}
        with pytest.raises(ValueError,match='source|native|schema'): m.require_source(changed,cfg)


def test_new_outputs_cannot_alias_original_evidence(tmp_path):
    m=module(); original=original_manifest(); root=tmp_path/'runs'; source=tmp_path/'original.json'
    source.write_text(json.dumps(original)); before=source.read_bytes()
    jobs=m.initial_plan(original,'initial')
    with pytest.raises(ValueError,match='original'):
        m.check_paths(original,jobs,root,source,source)
    with pytest.raises(ValueError,match='original'):
        m.check_paths(original,jobs,root,source,root/original['jobs'][0]['run']/'evaluation.json')
    with pytest.raises(ValueError,match='original'):
        m.initial_plan(original,'original')
    assert source.read_bytes()==before


def test_unbound_checkpoint_and_foreign_origin_are_never_adopted(tmp_path):
    m=module(); job=m.initial_plan(original_manifest(),'initial')[0]
    directory=tmp_path/job['run'];ck=directory/'checkpoints/latest.pt'
    ck.parent.mkdir(parents=True);ck.write_bytes(b'unrelated checkpoint')
    with pytest.raises(ValueError,match='unbound'):
        m.bind_origin(directory,job,'protocol-hash','owner','original-hash')
    assert ck.read_bytes()==b'unrelated checkpoint'
    ck.unlink();ck.parent.rmdir()
    m.bind_origin(directory,job,'protocol-hash','owner','original-hash')
    m.bind_origin(directory,job,'protocol-hash','owner','original-hash')
    with pytest.raises(ValueError,match='binding'):
        m.bind_origin(directory,job,'other-hash','owner','original-hash')


def test_checkpoint_requires_exact_zero_budget_config_schema_and_persisted_hash(tmp_path):
    m=module();original=original_manifest();job=m.initial_plan(original,'initial')[0]
    schema=original['source']['schema'];path=tmp_path/'latest.pt'
    saved=dict(format_version=1,config=job['config'],schema=schema,
               progress=dict(update=0,steps=0),model={'w':torch.tensor([1.])})
    torch.save(saved,path)
    sha,progress=m.check_checkpoint(path,job,schema)
    assert progress['steps']==progress['update']==0
    job['checkpoint_sha256']=sha
    saved['model']['w'][0]=2.;torch.save(saved,path)
    with pytest.raises(ValueError,match='checkpoint.*changed|hash'):
        m.check_checkpoint(path,job,schema)
    job.pop('checkpoint_sha256');saved['progress']['steps']=1;torch.save(saved,path)
    with pytest.raises(ValueError,match='zero|budget'):m.check_checkpoint(path,job,schema)
    saved['progress']['steps']=0;saved['config']=dict(job['config'],seed=999);torch.save(saved,path)
    with pytest.raises(ValueError,match='config'):m.check_checkpoint(path,job,schema)
    saved['config']=job['config'];saved['schema']=dict(schema,global_dim=1008);torch.save(saved,path)
    with pytest.raises(ValueError,match='schema'):m.check_checkpoint(path,job,schema)


def test_exact_initialization_rejects_a_different_torch_or_python_runtime(tmp_path):
    m=module();original=original_manifest();job=m.initial_plan(original,'initial')[0]
    schema=original['source']['schema'];path=tmp_path/'latest.pt'
    saved=dict(format_version=1,config=job['config'],schema=schema,
               progress=dict(update=0,steps=0),model={'w':torch.tensor([1.])},
               python=platform.python_version(),torch_version=str(torch.__version__))
    torch.save(saved,path)
    m.check_checkpoint(path,job,schema,require_runtime=True)
    for key in ('python','torch_version'):
        changed=dict(saved);changed[key]='different runtime';torch.save(changed,path)
        with pytest.raises(ValueError,match='runtime'):
            m.check_checkpoint(path,job,schema,require_runtime=True)


def write_evaluation(directory, sha='initial-sha', update=0):
    directory.mkdir(exist_ok=True,parents=True)
    rows=[dict(deck=d,stake=1,index=i,seed=seed_for('validation',d,1,i),split='validation',
               reason='loss',won=False,ante=1,rounds=0) for d in DECKS for i in range(32)]
    result=dict(eval_id='validation-initial',split='validation',stake=1,seed_schema=SEED_SCHEMA,
                checkpoint_update=update,checkpoint_sha256=sha,search_budget=0,
                episodes=480,attempts=480,censored=0,wins=0,quality_valid=True,
                cells=[summarize_cell(d,1,[r for r in rows if r['deck']==d]) for d in DECKS])
    (directory/'evaluation.json').write_text(json.dumps(result))
    (directory/'validation-initial-episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return result,rows


@pytest.mark.parametrize('mutation', [dict(checkpoint_sha256='trained-sha'),dict(checkpoint_update=64),
                                     dict(split='test'),dict(search_budget=16)])
def test_initial_evaluation_rejects_trained_other_or_search_cache(tmp_path,mutation):
    m=module();result,_=write_evaluation(tmp_path)
    _,rows,identity=m.read_evaluation(tmp_path,0,32,'initial-sha')
    assert len(rows)==480 and identity['eval_id']=='validation-initial'
    (tmp_path/'evaluation.json').write_text(json.dumps({**result,**mutation}))
    with pytest.raises(ValueError,match='validation'):
        m.read_evaluation(tmp_path,0,32,'initial-sha')


def test_initial_evaluation_checks_every_seed_and_completed_artifact_hash(tmp_path):
    m=module();result,rows=write_evaluation(tmp_path)
    _,_,identity=m.read_evaluation(tmp_path,0,32,'initial-sha')
    rows[0]['seed']='TRAINING_SEED'
    (tmp_path/'validation-initial-episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='validation'):
        m.read_evaluation(tmp_path,0,32,'initial-sha')
    write_evaluation(tmp_path)
    (tmp_path/'evaluation.json').write_text(json.dumps(result,indent=2))
    with pytest.raises(ValueError,match='changed|binding'):
        m.read_evaluation(tmp_path,0,32,'initial-sha',identity)


def write_trained_artifacts(original,root):
    for job in original['jobs']:
        directory=root/job['run'];ck=directory/'checkpoints/latest.pt';ck.parent.mkdir(parents=True)
        torch.save(dict(format_version=1,config=job['config'],schema=original['source']['schema'],
                        progress=dict(update=job['updates'],steps=job['decisions']),
                        model={'w':torch.tensor([1.])},python=platform.python_version(),
                        torch_version=str(torch.__version__)),ck)
        job['checkpoint_sha256']=hashlib.sha256(ck.read_bytes()).hexdigest()
        write_evaluation(directory,job['checkpoint_sha256'],job['updates'])
        job['eval_id']='validation-initial'
        job['metrics'].update(reach_ante4=0.,mean_ante=1.,mean_rounds=0.)
        (directory/'latest.json').write_text(json.dumps(dict(status='completed',update=job['updates'],
                                                            steps=job['decisions'],stats={})))


def test_original_metrics_are_verified_against_read_only_checkpoint_and_evaluation_files(tmp_path):
    m=module();original=original_manifest();root=tmp_path/'runs'
    write_trained_artifacts(original,root)
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    assert len(m.trained_evidence(original,root))==12
    assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}==before
    original['jobs'][0]['metrics']['mean_ante']=99.
    with pytest.raises(ValueError,match='original metrics'):
        m.trained_evidence(original,root)


def test_paired_differences_keep_each_trained_seed_and_do_not_select_a_new_arm():
    m=module();original=original_manifest();jobs=m.initial_plan(original,'initial')
    for j in jobs:
        j.update(status='completed',checkpoint_sha256='initial',
                 metrics=dict(quality_valid=True,wins=0,episodes=480,win_rate=0.,
                              reach_ante4=.3,mean_ante=1.,mean_rounds=4.))
    report=m.paired_summary(original,jobs)
    assert len(report['pairs'])==12 and len(report['arms'])==4
    assert 'selected' not in report and 'finalists' not in report
    for pair in report['pairs']:
        assert pair['delta']['mean_ante']==1. and pair['delta']['mean_rounds']==1.
        assert pair['delta']['reach_ante4']==pytest.approx(-.1 if pair['credit']=='macro' else -.2)
    with pytest.raises(ValueError,match='six|6|pair'):m.paired_summary(original,jobs[:-1])


def test_resume_rejects_edited_jobs_even_with_unchanged_fingerprint():
    m=module();jobs=m.initial_plan(original_manifest(),'initial');actual=copy.deepcopy(jobs)
    actual[0].update(status='validating',checkpoint_sha256='initial')
    m.validate_resume_jobs(jobs,actual)
    actual[0]['config']['seed']=999
    with pytest.raises(ValueError,match='identity'):m.validate_resume_jobs(jobs,actual)


def test_real_train_cli_creates_zero_update_checkpoint_and_resume_reuses_it(tmp_path):
    m=module();original=original_manifest();job=m.initial_plan(original,'initial')[0]
    source=m.source_identity(job['config']);directory=tmp_path/'runs'/job['run']
    destination=tmp_path/'experiment/manifest.json';destination.parent.mkdir()
    manifest=dict(jobs=[job],source=source,fingerprint='test-protocol',original_sha256='original-hash')
    m.bind_origin(directory,job,manifest['fingerprint'],'experiment/manifest.json',manifest['original_sha256'])
    checkpoint,latest=m.initialize_control(directory,job,manifest,destination)
    before=checkpoint.read_bytes()
    assert latest['update']==latest['steps']==0 and latest['status']=='completed'
    assert job['checkpoint_sha256']==hashlib.sha256(before).hexdigest()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['optimizer']['state']=={} and saved['config']==job['config']
    checkpoint,_=m.initialize_control(directory,job,manifest,destination)
    assert checkpoint.read_bytes()==before


def test_driver_resume_keeps_all_six_bindings_and_originals_unchanged(tmp_path,monkeypatch):
    m=module();original=original_manifest();root=tmp_path/'runs'
    original['source']=m.source_identity(original['jobs'][0]['config']);refingerprint(original)
    write_trained_artifacts(original,root)
    source=root/'experiments/original/manifest.json';source.parent.mkdir(parents=True)
    source.write_text(json.dumps(original))
    source_files=[source,*[p for j in original['jobs'] for p in (root/j['run']).rglob('*') if p.is_file()]]
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    children=[]
    def child(command,**kwargs):
        # Exercise the real driver and artifacts; replace only costly external
        # 15x32 evaluations. A separate test executes the actual zero-update CLI.
        children.append(command)
        directory=Path(command[command.index('--run')+1])
        if command[2]=='balatro_ai.train':
            assert command[-2:]==['--updates','0'] and '--resume' not in command
            cfg=json.loads(Path(command[command.index('--config')+1]).read_text())
            ck=directory/'checkpoints/latest.pt';ck.parent.mkdir()
            torch.save(dict(format_version=1,config=cfg,schema=original['source']['schema'],
                            progress=dict(update=0,steps=0),model={'w':torch.tensor([float(len(children))])},
                            python=platform.python_version(),torch_version=str(torch.__version__)),ck)
            (directory/'latest.json').write_text(json.dumps(dict(status='completed',update=0,steps=0,stats={})))
        else:
            assert command[2]=='balatro_ai.evaluate' and '--all-decks' in command
            assert command[command.index('--split')+1]=='validation' and command[command.index('--episodes')+1]=='32'
            ck=Path(command[command.index('--checkpoint')+1])
            write_evaluation(directory,hashlib.sha256(ck.read_bytes()).hexdigest())
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(m.subprocess,'run',child)
    args=SimpleNamespace(from_manifest=str(source),prefix='initial',runs=str(root),
                         output=str(root/'experiments/initial/manifest.json'),eval_envs=32,eval_threads=4,eval_device='cpu')
    report=m.run(args)
    manifest=json.loads(Path(args.output).read_text())
    assert len(children)==12 and len(manifest['jobs'])==6 and len(report['pairs'])==12
    assert all(j['status']=='completed' and j['metrics']['decisions']==0 for j in manifest['jobs'])
    assert manifest['original_sha256']==before[source]
    hashes={j['run']:j['checkpoint_sha256'] for j in manifest['jobs']}
    assert m.run(args)==report and len(children)==12
    assert {j['run']:j['checkpoint_sha256'] for j in json.loads(Path(args.output).read_text())['jobs']}==hashes
    assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}==before
    args.eval_envs=16
    with pytest.raises(ValueError,match='binding'):m.run(args)
    assert len(children)==12
