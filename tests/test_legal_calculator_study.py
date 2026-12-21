import copy
import json
from argparse import Namespace
from pathlib import Path
import shutil

import pytest
import torch

from balatro_ai.checkpoint import model_from_config, save_checkpoint, load_model_checkpoint
from balatro_ai.env import NativeEnv
from balatro_ai.model import to_tensors


def study():
    from balatro_ai.experiments import legal_calculators
    return legal_calculators


def test_factorial_has_paired_seeds_and_equal_actual_budget_without_changing_inputs():
    base=dict(num_envs=8,horizon=4,width=32,layers=1,heads=4)
    old=copy.deepcopy(base)
    jobs=study().build_jobs(base,[9,11],64,'a'*64,12345)
    assert base==old
    assert len(jobs)==len({j['id'] for j in jobs})==8
    assert {j['steps'] for j in jobs}=={64}
    assert {j['updates'] for j in jobs}=={2}
    for seed in [9,11]:
        arm=[j for j in jobs if j['seed']==seed]
        assert {(j['config']['public_arithmetic'],j['config']['credit_assignment']) for j in arm}=={
            ('none','primitive'),('v1','primitive'),('none','free_reorder'),('v1','free_reorder')}
        assert all(j['config']['eval_every']==0 and not j['config']['curriculum'] for j in arm)
    with pytest.raises(ValueError,match='budget'):
        study().build_jobs(base,[9,11],65,'a'*64,1)


def parent_checkpoint(tmp_path):
    env=NativeEnv(num_envs=2,num_threads=1,candidates=64,preview_budget=0)
    schema=env.spec();schema['schema_version']=5
    cfg=dict(width=32,layers=1,heads=4,score_prior=4.,num_envs=2,horizon=4,
             num_threads=1,candidates=64,preview_budget=0,max_steps=1500,device='cpu',precision='fp32')
    model=model_from_config(schema,cfg)
    path=save_checkpoint(tmp_path,model,torch.optim.AdamW(model.parameters()),schema,cfg,
                         dict(update=80,steps=1000))
    return env,cfg,path,model


def test_research_forks_retain_logits_use_fresh_optimizers_and_equal_rng(tmp_path):
    env,cfg,parent,model=parent_checkpoint(tmp_path/'parent')
    jobs=study().build_jobs(cfg,[9,11],16,study().sha256(parent),1000)
    obs=to_tensors(env.reset())
    states=[]
    for job in jobs[:4]:
        destination=tmp_path/job['id']
        receipt=study().fork_checkpoint(parent,job['config'],env.spec(),destination)
        child,state=load_model_checkpoint(receipt['checkpoint'])
        assert state['progress']['steps']==state['progress']['update']==0
        assert state['optimizer']['state']=={}
        assert state['schema']['schema_version']==6
        for actual,expected in zip(child(obs),model(obs)):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        states.append(state)
    assert all(torch.equal(x['rng']['torch'],states[0]['rng']['torch']) for x in states)
    assert len({x['config']['warm_parent_sha256'] for x in states})==1
    bad=dict(env.spec(),candidate_dim=41)
    with pytest.raises(ValueError,match='schema'):
        study().fork_checkpoint(parent,jobs[0]['config'],bad,tmp_path/'bad')


def test_progress_screen_does_not_switch_objective_after_one_lucky_win():
    rows=[]
    for seed in [9,11]:
        for arm,stage,wins in [('control',10,0),('arithmetic',12,0),('free_trace',9,1),('both',11,0)]:
            rows.append(dict(arm=arm,seed=seed,metrics=dict(mean_stage=stage,wins=wins,
                        reach_ante8=0.,reach_ante6=.1,mean_rounds=stage),training_dps=100.))
    ranking=study().rank_arms(rows,[9,11])
    assert ranking[0]['arm']=='arithmetic'
    assert ranking[-1]['arm']=='free_trace'
    with pytest.raises(ValueError,match='paired'):
        study().rank_arms(rows[:-1],[9,11])


@pytest.mark.parametrize('key,value',[('score_prior',0.),('heads',8),('progress_reward_scale',.5),
                                      ('warm_parent_steps',999),('horizon',8)])
def test_fork_rejects_same_shape_policy_reward_or_parent_identity_changes(tmp_path,key,value):
    env,cfg,parent,_=parent_checkpoint(tmp_path/'parent')
    job=study().build_jobs(cfg,[9,11],16,study().sha256(parent),1000)[0]
    changed=dict(job['config'],**{key:value})
    with pytest.raises(ValueError,match='changed|parent|schedule'):
        study().fork_checkpoint(parent,changed,env.spec(),tmp_path/'fork')


def test_final_test_is_not_accepted_as_validation_and_duplicate_trials_are_rejected():
    from balatro_ai.evaluation_utils import DECKS,seed_for,summarize_cell,SEED_SCHEMA
    rows=[dict(deck=d,stake=1,split='validation',index=41000,seed=seed_for('validation',d,1,41000),
               reason='loss',won=False,ante=3,max_ante=3,rounds=6,furthest_cleared=6,steps=20)
          for d in DECKS]
    result=dict(split='validation',checkpoint_sha256='a'*64,checkpoint_update=2,quality_valid=True,
                episodes=15,attempts=15,censored=0,wins=0,index_start=41000,seed_schema=SEED_SCHEMA,
                search_budget=0,search_simulations=0,stake=1,
                diagnostics=dict(engine_faults_all_lanes=dict(refusals=0,rebuild_errors=0,overflows=0)),
                cells=[summarize_cell(d,1,[r for r in rows if r['deck']==d]) for d in DECKS])
    f=study().validated_metrics
    assert f(result,rows,'a'*64,2,'validation',41000,1)['mean_stage']==6
    with pytest.raises(ValueError,match='split'):
        f(result,rows,'a'*64,2,'test',41000,1)
    bad=copy.deepcopy(rows);bad[1]=bad[0]
    with pytest.raises(ValueError,match='identities'):
        f(result,bad,'a'*64,2,'validation',41000,1)
    invalid=copy.deepcopy(result);invalid['quality_valid']=False
    with pytest.raises(ValueError,match='quality'):
        f(invalid,rows,'a'*64,2,'validation',41000,1)


def test_manifest_freezes_protocol_and_refuses_partial_existing_directory(tmp_path):
    path=tmp_path/'new'/'manifest.json'
    value={'budget':16,'validation':41000}
    assert study().freeze_manifest(path,value)['frozen']==value
    assert study().freeze_manifest(path,value)['frozen']==value
    with pytest.raises(ValueError,match='frozen'):
        study().freeze_manifest(path,dict(value,budget=32))
    old=tmp_path/'old';old.mkdir();(old/'training.log').write_text('partial')
    with pytest.raises(ValueError,match='existing'):
        study().freeze_manifest(old/'manifest.json',value)


def test_arm_means_keep_individual_wilson_intervals_out_of_aggregate_metrics():
    rows=[]
    for seed in [9,11]:
        for arm,_,_ in study().ARMS:
            rows.append(dict(arm=arm,seed=seed,training_dps=seed,
                metrics=dict(mean_stage=6.,reach_ante8=0.,reach_ante6=0.,wins=0,
                             episodes=15,win_rate=0.,ci_low=0.,ci_high=.203883)))
    ranked=study().rank_arms(rows,[9,11])
    assert [r['arm'] for r in ranked]==['control','arithmetic','free_trace','both']
    assert all('ci_low' not in r['mean_metrics'] and 'ci_high' not in r['mean_metrics'] for r in ranked)
    assert all(r['mean_metrics']['episodes']==15 and r['mean_metrics']['wins']==0 for r in ranked)
    assert all(r['metrics']['ci_high']==.203883 for r in rows)


def write_evaluation(checkpoint,directory,*,split,index_start,episodes,update,stage):
    """Small, complete external-evaluator artifacts; controller validation stays real."""
    from balatro_ai.evaluation_utils import DECKS,SEED_SCHEMA,seed_for,summarize_cell
    m=study();directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rows=[dict(deck=d,stake=1,split=split,index=i,seed=seed_for(split,d,1,i),
               reason='loss',won=False,truncated=False,ante=stage//3+1,max_ante=stage//3+1,
               rounds=stage,furthest_cleared=stage,steps=20)
          for d in DECKS for i in range(index_start,index_start+episodes)]
    result=dict(eval_id=f'{split}-fixture',split=split,seed_schema=SEED_SCHEMA,
                checkpoint_sha256=m.sha256(checkpoint),checkpoint_update=update,
                index_start=index_start,search_budget=0,quality_valid=True,censored=0,
                episodes=len(rows),attempts=len(rows),wins=0,seconds=1.,
                diagnostics=dict(engine_faults_all_lanes=dict(refusals=0,rebuild_errors=0,overflows=0)),
                cells=[summarize_cell(d,1,[r for r in rows if r['deck']==d]) for d in DECKS])
    result_path=directory/('evaluation_test.json' if split=='test' else 'evaluation.json')
    m.atomic_json(result_path,result)
    rows_path=directory/f"{result['eval_id']}-episodes.jsonl"
    rows_path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    return result_path,rows_path


@pytest.fixture
def completed_study(tmp_path,monkeypatch):
    """Run real controller/fork/recount logic, simulating only expensive subprocesses."""
    from balatro_ai.train import STAT_KEYS
    m=study();env,cfg,parent,_=parent_checkpoint(tmp_path/'parent')
    config=tmp_path/'config.json';m.atomic_json(config,cfg)
    args=Namespace(config=str(config),parent=str(parent),run=str(tmp_path/'study'),
                   seeds=[9,11],decisions=16,index_start=41000,episodes=1,
                   test_index_start=51000,test_episodes=1,device='cpu')

    def finite_subprocess(command,log):
        with Path(log).open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(command)+'\n')
        flag=lambda name:command[command.index(name)+1]
        directory=Path(flag('--run'))
        if command[2]=='balatro_ai.train':
            state=torch.load(flag('--resume'),map_location='cpu',weights_only=False)
            config=m.read_json(flag('--config'))
            updates=int(flag('--updates'));steps=updates*config['num_envs']*config['horizon']
            progress=state['progress']
            progress.update(update=updates,steps=steps,meaningful_steps=steps,restarts=1)
            progress['stats']=dict.fromkeys(STAT_KEYS,0)
            progress['stats'].update(decisions=steps,engine_steps=steps,meaningful_decisions=steps)
            checkpoints=directory/'checkpoints';checkpoints.mkdir(parents=True)
            torch.save(state,checkpoints/'latest.pt')
            m.atomic_json(directory/'latest.json',dict(status='completed',config=config,schema=env.spec(),
                model_parameters=sum(t.numel() for t in state['model'].values()),**progress))
        elif command[2]=='balatro_ai.evaluate':
            checkpoint=Path(flag('--checkpoint'))
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            config=state['config'];split=flag('--split')
            # Literal outcomes establish the intended arithmetic selection; held-out
            # results are deliberately different and must not affect that choice.
            if state['progress']['steps']==0:
                stage=6
            else:
                stage={('none','primitive'):7,('v1','primitive'):9,
                       ('none','free_reorder'):5,('v1','free_reorder'):8}[
                           config['public_arithmetic'],config['credit_assignment']]
            write_evaluation(checkpoint,directory,split=split,index_start=int(flag('--index-start')),
                             episodes=int(flag('--episodes')),update=state['progress']['update'],
                             stage=14 if split=='test' else stage)
        else:
            raise AssertionError(f'unexpected external command: {command}')
        return 1.

    monkeypatch.setattr(m,'launch',finite_subprocess)
    manifest=m.run(args)
    assert manifest['selected']['id']=='arithmetic-9'
    assert manifest['selected']['novel_factor_accepted'] is True
    assert manifest['parent_validation']['metrics']['mean_stage']==6
    assert manifest['final_test_result']['metrics']['mean_stage']==14
    return args,manifest


def rewrite_manifest(args,manifest):
    path=Path(args.run)/'manifest.json'
    study().atomic_json(path,manifest)
    return path,path.read_bytes()


def test_completed_study_resume_is_read_only_and_recounts_evidence(completed_study):
    args,manifest=completed_study
    path=Path(args.run)/'manifest.json';before=path.read_bytes();stamp=path.stat().st_mtime_ns
    assert study().run(args)==manifest
    assert path.read_bytes()==before and path.stat().st_mtime_ns==stamp


@pytest.mark.parametrize('change',['metrics','config','episodes'])
def test_completed_job_tampering_is_rejected_before_selection(completed_study,change):
    args,manifest=completed_study;m=study()
    saved=manifest['results']['arithmetic-9'];directory=Path(saved['checkpoint']).parent
    if change=='metrics':
        saved['metrics']['mean_stage']+=1
    elif change=='config':
        cfg=m.read_json(directory/'config.json');cfg['horizon']+=1;m.atomic_json(directory/'config.json',cfg)
    else:
        path=directory/'validation'/'validation-fixture-episodes.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['furthest_cleared']+=1
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    path,before=rewrite_manifest(args,manifest)
    with pytest.raises(ValueError,match='changed|differs'):
        m.run(args)
    assert path.read_bytes()==before


@pytest.mark.parametrize('status',['completed','selected'])
@pytest.mark.parametrize('change',['metrics','episodes','checkpoint'])
def test_cached_parent_validation_is_bound_and_recounted(completed_study,status,change):
    args,manifest=completed_study;m=study();manifest['status']=status
    saved=manifest['parent_validation']
    if change=='metrics':
        saved['metrics']['mean_stage']=5
    elif change=='checkpoint':
        saved['checkpoint']=manifest['selected']['checkpoint']
        saved['checkpoint_sha256']=manifest['selected']['checkpoint_sha256']
    else:
        path=Path(args.run)/'parent-validation'/'validation-fixture-episodes.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['furthest_cleared']=5
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    path,before=rewrite_manifest(args,manifest)
    with pytest.raises(ValueError,match='parent|changed|differs'):
        m.run(args)
    assert path.read_bytes()==before


@pytest.mark.parametrize('change',['selection','ranking'])
def test_completed_resume_revalidates_full_selection_metadata(completed_study,change):
    args,manifest=completed_study
    if change=='selection':
        manifest['selected']['novel_factor_accepted']=False
    else:
        manifest['ranking'][0]['mean_metrics']['mean_stage']=24
    path,before=rewrite_manifest(args,manifest)
    with pytest.raises(ValueError,match='selection|ranking'):
        study().run(args)
    assert path.read_bytes()==before


def test_completed_job_cannot_redirect_to_an_unbound_artifact_directory(completed_study,tmp_path):
    args,manifest=completed_study
    saved=manifest['results']['arithmetic-9']
    other=tmp_path/'copied-job';shutil.copytree(Path(saved['checkpoint']).parent,other)
    saved['checkpoint']=str(other/'checkpoint.pt')
    path,before=rewrite_manifest(args,manifest)
    with pytest.raises(ValueError,match='identity|path|changed'):
        study().run(args)
    assert path.read_bytes()==before


def test_selected_resume_ingests_finished_tests_without_relaunch(completed_study,monkeypatch):
    args,manifest=completed_study
    selection=copy.deepcopy(manifest['selected'])
    manifest['status']='selected'
    manifest.pop('final_test_result');manifest.pop('parent_test_result')
    rewrite_manifest(args,manifest)

    def unexpected_subprocess(*args,**kwargs):
        raise AssertionError('complete test artifacts must be recounted without relaunch')

    monkeypatch.setattr(study(),'launch',unexpected_subprocess)
    resumed=study().run(args)
    assert resumed['status']=='completed' and resumed['selected']==selection
    assert resumed['final_test_result']['metrics']['episodes']==15
    assert resumed['parent_test_result']['metrics']['episodes']==15


@pytest.mark.parametrize('when',['before','during'])
def test_final_evaluation_requires_the_preselected_checkpoint_hash(tmp_path,monkeypatch,when):
    m=study();checkpoint=tmp_path/'selected.pt';checkpoint.write_bytes(b'frozen-selected')
    expected=m.sha256(checkpoint);directory=tmp_path/'test'
    if when=='before':
        checkpoint.write_bytes(b'replacement')

    def replace_during_evaluation(command,log):
        checkpoint.write_bytes(b'replacement')
        write_evaluation(checkpoint,directory,split='test',index_start=51000,episodes=1,update=2,stage=9)
        return 1.

    monkeypatch.setattr(m,'launch',replace_during_evaluation)
    with pytest.raises(ValueError,match='checkpoint changed'):
        m.run_evaluation(checkpoint,directory,split='test',index_start=51000,episodes=1,
                         device='cpu',update=2,expected_sha=expected)


@pytest.mark.parametrize('incomplete',['missing','truncated'])
def test_existing_final_summary_does_not_accept_incomplete_episode_evidence(tmp_path,incomplete):
    m=study();checkpoint=tmp_path/'selected.pt';checkpoint.write_bytes(b'frozen-selected')
    directory=tmp_path/'test'
    summary,rows=write_evaluation(checkpoint,directory,split='test',index_start=51000,episodes=1,update=2,stage=9)
    before=summary.read_bytes()
    if incomplete=='missing':
        rows.unlink()
    else:
        rows.write_text(rows.read_text().splitlines()[0]+'\n',encoding='utf-8')
    with pytest.raises((ValueError,FileNotFoundError)):
        m.run_evaluation(checkpoint,directory,split='test',index_start=51000,episodes=1,
                         device='cpu',update=2,expected_sha=m.sha256(checkpoint))
    assert summary.read_bytes()==before
