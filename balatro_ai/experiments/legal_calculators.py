"""Paired 2x2 continuation study with explicit public-schema migration.

All arms warm-start from the same fixed policy, reset optimizer moments, and
reset policy/minibatch RNG *after* constructing/loading the model. Source and
native binary hashes are frozen. Progression is the declared screening metric;
rare natural wins are reported separately and never silently change that metric.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.machinery
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, atomic_copy, model_from_config, save_checkpoint
from balatro_ai.env import NativeEnv
from balatro_ai.evaluate import atomic_json
from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, summarize_cell, wilson_interval
from balatro_ai.experiments.research_cycle import check_checkpoint, check_latest
from balatro_ai.performance import make_optimizer
from balatro_ai.reward_schedule import validate_resume_config
from balatro_ai.train import STAT_KEYS, empty_summary


PROTOCOL = 'public-arithmetic-free-reorder-factorial-v1'
ARMS = (('control','none','primitive'), ('arithmetic','v1','primitive'),
        ('free_trace','none','free_reorder'), ('both','v1','free_reorder'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def freeze_manifest(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        manifest=read_json(path)
        if manifest.get('protocol')!=PROTOCOL or manifest.get('frozen')!=value:
            raise ValueError('study request differs from frozen protocol')
        return manifest
    if any(p.name!='trainer.lock' for p in path.parent.iterdir()):
        raise ValueError('study directory contains existing artifacts')
    manifest=dict(protocol=PROTOCOL,frozen=value,results={})
    atomic_json(path,manifest)
    return manifest


def build_jobs(base, seeds, decisions, parent_sha256, parent_steps):
    if (len(seeds)<2 or len(set(seeds))!=len(seeds) or
            any(type(s) is not int or not 0<=s<2**63 for s in seeds)):
        raise ValueError('at least two distinct nonnegative paired continuation seeds required')
    batch=int(base['num_envs'])*int(base['horizon'])
    if decisions<=0 or decisions%batch:
        raise ValueError('decision budget must be a positive multiple of the rollout batch')
    jobs=[]
    for position,seed in enumerate(seeds):
        # Counterbalance fixed sequential order between the paired streams.
        for arm,arithmetic,credit in (ARMS if position%2==0 else tuple(reversed(ARMS))):
            cfg=copy.deepcopy(base)
            cfg.update(seed=seed,public_arithmetic=arithmetic,credit_assignment=credit,
                       stakes=[1],decks=list(DECKS),universal_decks=True,curriculum=False,
                       eval_every=0,save_every=32,inspect_every=32,print_every=16,
                       warm_parent_sha256=parent_sha256,warm_parent_steps=parent_steps,
                       warm_optimizer='fresh_all_arms',warm_schema_migration='5_or_6_to_6')
            cfg.pop('max_updates',None)
            jobs.append(dict(id=f'{arm}-{seed}',arm=arm,seed=seed,config=cfg,
                             steps=decisions,updates=decisions//batch))
    return jobs


def fork_checkpoint(parent, config, schema, destination):
    """Explicit research fork; normal resume never changes schema or adapter mode."""
    source=torch.load(parent,map_location='cpu',weights_only=False)
    actual_hash=sha256(parent)
    if config.get('warm_parent_sha256')!=actual_hash:
        raise ValueError('warm parent checkpoint hash changed')
    if config.get('warm_parent_steps')!=source['progress']['steps']:
        raise ValueError('warm parent decision count changed')
    # Shape compatibility does not imply policy compatibility (heads and the
    # additive prior can change behavior with an identical state dictionary).
    comparable=dict(config,public_arithmetic=source['config'].get('public_arithmetic','none'))
    validate_resume_config(comparable,source['config'])
    if config.get('progress_reward_schedule') is not None:
        raise ValueError('resetting a scheduled reward clock requires an explicit offset; this study forbids schedules')
    for key,default in [('num_envs',128),('horizon',32),('candidates',64),('preview_budget',16),
                        ('max_steps',1500),('gae_lambda',.98),('phase_advantage_norm',False),
                        ('lr',.0003),('epochs',2),('value_coef',.5),('entropy_coef',.01),('outcome_coef',.1)]:
        if config.get(key,default)!=source['config'].get(key,default):
            raise ValueError(f'warm fork changed parent setting {key}')
    previous=source['schema']
    if (previous.get('schema_version') not in (5,6) or schema.get('schema_version')!=6 or
            any(previous.get(k)!=schema.get(k) for k in SCHEMA_KEYS if k!='schema_version')):
        raise ValueError('only explicit dimension-preserving schema5/6 to schema6 migration is supported')
    if source['config'].get('public_arithmetic','none')!='none':
        raise ValueError('factorial parent must be the unextended public policy')
    model=model_from_config(schema,config)
    result=model.load_state_dict(source['model'],strict=False)
    expected=['public_arithmetic.weight'] if config['public_arithmetic']=='v1' else []
    if result.missing_keys!=expected or result.unexpected_keys:
        raise ValueError(f'fork changed policy architecture: {result}')
    if expected and torch.count_nonzero(model.public_arithmetic.weight):
        raise ValueError('arithmetic adapter must initialize at exactly zero')
    opt=make_optimizer(model,dict(config,precision='fp32',fused_optimizer=False))
    # Constructing the additional Linear consumes RNG even though it is zeroed.
    # Reset all streams afterward so the first sampled rollout remains paired.
    seed=config['seed']; random.seed(seed);np.random.seed(seed%2**32);torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    progress=dict(update=0,steps=0,meaningful_steps=0,stats=dict.fromkeys(STAT_KEYS,0),
                  train=empty_summary(),sample_by_stake={},restarts=0)
    destination=Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('refusing to overwrite an existing research fork')
    path=save_checkpoint(destination,model,opt,schema,config,progress,rotate=False)
    receipt=dict(checkpoint=str(path.resolve()),checkpoint_sha256=sha256(path),
                 parent_sha256=actual_hash,parent_progress={k:source['progress'][k] for k in ('update','steps')},
                 schema_migration=[previous['schema_version'],6],seed=seed,
                 fresh_optimizer=True,initial_new_weights_zero=True,
                 torch_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
    atomic_json(destination/'fork-receipt.json',receipt)
    return receipt


def source_identity(base):
    import balatro_native
    root=Path(__file__).resolve().parents[2]
    paths=sorted(list((root/'balatro_ai').rglob('*.py'))+list((root/'native/src').glob('*.rs'))+
                 [root/'native/Cargo.toml',root/'native/Cargo.lock'])
    native=Path(balatro_native.__file__).resolve()
    binaries=[native] if any(str(native).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES) else [
        p for p in native.parent.iterdir() if any(str(p).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES)]
    if not binaries:
        raise ValueError('native binary identity unavailable')
    schema=NativeEnv(num_envs=1,num_threads=1,candidates=base.get('candidates',64),
                     preview_budget=base.get('preview_budget',16)).spec()
    if schema.get('schema_version')!=6:
        raise ValueError('legal calculator study requires native schema6')
    return dict(files={p.relative_to(root).as_posix():sha256(p) for p in paths},
                native={p.name:sha256(p) for p in binaries},schema=schema,
                python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                platform=platform.system())


def validated_metrics(result, rows, checkpoint_sha, update, split, index_start, episodes):
    if result.get('split')!=split or result.get('seed_schema')!=SEED_SCHEMA:
        raise ValueError('evaluation split/seed schema differs from frozen protocol')
    if (result.get('checkpoint_sha256')!=checkpoint_sha or result.get('checkpoint_update')!=update or
            result.get('index_start')!=index_start or result.get('search_budget')!=0):
        raise ValueError('evaluation checkpoint/budget/identity differs')
    faults=result.get('diagnostics',{}).get('engine_faults_all_lanes',{})
    n=len(DECKS)*episodes
    if (result.get('quality_valid') is not True or result.get('censored')!=0 or
            result.get('attempts')!=n or result.get('episodes')!=n or
            set(faults)!={'refusals','rebuild_errors','overflows'} or any(faults.values())):
        raise ValueError('evaluation quality gate failed')
    expected={(d,1,i) for d in DECKS for i in range(index_start,index_start+episodes)}
    actual=[(r.get('deck'),r.get('stake'),r.get('index')) for r in rows]
    if len(actual)!=n or len(set(actual))!=n or set(actual)!=expected:
        raise ValueError('evaluation identities are missing, duplicated, or changed')
    for r in rows:
        if (r.get('split')!=split or r.get('seed')!=seed_for(split,r['deck'],1,r['index']) or
                r.get('reason') not in ('win','loss') or r.get('truncated',False) or
                bool(r.get('won'))!=(r['reason']=='win') or not 0<=r.get('furthest_cleared',-1)<=24):
            raise ValueError('evaluation episode identity/completion mismatch')
    cells=[summarize_cell(d,1,[r for r in rows if r['deck']==d]) for d in DECKS]
    if cells!=result['cells']:
        raise ValueError('per-deck evaluation recount differs')
    wins=sum(r['won'] for r in rows)
    if wins!=result['wins']:
        raise ValueError('aggregate natural win count differs')
    low,high=wilson_interval(wins,n)
    return dict(wins=wins,episodes=n,win_rate=wins/n,ci_low=low,ci_high=high,
                mean_stage=statistics.mean(r['furthest_cleared'] for r in rows),
                mean_rounds=statistics.mean(r['rounds'] for r in rows),
                **{f'reach_ante{a}':sum(r['max_ante']>=a for r in rows)/n for a in (4,6,8)})


def rank_arms(rows,seeds):
    groups={arm:{} for arm,_,_ in ARMS}
    for row in rows:
        if row['arm'] not in groups or row['seed'] in groups[row['arm']]:
            raise ValueError('invalid or duplicated paired result')
        groups[row['arm']][row['seed']]=row
    if any(set(group)!=set(seeds) for group in groups.values()):
        raise ValueError('all arms require the same complete paired seeds')
    summary=[]
    for arm,group in groups.items():
        metrics={k:statistics.mean(r['metrics'][k] for r in group.values())
                 for k in group[seeds[0]]['metrics'] if k not in ('ci_low','ci_high')}
        summary.append(dict(arm=arm,mean_metrics=metrics,
                            paired_stage_delta={str(s):group[s]['metrics']['mean_stage']-
                                                groups['control'][s]['metrics']['mean_stage'] for s in seeds},
                            mean_training_dps=statistics.mean(r['training_dps'] for r in group.values())))
    # Stable ARMS order is the declared final tie rule; wall time is reported,
    # never allowed to break a progression tie accidentally.
    return sorted(summary,key=lambda r:(r['mean_metrics']['mean_stage'],r['mean_metrics']['reach_ante8'],
                                        r['mean_metrics']['reach_ante6']),reverse=True)


def select_result(rows,seeds,parent_metrics):
    """Apply the frozen validation screen without inspecting any final-test data."""
    ranking=rank_arms(rows,seeds)
    winner=ranking[0]
    control=next(r for r in ranking if r['arm']=='control')
    accepted=(winner['arm']!='control' and
              winner['mean_metrics']['mean_stage']-control['mean_metrics']['mean_stage']>=.25 and
              min(winner['paired_stage_delta'].values())>0 and
              winner['mean_metrics']['mean_stage']>=parent_metrics['mean_stage'])
    arm=winner['arm'] if accepted else 'control'
    choices=[r for r in rows if r['arm']==arm]
    selected=max(choices,key=lambda r:(r['metrics']['mean_stage'],r['metrics']['reach_ante8'],-r['seed']))
    selection=dict(id=selected['id'],arm=arm,
        checkpoint=selected['checkpoint'],checkpoint_sha256=selected['checkpoint_sha256'],
        novel_factor_accepted=accepted,reason='prespecified paired progression screen; wins remain exploratory')
    return ranking,selected,selection


def launch(command, log):
    started=time.perf_counter()
    with Path(log).open('x',encoding='utf-8') as stream:
        print(json.dumps(command),file=stream,flush=True)
        subprocess.run(command,check=True,stdout=stream,stderr=subprocess.STDOUT)
    return time.perf_counter()-started


def evaluation_evidence(checkpoint,directory,*,split,index_start,episodes,update,expected_sha):
    directory=Path(directory)
    if sha256(checkpoint)!=expected_sha:
        raise ValueError('frozen evaluation checkpoint changed')
    path=directory/('evaluation_test.json' if split=='test' else 'evaluation.json')
    result=read_json(path)
    eval_id=result['eval_id']
    if not eval_id.startswith(split+'-') or any(x not in '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-' for x in eval_id):
        raise ValueError('invalid evaluation identifier')
    rows_path=directory/f'{eval_id}-episodes.jsonl'
    rows=[json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines()]
    metrics=validated_metrics(result,rows,expected_sha,update,split,index_start,episodes)
    return dict(metrics=metrics,checkpoint=str(checkpoint),checkpoint_sha256=expected_sha,
                evaluation=str(path.resolve()),evaluation_sha256=sha256(path),
                episodes_sha256=sha256(rows_path),evaluation_seconds=result['seconds'],diagnostics=result['diagnostics'])


def run_evaluation(checkpoint, directory, *, split, index_start, episodes, device, update, expected_sha=None):
    directory=Path(directory)
    expected_sha=expected_sha or sha256(checkpoint)
    if sha256(checkpoint)!=expected_sha:
        raise ValueError('frozen evaluation checkpoint changed before launch')
    final=directory/('evaluation_test.json' if split=='test' else 'evaluation.json')
    if final.exists():
        return evaluation_evidence(checkpoint,directory,split=split,index_start=index_start,
                                   episodes=episodes,update=update,expected_sha=expected_sha)
    if directory.exists() or directory.with_suffix('.log').exists():
        raise ValueError('partial evaluation exists; preserving evidence without overwriting')
    command=[sys.executable,'-m','balatro_ai.evaluate','--checkpoint',str(checkpoint),'--run',str(directory),
             '--split',split,'--all-decks','--stakes','1','--index-start',str(index_start),
             '--episodes',str(episodes),'--num-envs','64','--threads','4','--device',device]
    launch(command,directory.with_suffix('.log'))
    return evaluation_evidence(checkpoint,directory,split=split,index_start=index_start,
                               episodes=episodes,update=update,expected_sha=expected_sha)


def verify_completed(saved,job,schema,val,*,directory):
    """Recount evidence, not just mutable manifest summaries, on resumption."""
    directory=Path(directory).resolve()
    if (saved['id']!=job['id'] or saved['arm']!=job['arm'] or saved['seed']!=job['seed'] or
            saved['updates']!=job['updates'] or saved['steps']!=job['steps'] or
            Path(saved['checkpoint']).resolve()!=directory/'checkpoint.pt' or
            read_json(directory/'config.json')!=job['config'] or saved['config']!=job['config'] or
            sha256(directory/'config.json')!=saved['config_sha256']):
        raise ValueError('completed job configuration/identity changed')
    _,progress=check_checkpoint(directory/'checkpoint.pt',job['config'],schema,update=job['updates'],
                               steps=job['steps'],restarts=1,expected_sha256=saved['checkpoint_sha256'])
    check_latest(directory/'training',job['config'],schema,progress)
    recount=evaluation_evidence(directory/'checkpoint.pt',directory/'validation',split='validation',
        index_start=val['index_start'],episodes=val['episodes'],update=job['updates'],expected_sha=saved['checkpoint_sha256'])
    for key,value in recount.items():
        if value!=saved[key]:
            raise ValueError(f'completed evaluation {key} changed')
    if saved['train']!=progress['train'] or saved['meaningful_steps']!=progress['meaningful_steps']:
        raise ValueError('completed training totals changed')
    return saved


def verify_parent_validation(manifest,root,jobs,schema):
    """Bind the cached baseline to the first frozen fork and recount its trials."""
    job=jobs[0]
    directory=Path(root)/'jobs'/job['id']/'fork'
    checkpoint=directory/'latest.pt'
    receipt=read_json(directory/'fork-receipt.json')
    frozen=manifest['frozen']
    if (receipt!=manifest['results'][job['id']]['fork'] or
            Path(receipt['checkpoint']).resolve()!=checkpoint.resolve() or
            receipt['parent_sha256']!=frozen['parent_sha256'] or
            receipt['parent_progress']!=frozen['parent_progress']):
        raise ValueError('frozen parent validation fork identity changed')
    check_checkpoint(checkpoint,job['config'],schema,update=0,steps=0,restarts=0,
                     expected_sha256=receipt['checkpoint_sha256'])
    val=frozen['validation']
    recount=evaluation_evidence(checkpoint,Path(root)/'parent-validation',split='validation',
        index_start=val['index_start'],episodes=val['episodes'],update=0,expected_sha=receipt['checkpoint_sha256'])
    if recount!=manifest['parent_validation']:
        raise ValueError('cached parent validation evidence changed')
    return recount


def run(args):
    torch.set_num_threads(2)
    base=read_json(args.config)
    parent=Path(args.parent).resolve(); root=Path(args.run).resolve()
    state=torch.load(parent,map_location='cpu',weights_only=False)
    parent_hash=sha256(parent)
    jobs=build_jobs(base,args.seeds,args.decisions,parent_hash,state['progress']['steps'])
    identity=source_identity(base)
    frozen=dict(protocol=PROTOCOL,parent=str(parent),parent_sha256=parent_hash,
                parent_progress={k:state['progress'][k] for k in ('update','steps')},
                source=identity,seeds=args.seeds,jobs=jobs,ranking='mean_stage_then_reach8_then_reach6_then_stable_arm_order',
                selected_seed_rule='mean_stage_then_reach8_then_smaller_seed',
                promotion='improve mean stage >=0.25 and both paired seed differences >0, versus parent >=0',
                validation=dict(split='validation',index_start=args.index_start,episodes=args.episodes,device=args.device),
                final_test=dict(split='test',index_start=args.test_index_start,episodes=args.test_episodes,
                                compare_frozen_parent_on_same_panel=True))
    manifest=freeze_manifest(root/'manifest.json',frozen)
    schema=identity['schema']
    previous_selection=manifest.get('selected')
    if manifest.get('status')=='completed':
        if set(manifest['results'])!={job['id'] for job in jobs}:
            raise ValueError('completed study job identities changed')
        for job in jobs:
            verify_completed(manifest['results'][job['id']],job,schema,frozen['validation'],
                             directory=root/'jobs'/job['id'])
        parent_eval=verify_parent_validation(manifest,root,jobs,schema)
        ranking,selected,selection=select_result(list(manifest['results'].values()),args.seeds,parent_eval['metrics'])
        if manifest['selected']!=selection or manifest['ranking']!=ranking:
            raise ValueError('completed selection or ranking changed')
        for label,folder,bound,update in [('final_test_result','selected-test',selected,selected['updates']),
                                         ('parent_test_result','parent-test',parent_eval,0)]:
            checked=evaluation_evidence(bound['checkpoint'],root/folder,split='test',
                index_start=args.test_index_start,episodes=args.test_episodes,update=update,
                expected_sha=bound['checkpoint_sha256'])
            if checked!=manifest[label]:
                raise ValueError('completed final-test evidence changed')
        if source_identity(base)!=identity:
            raise ValueError('frozen study source/native/runtime changed during verification')
        return manifest
    manifest.setdefault('results',{})
    if previous_selection is None:
        manifest['status']='running';atomic_json(root/'manifest.json',manifest)
    for job in jobs:
        if source_identity(base)!=identity:
            raise ValueError('frozen study source/native/runtime changed')
        directory=root/'jobs'/job['id']
        if job['id'] in manifest['results']:
            verify_completed(manifest['results'][job['id']],job,schema,frozen['validation'],directory=directory)
            continue
        if directory.exists():
            raise ValueError(f'partial unverified job exists; preserve it and start a new study: {directory}')
        directory.mkdir(parents=True)
        config=directory/'config.json';atomic_json(config,job['config'])
        fork=fork_checkpoint(parent,job['config'],schema,directory/'fork')
        manifest['active_job']=job['id'];atomic_json(root/'manifest.json',manifest)
        print(json.dumps(dict(event='starting',job=job['id'],budget=job['steps'])),flush=True)
        if 'parent_validation' not in manifest:
            manifest['parent_validation']=run_evaluation(fork['checkpoint'],root/'parent-validation',
                split='validation',index_start=args.index_start,episodes=args.episodes,device=args.device,update=0,
                expected_sha=fork['checkpoint_sha256'])
            atomic_json(root/'manifest.json',manifest)
        training=directory/'training'
        seconds=launch([sys.executable,'-m','balatro_ai.train','--config',str(config),'--run',str(training),
                        '--resume',fork['checkpoint'],'--updates',str(job['updates'])],directory/'training.log')
        source=training/'checkpoints/latest.pt'
        checkpoint_sha,progress=check_checkpoint(source,job['config'],schema,update=job['updates'],
                                                 steps=job['steps'],restarts=1)
        latest,_=check_latest(training,job['config'],schema,progress)
        if any(progress['stats'][k] for k in ('refusals','overflows','rebuild_errors')) or progress['train']['censored_episodes']:
            raise ValueError('training fault/censoring invalidates the experimental arm')
        checkpoint=directory/'checkpoint.pt';atomic_copy(source,checkpoint)
        evidence=run_evaluation(checkpoint,directory/'validation',split='validation',index_start=args.index_start,
                                episodes=args.episodes,device=args.device,update=job['updates'])
        if source_identity(base)!=identity or sha256(checkpoint)!=checkpoint_sha:
            raise ValueError('source or checkpoint changed during experiment')
        row=dict(id=job['id'],arm=job['arm'],seed=job['seed'],steps=job['steps'],updates=job['updates'],
                 checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,config=job['config'],
                 config_sha256=sha256(config),fork=fork,training_seconds=seconds,training_dps=job['steps']/seconds,
                 model_parameters=latest['model_parameters'],train=progress['train'],sample_coverage=progress.get('sample_coverage'),
                 meaningful_steps=progress['meaningful_steps'],**{k:v for k,v in evidence.items()
                     if k not in ('checkpoint','checkpoint_sha256')})
        atomic_json(directory/'result.json',row)
        manifest['results'][job['id']]=row;atomic_json(root/'manifest.json',manifest)
        print(json.dumps(dict(event='completed',job=job['id'],metrics=row['metrics'],dps=row['training_dps'])),flush=True)
    parent_eval=verify_parent_validation(manifest,root,jobs,schema)
    ranking,selected,selection=select_result(list(manifest['results'].values()),args.seeds,parent_eval['metrics'])
    if previous_selection is not None and previous_selection!=selection:
        raise ValueError('previously locked selection changed; final test must not influence selection')
    manifest.update(ranking=ranking,selected=selection,status='selected')
    atomic_json(root/'manifest.json',manifest)  # Locks selection before independent test.
    if source_identity(base)!=identity or sha256(selected['checkpoint'])!=selection['checkpoint_sha256']:
        raise ValueError('selected test source/checkpoint changed before launch')
    test=run_evaluation(selected['checkpoint'],root/'selected-test',split='test',index_start=args.test_index_start,
                        episodes=args.test_episodes,device=args.device,update=selected['updates'],
                        expected_sha=selection['checkpoint_sha256'])
    parent_test=run_evaluation(parent_eval['checkpoint'],root/'parent-test',split='test',index_start=args.test_index_start,
                              episodes=args.test_episodes,device=args.device,update=0,
                              expected_sha=parent_eval['checkpoint_sha256'])
    if source_identity(base)!=identity or sha256(selected['checkpoint'])!=selection['checkpoint_sha256']:
        raise ValueError('selected test source/checkpoint changed during evaluation')
    manifest.update(final_test_result=test,parent_test_result=parent_test,status='completed',active_job=None)
    atomic_json(root/'manifest.json',manifest)
    print(json.dumps(dict(event='study_complete',selected=manifest['selected'],test=test['metrics'])),flush=True)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--parent',required=True)
    parser.add_argument('--run',required=True);parser.add_argument('--seeds',type=int,nargs='+',default=[61001,73009])
    parser.add_argument('--decisions',type=int,default=2097152)
    parser.add_argument('--episodes',type=int,default=32);parser.add_argument('--index-start',type=int,default=41000)
    parser.add_argument('--test-episodes',type=int,default=128);parser.add_argument('--test-index-start',type=int,default=51000)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if min(args.episodes,args.test_episodes)<1 or min(args.index_start,args.test_index_start)<0:
        parser.error('positive episodes and nonnegative identity indices required')
    run(args)


if __name__=='__main__':
    main()
