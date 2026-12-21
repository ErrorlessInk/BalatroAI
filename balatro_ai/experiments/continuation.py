"""One prespecified equal-budget extension of the top two winless E2 arms.

The original 12 checkpoints and results remain untouched. Every finalist keeps
all training seeds; its checkpoint and Adam moments continue in a separate run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from .learning import (METRICS, PROTOCOL, SEED_SCHEMA, _distribution, _fingerprint, _read, _save,
                       result_metrics, source_identity, summarize_experiment, validate_evaluation)


def continuation_plan(original, extra_decisions, prefix):
    if original.get('status') != 'completed':
        raise ValueError('all original factorial jobs must finish first')
    seeds = sorted({j['seed'] for j in original['jobs']})
    if len(seeds)!=3 or len(original['jobs'])!=12:
        raise ValueError('extension requires all 12 original factorial jobs and three training seeds')
    summary = summarize_experiment(original['jobs'], seeds)
    if summary['selection_basis'] != 'progress_only_no_win_evidence':
        raise ValueError('extension is reserved for the prespecified winless branch')
    if not prefix or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in prefix):
        raise ValueError('prefix must be a simple directory name')
    source_runs={j['run'] for j in original['jobs']}
    if len(source_runs)!=12 or any(not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name)
                                  for name in source_runs):
        raise ValueError('original run identities must be unique simple directory names')
    if len({j['decisions'] for j in original['jobs']})!=1:
        raise ValueError('original checkpoint decision budgets must be equal')
    if any(j['updates']*j['config']['num_envs']*j['config']['horizon']!=j['decisions'] for j in original['jobs']):
        raise ValueError('original checkpoint updates and absolute decision budgets disagree')
    selected = {(a['credit'],a['prior']) for a in summary['finalists']}
    jobs=[]
    for source in original['jobs']:
        if (source['credit'],source['prior']) not in selected:
            continue
        batch=source['config']['num_envs']*source['config']['horizon']
        if extra_decisions <= 0 or extra_decisions % batch:
            raise ValueError('additional budget must be a positive multiple of rollout size')
        job=copy.deepcopy(source)
        job.update(source_run=source['run'],source_checkpoint_sha256=source['checkpoint_sha256'],
                   source_metrics=source['metrics'],source_updates=source['updates'],
                   source_decisions=source['decisions'],source_training_seconds=source.get('training_seconds'),
                   source_timing_complete=source.get('timing_complete',False),
                   run=f'{prefix}-{source["seed"]}-{source["credit"]}-'+('p07' if source['prior']==.7 else 'p40'),
                   decisions=source['decisions']+extra_decisions,
                   updates=source['updates']+extra_decisions//batch,status='pending',training_seconds=0.,timing_complete=True)
        if job['run'] in source_runs:
            raise ValueError('continuation run overlaps an original experiment directory')
        for key in ('metrics','eval_id','checkpoint_sha256','completed_at','last_started_at'):
            job.pop(key,None)
        jobs.append(job)
    random.Random(383291).shuffle(jobs)
    return jobs


def summarize(rows):
    seeds={j['seed'] for j in rows};pairs={(j['credit'],j['prior']) for j in rows}
    cells={(j['seed'],j['credit'],j['prior']) for j in rows}
    if len(rows)!=6 or len(seeds)!=3 or len(pairs)!=2 or cells!={(s,c,p) for s in seeds for c,p in pairs}:
        raise ValueError('continuation summary requires two paired arms and all three seeds')
    if any(j.get('status')!='completed' or not j['metrics']['quality_valid'] for j in rows):
        raise ValueError('continuation quality failure')
    arms=[]
    for credit,prior in sorted({(j['credit'],j['prior']) for j in rows}):
        members=sorted([j for j in rows if (j['credit'],j['prior'])==(credit,prior)],key=lambda j:j['seed'])
        arms.append(dict(credit=credit,prior=prior,seeds=[j['seed'] for j in members],
                         metrics={k:_distribution([j['metrics'][k] for j in members]) for k in METRICS},
                         improvement={k:_distribution([j['metrics'][k]-j['source_metrics'][k] for j in members]) for k in METRICS},
                         wins=sum(j['metrics']['wins'] for j in members),
                         episodes=sum(j['metrics']['episodes'] for j in members),runs=[j['run'] for j in members]))
    wins=any(a['wins'] for a in arms)
    keys=METRICS if wins else METRICS[1:]
    ordered=sorted(arms,key=lambda a:tuple(a['metrics'][k]['mean'] for k in keys),reverse=True)
    return dict(selection_basis='validation_wins_then_progress' if wins else 'progress_only_no_win_evidence',
                selected={k:ordered[0][k] for k in ('credit','prior','runs')},arms=arms,
                interpretation='One prespecified continuation, not a fresh independent replication. Validation seeds are reused for selection; final test must remain separate.')


def _validate_resume_jobs(expected, actual):
    """The stored fingerprint alone cannot authenticate edited immutable job fields."""
    by_run={job['run']:job for job in actual}
    if len(by_run)!=len(actual) or set(by_run)!={job['run'] for job in expected}:
        raise ValueError('continuation job identity changed on resume')
    mutable={'status','training_seconds','timing_complete'}
    for planned in expected:
        saved=by_run[planned['run']]
        if any(saved.get(key)!=value for key,value in planned.items() if key not in mutable):
            raise ValueError('continuation job identity changed on resume: '+planned['run'])


def _verify_original_manifest(original):
    """Reconstruct the immutable original E2 definition, excluding its result fields."""
    fields=('seed','credit','prior','run','config','updates','decisions')
    try:
        identity={key:original[key] for key in ('protocol','seed_schema','source','validation_episodes_per_deck','validation_split')}
        identity['jobs']=[{key:job[key] for key in fields} for job in original['jobs']]
    except KeyError as exc:
        raise ValueError('original experiment identity is incomplete') from exc
    if (identity['protocol']!=PROTOCOL or identity['seed_schema']!=SEED_SCHEMA or
            identity['validation_split']!='validation' or
            _fingerprint(identity)!=original.get('fingerprint')):
        raise ValueError('original experiment identity differs from its preregistered fingerprint')


def _lineage_checkpoint(root, directory, job, fingerprint, owner):
    """Bind a separate run to its source before copying or accepting any checkpoint."""
    from balatro_ai.checkpoint import atomic_copy
    source=root/job['source_run']/'checkpoints/latest.pt'
    if directory.resolve()==source.parent.parent.resolve():
        raise ValueError('continuation directory aliases an original run')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=job['source_checkpoint_sha256']:
        raise ValueError('original finalist checkpoint changed')
    ck=directory/'checkpoints/latest.pt'
    ck.parent.mkdir(parents=True,exist_ok=True)
    marker=directory/'continuation-origin.json'
    binding=dict(format_version=1,manifest_fingerprint=fingerprint,owner_manifest=owner,
                 source_run=job['source_run'],source_checkpoint_sha256=job['source_checkpoint_sha256'],
                 source_updates=job['source_updates'],source_decisions=job['source_decisions'],
                 config_sha256=_fingerprint(job['config']))
    if marker.exists():
        if _read(marker)!=binding:
            raise ValueError('continuation origin binding differs from the selected source/manifest')
    else:
        if ck.exists():
            raise ValueError('refusing an unbound existing continuation checkpoint')
        # Write the receipt first: a crash before the copy can safely retry the same source.
        _save(marker,binding)
    if not ck.exists():
        atomic_copy(source,ck)
    return ck


def _checkpoint_progress(path, job):
    import torch
    if job['status']=='completed' and hashlib.sha256(path.read_bytes()).hexdigest()!=job.get('checkpoint_sha256'):
        raise ValueError('completed checkpoint changed after its bound evaluation')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved.get('format_version')!=1 or saved['config']!=job['config']:
        raise ValueError('finalist checkpoint configuration/format changed')
    progress=saved['progress'];done=progress['update']
    if not job['source_updates']<=done<=job['updates']:
        raise ValueError('finalist exceeds extension budget')
    batch=job['config']['num_envs']*job['config']['horizon']
    expected=job['source_decisions']+(done-job['source_updates'])*batch
    if progress['steps']!=expected:
        raise ValueError('persisted checkpoint decision count differs from its absolute budget')
    if job['status']=='completed' and done!=job['updates']:
        raise ValueError('completed checkpoint has not reached the absolute budget')
    return progress


def run(args):
    from balatro_ai.train import run_lock
    original_path=Path(args.from_manifest).resolve()
    original_bytes=original_path.read_bytes()
    original=json.loads(original_bytes)
    _verify_original_manifest(original)
    jobs=continuation_plan(original,args.decisions,args.prefix)
    current=source_identity(jobs[0]['config'])
    if current != original['source']:
        raise ValueError('core source/native schema changed since the original factorial')
    identity=dict(protocol='winless-two-finalist-continuation-v2',
                  original_sha256=hashlib.sha256(original_bytes).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source=current,jobs=jobs,additional_decisions=args.decisions,
                  validation_episodes_per_deck=original['validation_episodes_per_deck'])
    destination=Path(args.output).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    root=Path(args.runs).resolve()
    if destination==original_path:
        raise ValueError('continuation output must not replace the original manifest')
    try:owner=destination.relative_to(root).as_posix()
    except ValueError:owner=str(destination)
    with run_lock(destination.parent):
        if destination.exists():
            manifest=_read(destination)
            if manifest['fingerprint']!=_fingerprint(identity):
                raise ValueError('continuation protocol changed on resume')
            _validate_resume_jobs(jobs,manifest['jobs'])
        else:
            manifest={**identity,'fingerprint':_fingerprint(identity),'status':'running','started_at':time.time()}
            _save(destination,manifest)
        for job in manifest['jobs']:
            directory=root/job['run'];directory.mkdir(parents=True,exist_ok=True)
            ck=_lineage_checkpoint(root,directory,job,manifest['fingerprint'],owner)
            done=_checkpoint_progress(ck,job)['update']
            config=directory/'experiment-config.json';_save(config,job['config'])
            if job['status']=='training' or (job['status']=='pending' and done>job['source_updates']):
                job['timing_complete']=False
            if done<job['updates']:
                job['status']='training';_save(destination,manifest)
                start=time.perf_counter()
                cmd=[sys.executable,'-m','balatro_ai.train','--config',str(config),'--run',str(directory),
                     '--resume','auto','--updates',str(job['updates']-done)]
                with (directory/'experiment-train.log').open('a',encoding='utf8') as f:
                    proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                job['training_seconds']+=time.perf_counter()-start;_save(destination,manifest)
                if proc.returncode:raise RuntimeError('continuation trainer failed: '+job['run'])
            latest=_read(directory/'latest.json')
            persisted=_checkpoint_progress(ck,job)
            if (persisted['update']!=job['updates'] or persisted['steps']!=job['decisions'] or
                    latest['update']!=persisted['update'] or latest['steps']!=persisted['steps'] or
                    latest['status']!='completed'):
                raise RuntimeError('continuation did not reach equal actual decision budget')
            job['status']='validating';_save(destination,manifest)
            sha=hashlib.sha256(ck.read_bytes()).hexdigest()
            ep_per_deck=manifest['validation_episodes_per_deck']
            def evidence():
                result=_read(directory/'evaluation.json');eid=result['eval_id']
                if Path(eid).name!=eid or any(c in eid for c in '/\\:'):
                    raise ValueError('invalid validation ID')
                rows=[json.loads(line) for line in (directory/f'{eid}-episodes.jsonl').read_text(encoding='utf8').splitlines() if line]
                validate_evaluation(result,rows,job['updates'],ep_per_deck,sha)
                return result,rows
            try: result,rows=evidence()
            except (ValueError,KeyError,OSError):
                cmd=[sys.executable,'-m','balatro_ai.evaluate','--checkpoint',str(ck),'--run',str(directory),
                     '--split','validation','--stakes','1','--all-decks','--episodes',str(ep_per_deck),
                     '--num-envs',str(args.eval_envs),'--threads',str(args.eval_threads),'--device',args.eval_device]
                with (directory/'experiment-eval.log').open('a',encoding='utf8') as f:
                    proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                if proc.returncode:raise RuntimeError('continuation evaluator failed: '+job['run'])
                result,rows=evidence()
            seconds=(job['source_training_seconds']+job['training_seconds']
                     if job['source_timing_complete'] and job['timing_complete'] else None)
            job['metrics']=result_metrics(result,rows,latest,seconds)
            if not job['metrics']['quality_valid']:
                job['status']='quality_failure';_save(destination,manifest)
                raise RuntimeError('continuation quality failure: '+job['run'])
            job.update(status='completed',checkpoint_sha256=sha,eval_id=result['eval_id'],completed_at=time.time())
            _save(destination,manifest)
            print(json.dumps(dict(run=job['run'],metrics={k:job['metrics'][k] for k in METRICS})),flush=True)
        manifest.update(status='completed',summary=summarize(manifest['jobs']),completed_at=time.time())
        _save(destination,manifest)
        return manifest['summary']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-manifest',required=True)
    p.add_argument('--output',default='runs/experiments/e2-continuation/manifest.json')
    p.add_argument('--runs',default='runs');p.add_argument('--prefix',default='exp2-v3ext')
    p.add_argument('--decisions',type=int,default=1048576,help='Additional accepted decisions per finalist/seed')
    p.add_argument('--eval-envs',type=int,default=32);p.add_argument('--eval-threads',type=int,default=4)
    p.add_argument('--eval-device',choices=['cpu','cuda','auto'],default='cuda')
    args=p.parse_args()
    if min(args.eval_envs,args.eval_threads)<1:p.error('positive evaluation counts required')
    print(json.dumps(run(args),indent=2))


if __name__=='__main__':main()
