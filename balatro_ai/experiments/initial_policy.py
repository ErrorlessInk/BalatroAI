"""Six zero-update controls for the completed E2 seed/prior factorial.

The existing trainer creates every initial policy with --updates 0. Original
training runs and the prespecified continuation are read-only inputs. This
diagnostic reports trained-minus-initial progress, without selecting new arms.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

from balatro_ai.evaluation_utils import DECKS
from .learning import (METRICS, PROTOCOL, SEED_SCHEMA, _distribution, _fingerprint, _read, _save,
                       result_metrics, source_identity, validate_evaluation)

INITIAL_PROTOCOL = 'paired-initial-policy-control-v1'
EVIDENCE_FIELDS = ('eval_id', 'evaluation_sha256', 'episodes_sha256')


def _name(value):
    if not isinstance(value, str) or not value or any(
            c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in value):
        raise ValueError('run prefix and artifact names must be simple directory names')
    return value


def read_original(path):
    """Parse and hash the same byte snapshot, even if the path is replaced later."""
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def initial_plan(original, prefix):
    fields = ('seed', 'credit', 'prior', 'run', 'config', 'updates', 'decisions')
    try:
        identity = {k:original[k] for k in ('protocol', 'seed_schema', 'source',
                                          'validation_episodes_per_deck', 'validation_split')}
        identity['jobs'] = [{k:j[k] for k in fields} for j in original['jobs']]
    except KeyError as exc:
        raise ValueError('original experiment identity is incomplete') from exc
    if (identity['protocol'] != PROTOCOL or identity['seed_schema'] != SEED_SCHEMA
            or identity['validation_split'] != 'validation'
            or _fingerprint(identity) != original.get('fingerprint')):
        raise ValueError('original experiment identity differs from its frozen fingerprint')
    rows = original['jobs']
    seeds = sorted({j['seed'] for j in rows})
    cells = {(j['seed'], j['credit'], j['prior']) for j in rows}
    expected = {(s,c,p) for s in seeds for c in ('primitive','macro') for p in (.7,4.)}
    if len(rows) != 12 or len(seeds) != 3 or cells != expected:
        raise ValueError('initial controls require all 12 paired original jobs and three seeds')
    if original.get('status') != 'completed' or any(
            j.get('status') != 'completed' or not j.get('metrics', {}).get('quality_valid') for j in rows):
        raise ValueError('all original jobs must have completed quality-controlled validation')
    if original['validation_episodes_per_deck'] != 32:
        raise ValueError('initial controls require the original 15 x 32 validation budget')
    if len({j['decisions'] for j in rows}) != 1 or any(
            j['decisions'] <= 0 or j['updates']*j['config']['num_envs']*j['config']['horizon'] != j['decisions']
            for j in rows):
        raise ValueError('original actual decision budgets must be equal and match their updates')
    normalized = []
    for j in rows:
        cfg = j['config']
        if (cfg.get('seed') != j['seed'] or cfg.get('score_prior') != j['prior']
                or cfg.get('credit_assignment') != j['credit'] or cfg.get('stakes') != [1]
                or cfg.get('decks') != list(DECKS) or cfg.get('universal_decks') is not True
                or cfg.get('curriculum') is not False or cfg.get('eval_every') != 0):
            raise ValueError('original configuration does not match the frozen paired experiment')
        normalized.append({k:v for k,v in cfg.items() if k not in ('seed','score_prior','credit_assignment')})
    if any(cfg != normalized[0] for cfg in normalized):
        raise ValueError('original configurations differ beyond seed, prior and credit assignment')
    names = {_name(j['run']) for j in rows}
    if len(names) != 12:
        raise ValueError('original run identities must be unique')
    _name(prefix)
    if any(name == prefix or name.startswith(prefix+'-') for name in names):
        raise ValueError('initial prefix overlaps an original experiment namespace')
    jobs = []
    for seed in seeds:
        for prior in (.7,4.):
            members = [j for j in rows if (j['seed'],j['prior']) == (seed,prior)]
            source = next(j for j in members if j['credit'] == 'primitive')
            jobs.append(dict(seed=seed, prior=prior, run=f'{prefix}-{seed}-'+('p07' if prior==.7 else 'p40'),
                             config=copy.deepcopy(source['config']), updates=0, decisions=0,
                             trained_runs=sorted(j['run'] for j in members), status='pending'))
    return jobs


def require_source(expected, config):
    if source_identity(config) != expected:
        raise ValueError('core source/native schema changed since the frozen original experiment')


def check_paths(original, jobs, root, original_path, destination):
    root, original_path, destination = (p.resolve() for p in (root,original_path,destination))
    protected = [(root/_name(j['run'])).resolve() for j in original['jobs']]
    if destination == original_path or any(destination.is_relative_to(p) for p in protected):
        raise ValueError('initial output must not overwrite original experiment evidence')
    for j in jobs:
        path = (root/_name(j['run'])).resolve()
        if path.parent != root or any(path == p or path.is_relative_to(p) for p in protected):
            raise ValueError('initial directory aliases an original run or escapes the runs directory')
        if destination == path or destination.is_relative_to(path):
            raise ValueError('initial manifest must be separate from its model run directories')


def bind_origin(directory, job, fingerprint, owner, original_sha256):
    binding = dict(protocol=INITIAL_PROTOCOL, manifest_fingerprint=fingerprint, owner_manifest=owner,
                   original_manifest_sha256=original_sha256, config_sha256=_fingerprint(job['config']),
                   seed=job['seed'], prior=job['prior'], trained_runs=job['trained_runs'], updates=0, decisions=0)
    marker = directory/'initial-policy-origin.json'
    if marker.exists():
        if _read(marker) != binding:
            raise ValueError('initial-policy origin binding changed')
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError('refusing an unbound existing initial-policy run/checkpoint')
        directory.mkdir(parents=True, exist_ok=True)
        _save(marker, binding)


def check_checkpoint(path, job, schema, require_runtime=False):
    import torch
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if job.get('checkpoint_sha256') and digest != job['checkpoint_sha256']:
        raise ValueError('bound checkpoint hash changed')
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    if saved.get('format_version') != 1 or saved.get('config') != job['config']:
        raise ValueError('checkpoint configuration or format changed')
    if saved.get('schema') != schema:
        raise ValueError('checkpoint schema differs from the frozen source')
    if require_runtime and (saved.get('python') != platform.python_version()
                            or saved.get('torch_version') != str(torch.__version__)):
        raise ValueError('Python/PyTorch runtime differs from the frozen initialization implementation')
    progress = saved['progress']
    if progress.get('update') != job['updates'] or progress.get('steps') != job['decisions']:
        raise ValueError('checkpoint does not match its exact update/decision budget (initial policies require zero)')
    if not saved.get('model'):
        raise ValueError('checkpoint has no model state')
    return digest, progress


def read_evaluation(directory, update, per_deck, checkpoint_sha256, expected=None):
    raw = (directory/'evaluation.json').read_bytes()
    result = json.loads(raw)
    try:
        eid = _name(result['eval_id'])
    except (ValueError,KeyError) as exc:
        raise ValueError('validation artifact mismatch: evaluation ID') from exc
    episode_bytes = (directory/f'{eid}-episodes.jsonl').read_bytes()
    rows = [json.loads(line) for line in episode_bytes.splitlines() if line.strip()]
    validate_evaluation(result, rows, update, per_deck, checkpoint_sha256)
    identity = dict(eval_id=eid, evaluation_sha256=hashlib.sha256(raw).hexdigest(),
                    episodes_sha256=hashlib.sha256(episode_bytes).hexdigest())
    if expected is not None and any(expected.get(k) != identity[k] for k in EVIDENCE_FIELDS):
        raise ValueError('completed validation artifact binding changed')
    return result, rows, identity


def trained_evidence(original, root):
    """Recheck source checkpoints and natural validation without writing their runs."""
    records = []
    for j in original['jobs']:
        directory = root/j['run']
        sha, _ = check_checkpoint(directory/'checkpoints/latest.pt', j, original['source']['schema'], require_runtime=True)
        result, rows, binding = read_evaluation(directory, j['updates'], 32, sha)
        if binding['eval_id'] != j.get('eval_id'):
            raise ValueError('original evaluation ID no longer matches its manifest')
        latest = _read(directory/'latest.json')
        if latest.get('status') != 'completed' or latest.get('update') != j['updates'] or latest.get('steps') != j['decisions']:
            raise ValueError('original run no longer has its exact completed decision budget')
        metrics = result_metrics(result, rows, latest, None)
        if not metrics['quality_valid'] or any(not math.isclose(metrics[k], j['metrics'][k], rel_tol=1e-10, abs_tol=1e-12)
                                              for k in (*METRICS,'wins','episodes')):
            raise ValueError('original metrics disagree with their bound natural validation evidence')
        records.append(dict(run=j['run'], checkpoint_sha256=sha, updates=j['updates'],
                            decisions=j['decisions'], **binding))
    return records


def validate_resume_jobs(expected, actual):
    by_run = {j['run']:j for j in actual}
    if len(by_run) != len(actual) or set(by_run) != {j['run'] for j in expected}:
        raise ValueError('initial-policy job identity changed on resume')
    for planned in expected:
        if any(by_run[planned['run']].get(k) != v for k,v in planned.items() if k != 'status'):
            raise ValueError('initial-policy job identity changed on resume: '+planned['run'])


def initialize_control(directory, job, manifest, destination):
    checkpoint = directory/'checkpoints/latest.pt'
    config = directory/'experiment-config.json'
    if config.exists() and _read(config) != job['config']:
        raise ValueError('initial-policy configuration changed on disk')
    if not config.exists():
        _save(config, job['config'])
    if not checkpoint.exists():
        if job.get('checkpoint_sha256') or job.get('status') == 'completed':
            raise ValueError('bound initial checkpoint is missing; refusing to replace it')
        require_source(manifest['source'], job['config'])
        job['status'] = 'initializing'
        _save(destination, manifest)
        command = [sys.executable, '-m', 'balatro_ai.train', '--config', str(config),
                   '--run', str(directory), '--updates', '0']
        with (directory/'initialization.log').open('a', encoding='utf-8') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            job['status'] = 'initialization_failed'; _save(destination, manifest)
            raise RuntimeError('zero-update trainer failed: '+str(directory/'initialization.log'))
    elif not job.get('checkpoint_sha256') and job.get('status') not in ('initializing','initialization_failed'):
        raise ValueError('refusing an unbound initial checkpoint without recorded initialization')
    require_source(manifest['source'], job['config'])
    sha, _ = check_checkpoint(checkpoint, job, manifest['source']['schema'], require_runtime=True)
    latest = _read(directory/'latest.json')
    if latest.get('update') != 0 or latest.get('steps') != 0 or latest.get('status') != 'completed':
        raise ValueError('initial trainer did not complete its exact zero-decision budget')
    job['checkpoint_sha256'] = sha
    if job['status'] != 'completed': job['status'] = 'initialized'
    _save(destination, manifest)
    return checkpoint, latest


def paired_summary(original, jobs):
    expected = {(j['seed'],j['prior']) for j in original['jobs']}
    by_key = {(j['seed'],j['prior']):j for j in jobs}
    if len(jobs) != 6 or len(by_key) != 6 or set(by_key) != expected:
        raise ValueError('paired summary requires all six unique initial policies')
    if any(j.get('status') != 'completed' or not j.get('metrics',{}).get('quality_valid') for j in jobs):
        raise ValueError('initial-policy quality failure')
    pairs = []
    for trained in sorted(original['jobs'], key=lambda j:(j['seed'],j['credit'],j['prior'])):
        initial = by_key[trained['seed'],trained['prior']]
        pairs.append(dict(seed=trained['seed'], credit=trained['credit'], prior=trained['prior'],
                          trained_run=trained['run'], initial_run=initial['run'],
                          trained_checkpoint_sha256=trained['checkpoint_sha256'],
                          initial_checkpoint_sha256=initial['checkpoint_sha256'],
                          trained={k:trained['metrics'][k] for k in METRICS},
                          initial={k:initial['metrics'][k] for k in METRICS},
                          delta={k:trained['metrics'][k]-initial['metrics'][k] for k in METRICS}))
    arms = []
    for credit,prior in sorted({(p['credit'],p['prior']) for p in pairs}):
        members = [p for p in pairs if (p['credit'],p['prior']) == (credit,prior)]
        arms.append(dict(credit=credit, prior=prior, seeds=[p['seed'] for p in members],
                         delta={k:_distribution([p['delta'][k] for p in members]) for k in METRICS}))
    return dict(protocol=INITIAL_PROTOCOL, pairs=pairs, arms=arms, delta_direction='trained_minus_initial',
                interpretation='Paired progress diagnostic only, not new hyperparameter selection or evidence of a win-rate benefit. '
                               'The same six initial controls and validation seeds are reused across credit arms; they are not independent replications.')


def run(args):
    from balatro_ai.train import run_lock
    import torch
    original_path = Path(args.from_manifest).resolve()
    original, original_sha = read_original(original_path)
    jobs = initial_plan(original, args.prefix)
    root, destination = Path(args.runs).resolve(), Path(args.output).resolve()
    check_paths(original, jobs, root, original_path, destination)
    require_source(original['source'], jobs[0]['config'])
    evidence = trained_evidence(original, root)
    identity = dict(protocol=INITIAL_PROTOCOL, original_sha256=original_sha,
                    original_fingerprint=original['fingerprint'], source=original['source'],
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    runtime=dict(python=platform.python_version(), torch_version=str(torch.__version__)),
                    jobs=copy.deepcopy(jobs), trained_evidence=evidence, seed_schema=SEED_SCHEMA,
                    validation_split='validation', validation_episodes_per_deck=32,
                    evaluation=dict(num_envs=args.eval_envs, threads=args.eval_threads, device=args.eval_device))
    fingerprint = _fingerprint(identity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try: owner = destination.relative_to(root).as_posix()
    except ValueError: owner = str(destination)
    with run_lock(destination.parent):
        if destination.exists():
            manifest = _read(destination)
            if manifest.get('fingerprint') != fingerprint or any(
                    manifest.get(k) != v for k,v in identity.items() if k != 'jobs'):
                raise ValueError('initial-policy source/configuration/protocol binding changed on resume')
            validate_resume_jobs(jobs, manifest['jobs'])
        else:
            manifest = dict(identity, fingerprint=fingerprint, status='running', started_at=time.time())
            _save(destination, manifest)
        for job in manifest['jobs']:
            require_source(manifest['source'], job['config'])
            directory = root/job['run']
            bind_origin(directory, job, fingerprint, owner, original_sha)
            checkpoint, latest = initialize_control(directory, job, manifest, destination)
            expected = {k:job[k] for k in EVIDENCE_FIELDS} if job['status']=='completed' else None
            if not (directory/'evaluation.json').exists():
                if job['status'] == 'completed':
                    raise ValueError('completed initial validation is missing')
                job['status'] = 'validating'; _save(destination, manifest)
                command = [sys.executable, '-m', 'balatro_ai.evaluate', '--checkpoint', str(checkpoint),
                           '--run', str(directory), '--split', 'validation', '--stakes', '1', '--all-decks',
                           '--episodes', '32', '--num-envs', str(args.eval_envs), '--threads', str(args.eval_threads),
                           '--device', args.eval_device]
                with (directory/'initial-evaluation.log').open('a', encoding='utf-8') as log:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError('initial-policy evaluator failed: '+str(directory/'initial-evaluation.log'))
            require_source(manifest['source'], job['config'])
            check_checkpoint(checkpoint, job, manifest['source']['schema'], require_runtime=True)
            result, rows, binding = read_evaluation(directory, 0, 32, job['checkpoint_sha256'], expected)
            metrics = result_metrics(result, rows, latest, None)
            if not metrics['quality_valid']:
                raise ValueError('initial-policy natural validation failed its quality checks')
            if job['status']=='completed' and job.get('metrics') != metrics:
                raise ValueError('completed initial metrics changed')
            job.update(status='completed', metrics=metrics, completed_at=time.time(), **binding)
            _save(destination, manifest)
            print(json.dumps(dict(run=job['run'], seed=job['seed'], prior=job['prior'],
                                  metrics={k:metrics[k] for k in METRICS})), flush=True)
        manifest.update(status='completed', summary=paired_summary(original,manifest['jobs']), completed_at=time.time())
        _save(destination, manifest)
        return manifest['summary']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-manifest', required=True)
    parser.add_argument('--prefix', default='exp2-v3initial')
    parser.add_argument('--output', default='runs/experiments/e2-initial/manifest.json')
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--eval-envs', type=int, default=32)
    parser.add_argument('--eval-threads', type=int, default=4)
    parser.add_argument('--eval-device', choices=['cpu','cuda','auto'], default='cuda')
    args = parser.parse_args(argv)
    if min(args.eval_envs,args.eval_threads) < 1:
        parser.error('evaluation environment and thread counts must be positive')
    print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
