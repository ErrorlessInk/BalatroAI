"""Frozen paired schema-4 learning experiment: sparse versus progress reward 0.5.

Each job trains uninterrupted, then evaluates final and (when available) midpoint
checkpoints on the same validation identities. Only final checkpoints select an
arm. Resuming this driver verifies or finishes artifact collection; it never
resumes a partially trained job. Use a fresh prefix to preserve failed evidence.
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
import random
import subprocess
import sys
import time

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA
from .learning import (_distribution, _fingerprint, _read, _save, result_metrics,
                       source_identity as learning_source_identity, validate_evaluation)

PROTOCOL = 'public-memory-progress-paired-v1'
DEFAULT_SEEDS = [104729, 130363, 155921]
DEFAULT_DECISIONS = 1048576
SHUFFLE_SEED = 873421
SCALES = (0., .5)
METRICS = ('win_rate', 'reach_ante4', 'mean_rounds', 'mean_max_ante', 'reach_ante8', 'mean_ante')
SELECTION_METRICS = ('win_rate', 'reach_ante4', 'mean_rounds')
FAULTS = ('refusals', 'rebuild_errors', 'overflows')
EVIDENCE_FIELDS = ('eval_id', 'evaluation_sha256', 'episodes_sha256')


def _name(value: str) -> str:
    if not isinstance(value, str) or not value or any(
            ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for ch in value):
        raise ValueError('run prefix and artifact names must be simple directory names')
    return value


def build_plan(base: dict, seeds: list[int], decisions: int, prefix: str) -> list[dict]:
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)):
        raise ValueError('training seeds must be nonempty, unique nonnegative integers below 2**63')
    _name(prefix)
    if any(type(base.get(k)) is not int or base[k] <= 0 for k in ('num_envs', 'horizon')):
        raise ValueError('environments and horizon must be positive integers')
    batch = base['num_envs'] * base['horizon']
    if type(decisions) is not int or decisions <= 0 or decisions % batch:
        raise ValueError('decision budget must be a positive multiple of environments times horizon')
    updates = decisions // batch
    midpoint = updates // 2 if updates >= 2 and updates % 2 == 0 else None
    jobs = []
    for seed in seeds:
        for scale in SCALES:
            cfg = copy.deepcopy(base)
            cfg.update(seed=seed, decks=list(DECKS), universal_decks=True, stakes=[1],
                       curriculum=False, credit_assignment='primitive', score_prior=4.,
                       progress_reward_scale=scale, gamma=1., phase_advantage_norm=True,
                       eval_every=0, save_every=midpoint or updates,
                       inspect_every=min(8, updates), print_every=min(8, updates))
            arm = 'sparse' if scale == 0. else 'progress050'
            jobs.append(dict(seed=seed, progress_reward_scale=scale, arm=arm,
                             run=f'{prefix}-{seed}-{arm}', config=cfg, updates=updates,
                             decisions=decisions, midpoint_update=midpoint))
    random.Random(SHUFFLE_SEED).shuffle(jobs)
    return jobs


def source_identity(config: dict) -> dict:
    """Include the reused implementation, this driver, binary, schema and runtime."""
    import torch
    identity = learning_source_identity(config)
    identity['python_sha256']['experiments/public_memory.py'] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    identity['runtime'] = dict(python=platform.python_version(), torch=str(torch.__version__),
                               torch_cuda=torch.version.cuda, platform=platform.system())
    expected = dict(schema_version=4, action_version=3, global_dim=1112, entity_count=96,
                    entity_dim=57, candidate_dim=40, inventory_count=128, inventory_dim=8)
    if any(identity['schema'].get(k) != v for k, v in expected.items()):
        raise ValueError('public-memory experiment requires the complete schema-4 native interface')
    return identity


def require_source(expected: dict, config: dict) -> None:
    if source_identity(config) != expected:
        raise ValueError('source, native binary, schema or runtime changed since the frozen manifest')


def validate_resume_jobs(expected: list[dict], actual: list[dict]) -> None:
    if len(expected) != len(actual) or any(
            any(row.get(k) != v for k, v in planned.items())
            for planned, row in zip(expected, actual)):
        raise ValueError('experiment job identity, configuration or prespecified order changed on resume')


def validate_resume_manifest(identity: dict, manifest: dict) -> None:
    if (manifest.get('fingerprint') != _fingerprint(identity) or any(
            manifest.get(k) != v for k, v in identity.items() if k != 'jobs')):
        raise ValueError('resume protocol/source/configuration differs from frozen experiment manifest')
    validate_resume_jobs(identity['jobs'], manifest.get('jobs', []))


def validate_job_bindings(job: dict) -> None:
    status = job.get('status')
    if status not in {'pending', 'training', 'training_failed', 'trained', 'completed'}:
        raise ValueError('unknown experiment job status')
    if status in {'trained', 'completed'} and any(
            not job.get(k) for k in ('checkpoint_sha256', 'latest_sha256', 'config_sha256')):
        raise ValueError('completed training artifact binding is missing')
    if status == 'completed':
        if not isinstance(job.get('metrics'), dict) or any(
                not job.get('evaluation', {}).get(k) for k in EVIDENCE_FIELDS):
            raise ValueError('completed final validation binding is missing')
        if job['midpoint_update'] is not None:
            mid = job.get('midpoint', {})
            if (not mid.get('checkpoint') or not mid.get('checkpoint_sha256')
                    or mid.get('diagnostics_only') is not True or not isinstance(mid.get('metrics'), dict)
                    or any(not mid.get('evaluation', {}).get(k) for k in EVIDENCE_FIELDS)):
                raise ValueError('completed midpoint diagnostic binding is missing')


def bind_origin(directory: Path, job: dict, fingerprint: str, owner: str) -> None:
    binding = dict(protocol=PROTOCOL, manifest_fingerprint=fingerprint, owner_manifest=owner,
                   config_sha256=_fingerprint(job['config']), seed=job['seed'],
                   progress_reward_scale=job['progress_reward_scale'], updates=job['updates'],
                   decisions=job['decisions'], midpoint_update=job['midpoint_update'])
    marker = directory/'public-memory-origin.json'
    if marker.exists():
        if _read(marker) != binding:
            raise ValueError('public-memory origin binding changed: '+str(directory))
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError('refusing an unbound existing run/checkpoint: '+str(directory))
        directory.mkdir(parents=True, exist_ok=True)
        _save(marker, binding)


def _check_progress(progress: dict, update: int, decisions: int) -> None:
    if progress.get('update') != update or progress.get('steps') != decisions:
        raise ValueError('checkpoint must contain the exact uninterrupted update/decision budget; '
                         'partial jobs are preserved and cannot be resumed by this protocol')
    if progress.get('restarts') != 0:
        raise ValueError('uninterrupted experiment cannot contain a training restart')
    stats, train = progress.get('stats', {}), progress.get('train', {})
    if (any(stats.get(k) != 0 for k in FAULTS)
            or stats.get('decisions') != decisions or stats.get('engine_steps') != decisions
            or train.get('censored_episodes') != 0
            or train.get('attempts') != train.get('episodes')
            or any(train.get('censored_by_reason', {}).values())):
        raise ValueError('training quality failure: require exact actual decisions, zero faults and natural completion')


def check_checkpoint(path: Path, job: dict, schema: dict, *, update: int | None = None,
                     expected_sha256: str | None = None) -> tuple[str, dict]:
    import torch
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('bound checkpoint hash changed: '+str(path))
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    if saved.get('format_version') != 1 or saved.get('config') != job['config']:
        raise ValueError('checkpoint configuration or format changed')
    if saved.get('schema') != schema:
        raise ValueError('checkpoint schema differs from the frozen source')
    if (saved.get('python') != platform.python_version()
            or saved.get('torch_version') != str(torch.__version__)):
        raise ValueError('checkpoint Python/PyTorch runtime differs from the frozen implementation')
    target = job['updates'] if update is None else update
    decisions = target * job['config']['num_envs'] * job['config']['horizon']
    progress = saved['progress']
    _check_progress(progress, target, decisions)
    if not saved.get('model'):
        raise ValueError('checkpoint has no model state')
    return digest, progress


def read_latest(directory: Path, job: dict, schema: dict, progress: dict,
                expected_sha256: str | None = None) -> tuple[dict, str]:
    raw = (directory/'latest.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('completed trainer status hash changed')
    latest = json.loads(raw)
    if (latest.get('status') != 'completed' or latest.get('config') != job['config']
            or latest.get('schema') != schema):
        raise ValueError('trainer did not finish the frozen configuration/schema')
    _check_progress(latest, job['updates'], job['decisions'])
    if any(latest.get(k) != progress.get(k) for k in ('update', 'steps', 'restarts', 'stats', 'train')):
        raise ValueError('trainer status and checkpoint progress disagree')
    return latest, digest


def archive_midpoint(directory: Path, job: dict, schema: dict, expected: dict | None = None) -> dict | None:
    midpoint = job['midpoint_update']
    if midpoint is None:
        if expected is not None:
            raise ValueError('odd update budget cannot have a bound midpoint')
        return None
    relative = f'checkpoints/update-{midpoint:06d}.pt'
    archive = directory/relative
    if expected is not None:
        if expected.get('checkpoint') != relative or expected.get('update') != midpoint:
            raise ValueError('midpoint archive binding changed')
        if not archive.exists():
            raise ValueError('bound midpoint checkpoint is missing; refusing to replace it')
        sha, _ = check_checkpoint(archive, job, schema, update=midpoint,
                                  expected_sha256=expected['checkpoint_sha256'])
    else:
        from balatro_ai.checkpoint import atomic_copy
        previous = directory/'checkpoints/previous.pt'
        sha, _ = check_checkpoint(previous, job, schema, update=midpoint)
        if archive.exists():
            check_checkpoint(archive, job, schema, update=midpoint, expected_sha256=sha)
        else:
            atomic_copy(previous, archive)
            check_checkpoint(archive, job, schema, update=midpoint, expected_sha256=sha)
    binding = dict(checkpoint=relative, checkpoint_sha256=sha, update=midpoint,
                   decisions=midpoint*job['config']['num_envs']*job['config']['horizon'],
                   diagnostics_only=True)
    if expected is not None and any(expected.get(k) != v for k, v in binding.items()):
        raise ValueError('midpoint archive binding changed')
    return binding


def read_evaluation(directory: Path, update: int, per_deck: int, checkpoint_sha256: str,
                    expected: dict | None = None) -> tuple[dict, list[dict], dict]:
    raw = (directory/'evaluation.json').read_bytes()
    result = json.loads(raw)
    try:
        eid = _name(result['eval_id'])
    except (ValueError, KeyError) as exc:
        raise ValueError('validation artifact mismatch: evaluation ID') from exc
    episode_bytes = (directory/f'{eid}-episodes.jsonl').read_bytes()
    rows = [json.loads(line) for line in episode_bytes.splitlines() if line.strip()]
    validate_evaluation(result, rows, update, per_deck, checkpoint_sha256)
    if any(result.get(k, 0) != 0 for k in ('search_refusals', 'search_observer_refusals')):
        raise ValueError('validation artifact mismatch: search faults')
    for row in rows:
        maximum = row.get('max_ante')
        if (type(maximum) not in (int, float) or not math.isfinite(maximum)
                or maximum < max(1, row['ante'])):
            raise ValueError('schema-4 validation requires a valid historical max_ante, without legacy fallback')
    binding = dict(eval_id=eid, evaluation_sha256=hashlib.sha256(raw).hexdigest(),
                   episodes_sha256=hashlib.sha256(episode_bytes).hexdigest())
    if expected is not None and any(expected.get(k) != binding[k] for k in EVIDENCE_FIELDS):
        raise ValueError('completed validation artifact binding changed')
    return result, rows, binding


def summarize_experiment(rows: list[dict], seeds: list[int]) -> dict:
    expected = {(s, scale) for s in seeds for scale in SCALES}
    actual = [(r['seed'], r['progress_reward_scale']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('incomplete or duplicate paired experiment cells')
    budgets, evaluations = set(), set()
    for row in rows:
        metrics = row.get('metrics', {})
        if (row.get('status') != 'completed' or metrics.get('quality_valid') is not True
                or metrics.get('reach_uses_legacy_terminal_ante') is not False
                or any(metrics.get('faults', {}).get(k) != 0 for k in FAULTS)
                or metrics.get('decisions') != row['decisions']
                or row['decisions'] != row['updates']*row['config']['num_envs']*row['config']['horizon']
                or not all(math.isfinite(metrics.get(k, float('nan'))) for k in METRICS)):
            raise ValueError('experiment quality failure: require exact budgets, historical reach, zero faults and natural completion')
        budgets.add(row['decisions'])
        evaluations.add(metrics['episodes'])
    if len(budgets) != 1 or len(evaluations) != 1 or next(iter(evaluations)) <= 0:
        raise ValueError('all paired jobs must have equal positive training and validation budgets')
    by = {(r['seed'], r['progress_reward_scale']): r for r in rows}
    arms = []
    for scale in SCALES:
        members = [by[s, scale] for s in seeds]
        arms.append(dict(progress_reward_scale=scale, runs=[r['run'] for r in members],
                         wins=sum(r['metrics']['wins'] for r in members),
                         episodes=sum(r['metrics']['episodes'] for r in members),
                         metrics={k: _distribution([r['metrics'][k] for r in members]) for k in METRICS}))
    # Stable sort preserves the prespecified sparse choice on an exact tie.
    ordered = sorted(arms, key=lambda a: tuple(a['metrics'][k]['mean'] for k in SELECTION_METRICS), reverse=True)
    any_win = any(a['wins'] > 0 for a in arms)
    return dict(protocol=PROTOCOL, primary_checkpoint='final', midpoint_diagnostics_only=True,
                selection_order=list(SELECTION_METRICS), exact_tie_rule='sparse_0',
                selection_basis='validation_wins_then_historical_progress' if any_win else 'progress_only_no_win_evidence',
                selected={k: ordered[0][k] for k in ('progress_reward_scale', 'runs')},
                arms=arms, seeds=seeds, decisions_per_run=next(iter(budgets)),
                validation_episodes_per_run=next(iter(evaluations)),
                paired_difference_direction='progress_0.5_minus_sparse_0',
                paired_differences={k: _distribution([by[s, .5]['metrics'][k]-by[s, 0.]['metrics'][k]
                                                     for s in seeds]) for k in METRICS},
                uncertainty='Descriptive means, sample SDs and ranges across training seeds only; '
                            'validation identities are paired. No statistical significance or 120-task mastery claim.')


def training_command(directory: Path, job: dict) -> list[str]:
    return [sys.executable, '-m', 'balatro_ai.train', '--config', str(directory/'experiment-config.json'),
            '--run', str(directory), '--updates', str(job['updates'])]


def _evaluate(directory: Path, checkpoint: Path, update: int, sha: str, args: argparse.Namespace,
              expected: dict | None = None) -> tuple[dict, list[dict], dict]:
    if not (directory/'evaluation.json').exists():
        if expected is not None:
            raise ValueError('bound validation is missing; refusing to replace it')
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'balatro_ai.evaluate', '--checkpoint', str(checkpoint),
                   '--run', str(directory), '--split', 'validation', '--stakes', '1', '--all-decks',
                   '--episodes', str(args.eval_episodes), '--num-envs', str(args.eval_envs),
                   '--threads', str(args.eval_threads), '--device', args.eval_device, '--search-budget', '0']
        with (directory/'validation.log').open('a', encoding='utf-8') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError('validation failed; evidence retained: '+str(directory/'validation.log'))
    return read_evaluation(directory, update, args.eval_episodes, sha, expected)


def _train_once(directory: Path, job: dict, manifest: dict, destination: Path) -> tuple[Path, dict]:
    from balatro_ai.train import run_lock
    validate_job_bindings(job)
    checkpoint = directory/'checkpoints/latest.pt'
    config_path = directory/'experiment-config.json'
    if config_path.exists():
        raw = config_path.read_bytes()
        if json.loads(raw) != job['config']:
            raise ValueError('configuration changed on disk: '+str(config_path))
        if job.get('config_sha256') and hashlib.sha256(raw).hexdigest() != job['config_sha256']:
            raise ValueError('bound configuration hash changed: '+str(config_path))
    elif job.get('checkpoint_sha256') or job['status'] == 'completed':
        raise ValueError('bound configuration is missing')
    else:
        _save(config_path, job['config'])
    # Detect an orphaned child before inspecting or adopting its artifacts.
    with run_lock(directory):
        pass
    if not checkpoint.exists():
        if job['status'] != 'pending' or job.get('checkpoint_sha256'):
            raise ValueError('recorded training has no final checkpoint; preserve this run and use a fresh prefix')
        require_source(manifest['source'], job['config'])
        job.update(status='training', last_started_at=time.time())
        _save(destination, manifest)
        started = time.perf_counter()
        with (directory/'experiment-train.log').open('a', encoding='utf-8') as log:
            completed = subprocess.run(training_command(directory, job), stdout=log, stderr=subprocess.STDOUT)
        job.update(training_seconds=time.perf_counter()-started, timing_complete=True,
                   train_returncode=completed.returncode)
        if completed.returncode:
            job['status'] = 'training_failed'
            _save(destination, manifest)
            raise RuntimeError('training failed; evidence retained: '+str(directory/'experiment-train.log'))
        _save(destination, manifest)
    elif job['status'] == 'pending':
        raise ValueError('checkpoint appeared without a recorded uninterrupted training launch')
    elif job.get('train_returncode', 0) != 0:
        raise ValueError('failed child is preserved and cannot be adopted as completed training')
    elif 'training_seconds' not in job:
        # The child may have completed before its parent died. Never invent timing.
        job['timing_complete'] = False
    require_source(manifest['source'], job['config'])
    schema = manifest['source']['schema']
    sha, progress = check_checkpoint(checkpoint, job, schema, expected_sha256=job.get('checkpoint_sha256'))
    latest, status_sha = read_latest(directory, job, schema, progress, job.get('latest_sha256'))
    job.update(checkpoint_sha256=sha, latest_sha256=status_sha,
               config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    if job['status'] != 'completed':
        job['status'] = 'trained'
    _save(destination, manifest)
    return checkpoint, latest


def run(args: argparse.Namespace) -> dict:
    from balatro_ai.train import run_lock
    if min(args.eval_episodes, args.eval_envs, args.eval_threads) < 1:
        raise ValueError('validation episode/environment/thread counts must be positive')
    base = _read(Path(args.config))
    jobs = build_plan(base, args.seeds, args.decisions, args.prefix)
    root, destination = Path(args.runs).resolve(), Path(args.output).resolve()
    for job in jobs:
        directory = (root/job['run']).resolve()
        if directory.parent != root or destination.is_relative_to(directory):
            raise ValueError('run path escapes the root or contains the manifest')
    if destination.parent == root:
        raise ValueError('keep the experiment manifest in its own directory for locking')
    cfg = jobs[0]['config']
    full = (args.seeds == DEFAULT_SEEDS and args.decisions == DEFAULT_DECISIONS and args.eval_episodes == 32
            and all(cfg.get(k) == v for k, v in dict(num_envs=512, horizon=32, width=128,
                    layers=3, heads=4, candidates=64, preview_budget=16).items()))
    identity = dict(protocol=PROTOCOL, protocol_scale='full_e2' if full else 'smoke_or_custom',
                    jobs=jobs, runs_root=str(root), source=source_identity(cfg), seed_schema=SEED_SCHEMA,
                    shuffle_seed=SHUFFLE_SEED, validation_split='validation', validation_stakes=[1],
                    validation_episodes_per_deck=args.eval_episodes,
                    validation_execution=dict(num_envs=args.eval_envs, threads=args.eval_threads, device=args.eval_device),
                    primary_checkpoint='final', midpoint_diagnostics_only=True,
                    selection_order=list(SELECTION_METRICS), exact_tie_rule='sparse_0')
    fingerprint = _fingerprint(identity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with run_lock(destination.parent):
        if destination.exists():
            manifest = _read(destination)
            validate_resume_manifest(identity, manifest)
        else:
            manifest = dict(identity, fingerprint=fingerprint, started_at=time.time(), status='running',
                            jobs=[dict(j, status='pending') for j in jobs])
            _save(destination, manifest)
        # Fail before any training if a later job would collide with existing work.
        for job in manifest['jobs']:
            bind_origin(root/job['run'], job, fingerprint, str(destination))
        for job in manifest['jobs']:
            directory = root/job['run']
            was_completed = job['status'] == 'completed'
            checkpoint, latest = _train_once(directory, job, manifest, destination)
            midpoint = archive_midpoint(directory, job, manifest['source']['schema'], job.get('midpoint'))
            if midpoint is not None:
                # Save the immutable archive hash before either evaluation can fail.
                job['midpoint'] = {**job.get('midpoint', {}), **midpoint}
                _save(destination, manifest)
            require_source(manifest['source'], job['config'])
            result, episodes, binding = _evaluate(directory, checkpoint, job['updates'],
                job['checkpoint_sha256'], args, job.get('evaluation'))
            seconds = job.get('training_seconds') if job.get('timing_complete') else None
            metrics = result_metrics(result, episodes, latest, seconds)
            if not metrics['quality_valid'] or metrics['reach_uses_legacy_terminal_ante']:
                raise ValueError('final validation quality failed; all evidence retained')
            if was_completed and metrics != job.get('metrics'):
                raise ValueError('completed metrics disagree with bound final evidence')
            job.update(metrics=metrics, evaluation=binding)
            _save(destination, manifest)
            if midpoint is not None:
                mid = job['midpoint']
                midpath = directory/mid['checkpoint']
                _, progress = check_checkpoint(midpath, job, manifest['source']['schema'],
                                                update=mid['update'], expected_sha256=mid['checkpoint_sha256'])
                result, episodes, binding = _evaluate(directory/'midpoint-evaluation', midpath,
                    mid['update'], mid['checkpoint_sha256'], args, mid.get('evaluation'))
                diagnostic = result_metrics(result, episodes, progress, None)
                if not diagnostic['quality_valid'] or diagnostic['reach_uses_legacy_terminal_ante']:
                    raise ValueError('midpoint diagnostic validation quality failed; all evidence retained')
                if was_completed and diagnostic != mid.get('metrics'):
                    raise ValueError('completed midpoint metrics disagree with bound diagnostic evidence')
                mid.update(metrics=diagnostic, evaluation=binding, evaluation_directory='midpoint-evaluation')
            require_source(manifest['source'], job['config'])
            # Evaluation is read-only with respect to checkpoints; verify that boundary.
            check_checkpoint(checkpoint, job, manifest['source']['schema'],
                             expected_sha256=job['checkpoint_sha256'])
            job.update(status='completed', completed_at=job.get('completed_at', time.time()))
            _save(destination, manifest)
        summary = summarize_experiment(manifest['jobs'], args.seeds)
        summary.update(protocol_scale=identity['protocol_scale'], manifest_fingerprint=fingerprint,
                       midpoint_diagnostics=[dict(run=j['run'], seed=j['seed'],
                                                  progress_reward_scale=j['progress_reward_scale'],
                                                  **j['midpoint']) for j in manifest['jobs'] if j.get('midpoint')])
        manifest.update(status='completed', summary=summary,
                        completed_at=manifest.get('completed_at', time.time()))
        _save(destination, manifest)
        _save(destination.with_name(destination.stem+'-summary.json'), summary)
        return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/public-memory-base.json')
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--output', default='runs/experiments/public-memory/manifest.json')
    parser.add_argument('--prefix', default='exp-public-memory-v4')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument('--decisions', type=int, default=DEFAULT_DECISIONS)
    parser.add_argument('--eval-episodes', type=int, default=32, help='Natural validation episodes per deck')
    parser.add_argument('--eval-envs', type=int, default=32)
    parser.add_argument('--eval-threads', type=int, default=4)
    parser.add_argument('--eval-device', choices=['cpu', 'cuda', 'auto'], default='cuda')
    args = parser.parse_args(argv)
    manifest = run(args)
    print(json.dumps(manifest['summary'], indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
