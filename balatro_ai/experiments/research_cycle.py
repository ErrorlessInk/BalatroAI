"""One bounded exploratory continuation of a completed public-memory experiment.

Select a final E2 checkpoint, preserve its model and optimizer, run exactly one
additional training segment, then compare parent/midpoint/final validation. An
existing output directory is never resumed. This is not a paired causal study.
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

from . import public_memory as pm
from .learning import _fingerprint, _save, result_metrics

PROTOCOL = 'bounded-public-memory-research-cycle-v1'
RANK_FIELDS = ('wins', 'reach_ante4', 'mean_rounds')
E2_IDENTITY_FIELDS = ('protocol', 'protocol_scale', 'runs_root', 'source', 'seed_schema',
    'shuffle_seed', 'validation_split', 'validation_stakes', 'validation_episodes_per_deck',
    'validation_execution', 'primary_checkpoint', 'midpoint_diagnostics_only',
    'selection_order', 'exact_tie_rule')
E2_JOB_FIELDS = ('seed', 'progress_reward_scale', 'arm', 'run', 'config', 'updates',
                 'decisions', 'midpoint_update')


def rank(metrics: dict) -> tuple:
    n, wins = metrics.get('episodes'), metrics.get('wins')
    if (metrics.get('quality_valid') is not True
            or metrics.get('reach_uses_legacy_terminal_ante') is not False
            or any(metrics.get('faults', {}).get(k) != 0 for k in pm.FAULTS)
            or type(n) is not int or n <= 0 or type(wins) is not int or not 0 <= wins <= n
            or not all(math.isfinite(metrics.get(k, float('nan'))) for k in RANK_FIELDS)
            or not 0 <= metrics['reach_ante4'] <= 1 or metrics['mean_rounds'] < 0
            or not math.isclose(metrics.get('win_rate', -1), wins/n, abs_tol=1e-12)):
        raise ValueError('selection quality failure: require natural, historical, zero-fault validation')
    return tuple(metrics[k] for k in RANK_FIELDS)


def choose_parent(jobs: list[dict], seeds: list[int]) -> dict:
    summary = pm.summarize_experiment(jobs, seeds)
    scale = summary['selected']['progress_reward_scale']
    members = [j for j in jobs if j['progress_reward_scale'] == scale]
    return max(members, key=lambda j: (*rank(j['metrics']), -j['seed']))


def choose_checkpoint(records: list[dict]) -> dict:
    if len(records) != 3 or {r['label'] for r in records} != {'parent', 'midpoint', 'final'}:
        raise ValueError('require exactly parent, midpoint and final checkpoint evidence')
    if len({r['metrics']['episodes'] for r in records}) != 1:
        raise ValueError('checkpoint validation budgets must match')
    for record in records:
        rank(record['metrics'])
    # Parent wins an exact tie; a midpoint/final tie retains the earlier checkpoint.
    return max(records, key=lambda r: (*rank(r['metrics']), r['label'] == 'parent', -r['update']))


def validate_progress(progress: dict, *, update: int, steps: int, restarts: int) -> None:
    if progress.get('update') != update or progress.get('steps') != steps:
        raise ValueError('continuation checkpoint does not match the exact finite update/decision budget')
    if progress.get('restarts') != restarts:
        raise ValueError('continuation must contain exactly the expected single additional restart')
    stats, train = progress.get('stats', {}), progress.get('train', {})
    if (any(stats.get(k) != 0 for k in pm.FAULTS)
            or stats.get('decisions') != steps or stats.get('engine_steps') != steps
            or train.get('censored_episodes') != 0
            or type(train.get('episodes')) is not int or train['episodes'] < 0
            or train.get('attempts') != train['episodes']
            or any(train.get('censored_by_reason', {}).values())):
        raise ValueError('continuation quality failure: require exact accepted decisions, zero faults and no censoring')


def build_plan(parent: dict, parent_progress: dict, additional_updates: int = 64) -> dict:
    if type(additional_updates) is not int or additional_updates < 2 or additional_updates % 2:
        raise ValueError('additional update budget must be a finite positive even integer of at least two')
    cfg = copy.deepcopy(parent['config'])
    batch = cfg['num_envs']*cfg['horizon']
    if (batch <= 0 or parent['decisions'] != parent['updates']*batch
            or cfg.get('eval_every') != 0 or cfg.get('curriculum') is not False
            or cfg.get('stakes') != [1] or cfg.get('decks') != list(pm.DECKS)):
        raise ValueError('parent configuration/budget is not the frozen all-deck White experiment')
    half = additional_updates//2
    if cfg.get('save_every') != half or parent['updates'] % half:
        raise ValueError('unchanged parent save_every must equal half the additional budget and align with its update')
    validate_progress(parent_progress, update=parent['updates'], steps=parent['decisions'], restarts=0)
    return dict(config=cfg, parent_update=parent['updates'], parent_steps=parent['decisions'],
                parent_restarts=parent_progress['restarts'], additional_updates=additional_updates,
                added_decisions=additional_updates*batch, midpoint_update=parent['updates']+half,
                midpoint_steps=parent['decisions']+half*batch,
                final_update=parent['updates']+additional_updates,
                final_steps=parent['decisions']+additional_updates*batch,
                expected_restarts=parent_progress['restarts']+1)


def source_identity(config: dict) -> dict:
    identity = copy.deepcopy(pm.source_identity(config))
    identity['python_sha256']['experiments/research_cycle.py'] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    return identity


def require_source(expected: dict, config: dict) -> None:
    if source_identity(config) != expected:
        raise ValueError('research source, native binary, schema or runtime changed')


def check_config(path: Path, config: dict, expected_sha256: str | None = None) -> str:
    raw = path.read_bytes()
    if json.loads(raw) != config:
        raise ValueError('continuation configuration differs from its frozen parent')
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError('bound configuration hash changed')
    return sha


def check_checkpoint(path: Path, config: dict, schema: dict, *, update: int, steps: int,
                     restarts: int, expected_sha256: str | None = None) -> tuple[str, dict]:
    import torch
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError('bound checkpoint hash changed: '+str(path))
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    if state.get('format_version') != 1 or state.get('config') != config:
        raise ValueError('checkpoint configuration or format differs from the parent')
    if state.get('schema') != schema:
        raise ValueError('checkpoint schema differs from the frozen native interface')
    if (state.get('python') != platform.python_version()
            or state.get('torch_version') != str(torch.__version__)):
        raise ValueError('checkpoint Python/PyTorch runtime changed')
    if (not state.get('model') or not isinstance(state.get('optimizer', {}).get('state'), dict)
            or not state.get('optimizer', {}).get('param_groups')
            or not {'python', 'numpy', 'torch'}.issubset(state.get('rng', {}))):
        raise ValueError('checkpoint must preserve model, optimizer and RNG state for continuation')
    validate_progress(state['progress'], update=update, steps=steps, restarts=restarts)
    return sha, state['progress']


def copy_checkpoint(source: Path, destination: Path, config: dict, schema: dict, **expected) -> dict:
    from balatro_ai.checkpoint import atomic_copy
    if destination.exists():
        raise ValueError('refusing to replace an existing checkpoint archive')
    sha, _ = check_checkpoint(source, config, schema, **expected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_copy(source, destination)
    check_checkpoint(destination, config, schema, **{**expected, 'expected_sha256': sha})
    return dict(checkpoint=str(destination.resolve()), checkpoint_sha256=sha,
                update=expected['update'], decisions=expected['steps'], restarts=expected['restarts'])


def check_latest(directory: Path, config: dict, schema: dict, progress: dict,
                 expected_sha256: str | None = None) -> tuple[dict, str]:
    raw = (directory/'latest.json').read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError('completed trainer status hash changed')
    latest = json.loads(raw)
    if (latest.get('status') != 'completed' or latest.get('config') != config
            or latest.get('schema') != schema or any(latest.get(k) != progress.get(k)
                for k in ('update', 'steps', 'restarts', 'stats', 'train'))):
        raise ValueError('trainer did not complete the frozen checkpoint budget/configuration')
    return latest, sha


def frozen_e2_identity(manifest: dict) -> dict:
    try:
        identity = {k: manifest[k] for k in E2_IDENTITY_FIELDS}
        identity['jobs'] = [{k: j[k] for k in E2_JOB_FIELDS} for j in manifest['jobs']]
    except (KeyError, TypeError) as exc:
        raise ValueError('incomplete E2 identity') from exc
    pm.validate_resume_manifest(identity, manifest)
    if (manifest.get('status') != 'completed' or identity['protocol'] != pm.PROTOCOL
            or identity['seed_schema'] != pm.SEED_SCHEMA or identity['validation_split'] != 'validation'
            or identity['validation_stakes'] != [1]):
        raise ValueError('research continuation requires a completed frozen E2 validation manifest')
    return identity


def load_parent(path: Path) -> dict:
    raw = path.read_bytes()
    manifest = json.loads(raw)
    frozen_e2_identity(manifest)
    jobs = manifest['jobs']
    seeds = sorted({j['seed'] for j in jobs})
    schema = manifest['source']['schema']
    root = Path(manifest['runs_root']).resolve()
    pm.require_source(manifest['source'], jobs[0]['config'])
    evidence = {}
    for job in jobs:
        pm.validate_job_bindings(job)
        directory = (root/pm._name(job['run'])).resolve()
        if directory.parent != root:
            raise ValueError('E2 run path escapes its frozen root')
        config = directory/'experiment-config.json'
        check_config(config, job['config'], job['config_sha256'])
        checkpoint = directory/'checkpoints/latest.pt'
        sha, progress = check_checkpoint(checkpoint, job['config'], schema, update=job['updates'],
            steps=job['decisions'], restarts=0, expected_sha256=job['checkpoint_sha256'])
        latest, _ = check_latest(directory, job['config'], schema, progress, job['latest_sha256'])
        result, rows, binding = pm.read_evaluation(directory, job['updates'],
            manifest['validation_episodes_per_deck'], sha, job['evaluation'])
        seconds = job.get('training_seconds') if job.get('timing_complete') else None
        metrics = result_metrics(result, rows, latest, seconds)
        if metrics != job['metrics']:
            raise ValueError('E2 metrics disagree with their bound final validation')
        rank(metrics)
        evidence[job['run']] = dict(directory=directory, config_path=config, checkpoint=checkpoint,
                                    progress=progress, metrics=metrics, evaluation=binding)
    chosen = choose_parent(jobs, seeds)
    summary = pm.summarize_experiment(jobs, seeds)
    if manifest.get('summary', {}).get('selected') != summary['selected']:
        raise ValueError('stored E2 arm selection disagrees with validated final evidence')
    return dict(manifest=manifest, raw_manifest=raw, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                job=chosen, **evidence[chosen['run']])


def reserve_output(directory: Path, protected: list[Path]) -> None:
    directory = directory.resolve()
    if any(directory == p.resolve() or directory.is_relative_to(p.resolve()) for p in protected):
        raise ValueError('research output aliases a protected E2 evidence directory')
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError('research output must be a fresh path; existing or partial runs are preserved') from exc


def training_command(directory: Path, plan: dict) -> list[str]:
    return [sys.executable, '-m', 'balatro_ai.train', '--config', str(directory/'experiment-config.json'),
            '--run', str(directory), '--updates', str(plan['additional_updates']), '--resume', 'auto']


def run(args: argparse.Namespace) -> dict:
    from balatro_ai.checkpoint import atomic_copy
    parent_path, directory = Path(args.manifest).resolve(), Path(args.run).resolve()
    parent = load_parent(parent_path)
    original, job = parent['manifest'], parent['job']
    plan = build_plan(job, parent['progress'], args.additional_updates)
    cfg, schema = plan['config'], original['source']['schema']
    source = source_identity(cfg)
    execution = original['validation_execution']
    eval_args = argparse.Namespace(eval_episodes=original['validation_episodes_per_deck'],
        eval_envs=execution['num_envs'], eval_threads=execution['threads'], eval_device=execution['device'])
    identity = dict(protocol=PROTOCOL, plan=plan, source=source,
        parent_manifest=str(parent_path), parent_manifest_sha256=parent['manifest_sha256'],
        parent_fingerprint=original['fingerprint'], parent_run=job['run'], parent_seed=job['seed'],
        parent_checkpoint_sha256=job['checkpoint_sha256'], parent_config_sha256=job['config_sha256'],
        validation_split='validation', validation_episodes_per_deck=eval_args.eval_episodes,
        validation_execution=execution, seed_schema=original['seed_schema'], selection_order=list(RANK_FIELDS),
        checkpoint_exact_tie_rule='parent_then_earliest', parent_seed_exact_tie_rule='smaller_seed',
        restart_behavior='Restore parent model, Adam and RNG state; one counted restart creates '
                         'fresh environment episodes and a fresh outcome reservoir.',
        protocol_scale='full_64_update_cycle' if (original['protocol_scale'] == 'full_e2'
                        and plan['additional_updates'] == 64) else 'smoke_or_custom',
        interpretation='One exploratory continuation selected using reused validation identities; '
                       'not a paired causal comparison, untouched test, or 120-task mastery claim.')
    protected = [parent_path.parent, *(Path(original['runs_root'])/j['run'] for j in original['jobs'])]
    reserve_output(directory, protected)
    destination = directory/'research-cycle.json'
    record = dict(identity, fingerprint=_fingerprint(identity), status='preparing', started_at=time.time())
    _save(destination, record)
    try:
        (directory/'parent-manifest.json').write_bytes(parent['raw_manifest'])
        config_path = directory/'experiment-config.json'
        atomic_copy(parent['config_path'], config_path)
        record['config_sha256'] = check_config(config_path, cfg, job['config_sha256'])
        checkpoints = directory/'checkpoints'
        parent_copy = copy_checkpoint(parent['checkpoint'], checkpoints/f'parent-update-{plan["parent_update"]:06d}.pt',
            cfg, schema, update=plan['parent_update'], steps=plan['parent_steps'], restarts=plan['parent_restarts'],
            expected_sha256=job['checkpoint_sha256'])
        atomic_copy(parent_copy['checkpoint'], checkpoints/'latest.pt')
        record['parent'] = dict(label='parent', **parent_copy, metrics=parent['metrics'],
                                evaluation=parent['evaluation'], evidence_directory=str(parent['directory']))
        require_source(source, cfg)
        record.update(status='training', training_command=training_command(directory, plan))
        _save(destination, record)
        started = time.perf_counter()
        with (directory/'research-train.log').open('w', encoding='utf-8') as log:
            child = subprocess.run(record['training_command'], stdout=log, stderr=subprocess.STDOUT)
        record.update(training_seconds=time.perf_counter()-started, train_returncode=child.returncode)
        if child.returncode:
            raise RuntimeError('bounded trainer failed; preserve this output and inspect research-train.log')
        require_source(source, cfg)
        check_config(config_path, cfg, record['config_sha256'])
        final_sha, final_progress = check_checkpoint(checkpoints/'latest.pt', cfg, schema,
            update=plan['final_update'], steps=plan['final_steps'], restarts=plan['expected_restarts'])
        _, record['latest_sha256'] = check_latest(directory, cfg, schema, final_progress)
        record.update(status='trained', added_decisions=final_progress['steps']-plan['parent_steps'],
                      additional_restarts=final_progress['restarts']-plan['parent_restarts'],
                      added_training_dps=plan['added_decisions']/max(record['training_seconds'], 1e-12))
        _save(destination, record)
        records = [record['parent']]
        # Both immutable snapshots are copied before either evaluation begins.
        for label, filename in [('midpoint', 'previous.pt'), ('final', 'latest.pt')]:
            update, steps = plan[label+'_update'], plan[label+'_steps']
            archived = copy_checkpoint(checkpoints/filename, checkpoints/f'update-{update:06d}.pt', cfg, schema,
                update=update, steps=steps, restarts=plan['expected_restarts'],
                **({'expected_sha256': final_sha} if label == 'final' else {}))
            record[label] = dict(label=label, **archived)
        record['status'] = 'evaluating'
        _save(destination, record)
        for label in ('midpoint', 'final'):
            current = record[label]
            checkpoint = Path(current['checkpoint'])
            require_source(source, cfg)
            result, rows, binding = pm._evaluate(directory/(label+'-evaluation'), checkpoint,
                current['update'], current['checkpoint_sha256'], eval_args)
            _, progress = check_checkpoint(checkpoint, cfg, schema, update=current['update'],
                steps=current['decisions'], restarts=plan['expected_restarts'],
                expected_sha256=current['checkpoint_sha256'])
            # Wall time belongs to the added segment, not cumulative checkpoint steps.
            metrics = result_metrics(result, rows, progress, None)
            rank(metrics)
            current.update(metrics=metrics, evaluation=binding)
            records.append(current)
            _save(destination, record)
        selected = choose_checkpoint(records)
        chosen = copy_checkpoint(Path(selected['checkpoint']), checkpoints/'selected.pt', cfg, schema,
            update=selected['update'], steps=selected['decisions'], restarts=selected['restarts'],
            expected_sha256=selected['checkpoint_sha256'])
        require_source(source, cfg)
        check_config(config_path, cfg, record['config_sha256'])
        record.update(status='completed', completed_at=time.time(), stopped_after_fixed_budget=True,
            selected=dict(label=selected['label'], **chosen, metrics=selected['metrics'], evaluation=selected['evaluation']),
            retained_parent=selected['label'] == 'parent',
            final_regressed=rank(record['final']['metrics']) < rank(record['parent']['metrics']))
        _save(destination, record)
        return record
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', failed_at=time.time())
        _save(destination, record)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='Completed E2 manifest; all final evidence is revalidated')
    parser.add_argument('--run', required=True, help='Fresh output path; existing/partial runs are never resumed')
    parser.add_argument('--additional-updates', type=int, default=64,
                        help='One finite segment; default 64. Smoke override must match parent save cadence.')
    result = run(parser.parse_args(argv))
    print(json.dumps({k: result[k] for k in ('status', 'protocol', 'protocol_scale', 'added_decisions',
        'additional_restarts', 'retained_parent', 'final_regressed', 'selected')}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
