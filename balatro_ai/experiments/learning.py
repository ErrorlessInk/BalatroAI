"""Preregistered paired 2x2 learning experiment with durable, resumable results.

Every arm uses one shared policy over all 15 decks at White Stake. Validation
selects configurations; the separate test seed domain is never used here.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for

PROTOCOL = 'universal-credit-prior-factorial-v2'
DEFAULT_SEEDS = [104729, 130363, 155921]
METRICS = ('win_rate', 'reach_ante4', 'mean_ante', 'mean_rounds')


def build_plan(base: dict, seeds: list[int], decisions: int, prefix: str) -> list[dict]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('training seeds must be nonempty and unique')
    if not prefix or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for ch in prefix):
        raise ValueError('run prefix must be a simple directory name')
    batch = int(base['num_envs']) * int(base['horizon'])
    if batch <= 0 or decisions <= 0 or decisions % batch:
        raise ValueError('decision budget must be a positive multiple of environments times horizon')
    jobs = []
    for seed in seeds:
        for credit in ('primitive', 'macro'):
            for prior in (.7, 4.):
                cfg = copy.deepcopy(base)
                cfg.update(seed=int(seed), decks=list(DECKS), universal_decks=True, stakes=[1],
                           curriculum=False, credit_assignment=credit, score_prior=prior,
                           phase_advantage_norm=True, eval_every=0, gamma=1.,
                           save_every=8, inspect_every=8, print_every=8)
                label = 'p07' if prior == .7 else 'p40'
                jobs.append(dict(seed=int(seed), credit=credit, prior=prior,
                                 run=f'{prefix}-{seed}-{credit}-{label}', config=cfg,
                                 updates=decisions // batch, decisions=decisions))
    # Prespecified shuffle prevents all high-prior jobs always running after low-prior jobs.
    random.Random(873421).shuffle(jobs)
    return jobs


def result_metrics(evaluation: dict, episodes: list[dict], latest: dict, seconds: float | None) -> dict:
    n = int(evaluation['episodes'])
    cells = evaluation['cells']
    natural = [r for r in episodes if r.get('reason') in {'win', 'loss', 'won', 'lost'}
               and not r.get('truncated', False)]
    maxima = [float(r.get('max_ante', r['ante'])) for r in natural]
    stats = latest.get('stats', {})
    quality = (evaluation.get('quality_valid', False)
               and evaluation.get('censored', 0) == 0
               and len(natural) == n == len(episodes)
               and n == int(evaluation.get('attempts', n)) and n > 0
               and all(int(stats.get(k, 0)) == 0 for k in ('refusals', 'rebuild_errors', 'overflows'))
               and latest.get('train', {}).get('censored_episodes', 0) == 0)
    weights = sum(c['episodes'] for c in cells)
    out = dict(episodes=n, wins=int(evaluation['wins']), quality_valid=bool(quality),
               win_rate=int(evaluation['wins']) / n if n else 0.,
               mean_ante=sum(c['episodes'] * c['mean_ante'] for c in cells) / max(1, weights),
               mean_rounds=sum(c['episodes'] * c['mean_rounds'] for c in cells) / max(1, weights),
               seconds=float(seconds) if seconds is not None else None, decisions=int(latest['steps']),
               training_dps=int(latest['steps']) / max(seconds, 1e-12) if seconds is not None else None,
               timing_complete=seconds is not None,
               validation_seconds=evaluation.get('seconds'),
               mean_max_ante=sum(maxima) / max(1, n),
               reach_ante2=sum(a >= 2 for a in maxima) / max(1, n),
               reach_ante4=sum(a >= 4 for a in maxima) / max(1, n),
               reach_ante8=sum(a >= 8 for a in maxima) / max(1, n),
               reach_uses_legacy_terminal_ante=any('max_ante' not in r for r in natural),
               per_deck=cells, sample_coverage=latest.get('sample_coverage', {}),
               train_episodes=latest.get('train', {}).get('episodes'),
               train_wins=latest.get('train', {}).get('wins'),
               faults={k: stats.get(k, 0) for k in ('refusals', 'rebuild_errors', 'overflows')})
    if any(not math.isfinite(out[k]) for k in METRICS):
        out['quality_valid'] = False
    return out


def validate_evaluation(result: dict, rows: list[dict], update: int, per_deck: int, checkpoint_sha256: str) -> None:
    """Bind selection evidence to its immutable checkpoint and exact validation cells."""
    def require(condition, detail):
        if not condition:
            raise ValueError('validation artifact mismatch: '+detail)
    total = len(DECKS) * per_deck
    require(result.get('split') == 'validation' and result.get('stake') == 1, 'split/stake')
    require(result.get('search_budget') == 0 and result.get('search_simulations', 0) == 0,
            'policy-only evaluation')
    require(result.get('seed_schema') == SEED_SCHEMA, 'seed protocol')
    require(result.get('checkpoint_update') == update and result.get('checkpoint_sha256') == checkpoint_sha256,
            'checkpoint identity')
    require(result.get('quality_valid') is True and result.get('censored') == 0, 'quality')
    require(result.get('episodes') == result.get('attempts') == total == len(rows), 'episode budget')
    cells = result.get('cells', [])
    require(len(cells) == len(DECKS) and {c.get('deck') for c in cells} == set(DECKS), 'deck coverage')
    expected = {(d, i) for d in DECKS for i in range(per_deck)}
    require({(r.get('deck'), r.get('index')) for r in rows} == expected, 'episode identities')
    for r in rows:
        require(r.get('split') == 'validation' and r.get('stake') == 1, 'episode split/stake')
        require(r.get('seed') == seed_for('validation', r['deck'], 1, r['index']), 'episode seed')
        require(r.get('reason') in {'win', 'loss', 'won', 'lost'} and not r.get('truncated'), 'natural completion')
        require(bool(r.get('won')) == (r['reason'] in {'win', 'won'}), 'episode win label')
    for c in cells:
        subset = [r for r in rows if r['deck'] == c['deck']]
        require(c.get('stake') == 1 and c.get('episodes') == c.get('attempts') == per_deck,
                'per-deck budget')
        require(c.get('quality_valid') is True and c.get('censored') == 0, 'per-deck quality')
        require(c.get('wins') == sum(bool(r['won']) for r in subset), 'per-deck wins')
        for metric, field in [('mean_ante', 'ante'), ('mean_rounds', 'rounds')]:
            require(math.isclose(c.get(metric, float('nan')), sum(r[field] for r in subset)/per_deck,
                                 rel_tol=1e-8, abs_tol=1e-8), 'per-deck '+metric)
    require(result.get('wins') == sum(bool(r['won']) for r in rows), 'aggregate wins')


def _distribution(values: list[float]) -> dict:
    return dict(mean=statistics.mean(values), sd=statistics.stdev(values) if len(values) > 1 else 0.,
                minimum=min(values), maximum=max(values), values=values)


def summarize_experiment(rows: list[dict], seeds: list[int]) -> dict:
    expected = {(s, c, p) for s in seeds for c in ('primitive', 'macro') for p in (.7, 4.)}
    actual = [(r['seed'], r['credit'], r['prior']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('incomplete or duplicate paired factorial cells')
    if any(r.get('status') != 'completed' or not r.get('metrics', {}).get('quality_valid') for r in rows):
        raise ValueError('experiment quality failure: every arm must finish without censoring or engine faults')
    by = {(r['seed'], r['credit'], r['prior']): r for r in rows}
    arms = []
    for credit in ('primitive', 'macro'):
        for prior in (.7, 4.):
            members = [by[s, credit, prior] for s in seeds]
            arms.append(dict(credit=credit, prior=prior,
                             metrics={k: _distribution([r['metrics'][k] for r in members]) for k in METRICS},
                             wins=sum(r['metrics']['wins'] for r in members),
                             episodes=sum(r['metrics']['episodes'] for r in members),
                             runs=[r['run'] for r in members]))
    any_win = any(a['wins'] for a in arms)
    keys = METRICS if any_win else METRICS[1:]
    ordered = sorted(arms, key=lambda a: tuple(a['metrics'][k]['mean'] for k in keys), reverse=True)
    effects = []
    for name in ('prior', 'credit', 'interaction'):
        per_metric = {}
        for metric in METRICS:
            values = []
            for seed in seeds:
                p0, p1, m0, m1 = [by[seed, credit, prior]['metrics'][metric]
                                  for credit, prior in [('primitive', .7), ('primitive', 4.), ('macro', .7), ('macro', 4.)]]
                values.append({'prior': ((p1-p0)+(m1-m0))/2,
                               'credit': ((m0-p0)+(m1-p1))/2,
                               'interaction': (m1-p1)-(m0-p0)}[name])
            per_metric[metric] = _distribution(values)
        effects.append(dict(factor=name, metrics=per_metric))
    selected = {k: ordered[0][k] for k in ('credit', 'prior', 'runs')}
    return dict(protocol=PROTOCOL, selection_basis='validation_wins_then_progress' if any_win else 'progress_only_no_win_evidence',
                selected=selected, finalists=[{k: a[k] for k in ('credit', 'prior', 'runs')} for a in ordered[:2]],
                arms=arms, factor_effects=effects, seeds=seeds,
                uncertainty='SD and ranges are across independent training seeds; repeated evaluation seeds are paired, not independent evidence.')


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _save(path: Path, value: dict) -> None:
    from balatro_ai.train import write_json
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def _fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_identity(base: dict) -> dict:
    from balatro_ai.env import NativeEnv
    import balatro_native
    import importlib.machinery
    package = Path(__file__).resolve().parents[1]
    names = ('train.py', 'model.py', 'env.py', 'credit.py', 'ppo.py', 'performance.py',
             'evaluate.py', 'evaluation_utils.py', 'curriculum.py', 'checkpoint.py', 'experiments/learning.py')
    native = Path(balatro_native.__file__).resolve()
    binaries = [native] if any(str(native).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES) else [
        p for p in native.parent.iterdir() if any(str(p).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES)]
    if not binaries:
        raise RuntimeError('cannot identify native binary for experiment provenance')
    env = NativeEnv(num_envs=1, num_threads=1, candidates=base.get('candidates',64),
                    preview_budget=base.get('preview_budget',16))
    return dict(python_sha256={name:hashlib.sha256((package/name).read_bytes()).hexdigest() for name in names},
                native_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries}, schema=env.spec())


def run(args: argparse.Namespace) -> dict:
    from balatro_ai.train import run_lock
    base = _read(Path(args.config))
    jobs = build_plan(base, args.seeds, args.decisions, args.prefix)
    root, destination = Path(args.runs).resolve(), Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol=PROTOCOL, jobs=jobs, seed_schema=SEED_SCHEMA, source=source_identity(base),
                    validation_episodes_per_deck=args.eval_episodes, validation_split='validation')
    fingerprint = _fingerprint(identity)
    with run_lock(destination.parent):
        if destination.exists():
            manifest = _read(destination)
            if manifest.get('fingerprint') != fingerprint:
                raise ValueError('resume protocol/configuration differs from frozen experiment manifest')
        else:
            manifest = dict(identity, fingerprint=fingerprint, started_at=time.time(),
                            jobs=[dict(j, status='pending') for j in jobs])
            _save(destination, manifest)
        for job in manifest['jobs']:
            if job['status'] == 'completed':
                continue
            directory = root / job['run']
            directory.mkdir(parents=True, exist_ok=True)
            config = directory / 'experiment-config.json'
            if config.exists() and _read(config) != job['config']:
                raise ValueError(f'configuration changed on disk: {config}')
            _save(config, job['config'])
            checkpoint = directory / 'checkpoints/latest.pt'
            done = 0
            if checkpoint.exists():
                import torch
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                done = int(saved['progress']['update'])
                if saved['config'] != job['config']:
                    raise ValueError(f'checkpoint configuration differs for {job["run"]}')
                del saved
            if done > job['updates']:
                raise ValueError('checkpoint exceeds the prespecified experiment budget')
            remaining = job['updates'] - done
            if job.get('status') == 'training':
                # Includes the edge case where the child finished its last update
                # but its parent died before persisting the wall-time measurement.
                job['timing_complete'] = False
            if remaining:
                job.setdefault('timing_complete', True)
                job.update(status='training', last_started_at=time.time())
                _save(destination, manifest)
                command = [sys.executable, '-m', 'balatro_ai.train', '--config', str(config),
                           '--run', str(directory), '--updates', str(remaining)]
                if checkpoint.exists():
                    command += ['--resume', 'auto']
                started = time.perf_counter()
                with (directory/'experiment-train.log').open('a', encoding='utf-8') as log:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                job['training_seconds'] = job.get('training_seconds', 0.) + time.perf_counter() - started
                _save(destination, manifest)
                if completed.returncode:
                    job['status'] = 'error'
                    _save(destination, manifest)
                    raise RuntimeError(f'training failed: {directory}/experiment-train.log')
            latest = _read(directory/'latest.json')
            if latest.get('status') != 'completed' or latest['steps'] != job['decisions']:
                raise RuntimeError(f'incomplete/unequal actual decision budget: {job["run"]}')
            job['status'] = 'validating'
            _save(destination, manifest)
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            evaluation_path = directory/'evaluation.json'
            evaluation = _read(evaluation_path) if evaluation_path.exists() else {}
            def verified_rows(result):
                eval_id = result.get('eval_id', '')
                if not eval_id or Path(eval_id).name != eval_id or any(ch in eval_id for ch in '/\\:'):
                    raise ValueError('validation artifact mismatch: evaluation ID')
                path = directory/f'{eval_id}-episodes.jsonl'
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
                validate_evaluation(result, rows, job['updates'], args.eval_episodes, checkpoint_sha)
                return rows
            try:
                episodes = verified_rows(evaluation)
            except (ValueError, OSError, KeyError):
                command = [sys.executable, '-m', 'balatro_ai.evaluate', '--checkpoint', str(checkpoint),
                           '--run', str(directory), '--split', 'validation', '--stakes', '1', '--all-decks',
                           '--episodes', str(args.eval_episodes), '--num-envs', str(args.eval_envs),
                           '--threads', str(args.eval_threads), '--device', args.eval_device]
                with (directory/'experiment-eval.log').open('a', encoding='utf-8') as log:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f'validation failed: {directory}/experiment-eval.log')
                evaluation = _read(evaluation_path)
                episodes = verified_rows(evaluation)
            job['checkpoint_sha256'] = checkpoint_sha
            job['eval_id'] = evaluation['eval_id']
            measured_seconds = job.get('training_seconds') if job.get('timing_complete', False) else None
            job['metrics'] = result_metrics(evaluation, episodes, latest, measured_seconds)
            if not job['metrics']['quality_valid']:
                job['status'] = 'quality_failure'
                _save(destination, manifest)
                raise RuntimeError(f'quality failure in {job["run"]}; do not silently exclude this arm')
            job.update(status='completed', completed_at=time.time())
            _save(destination, manifest)
            print(json.dumps(dict(run=job['run'], status='completed',
                                  metrics={k:job['metrics'][k] for k in METRICS}), ensure_ascii=False), flush=True)
        manifest['summary'] = summarize_experiment(manifest['jobs'], args.seeds)
        manifest.update(status='completed', completed_at=time.time())
        _save(destination, manifest)
        return manifest['summary']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--output', default='runs/experiments/e2/manifest.json')
    parser.add_argument('--prefix', default='exp2-v3')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument('--decisions', type=int, default=1048576)
    parser.add_argument('--eval-episodes', type=int, default=32)
    parser.add_argument('--eval-envs', type=int, default=32)
    parser.add_argument('--eval-threads', type=int, default=4)
    parser.add_argument('--eval-device', choices=['cpu', 'cuda', 'auto'], default='cuda')
    args = parser.parse_args()
    if min(args.eval_episodes, args.eval_envs, args.eval_threads) < 1:
        parser.error('evaluation counts must be positive')
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
