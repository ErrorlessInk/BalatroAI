"""Bounded paired architecture and reward study on all decks at White Stake."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, public_seed_for, seed_for, summarize_cell
from balatro_ai.experiments.learning import source_identity as learning_source_identity
from balatro_ai.experiments.research_cycle import check_checkpoint, check_config, check_latest

PROTOCOL = 'public-v5-architecture-reward-paired-v1'
ARMS = (
    ('baseline-2x96', 'entity_transformer_v1', 2, 96),
    ('baseline-3x128', 'entity_transformer_v1', 3, 128),
    ('baseline-4x192', 'entity_transformer_v1', 4, 192),
    ('candidate-2x96', 'candidate_attention_v2', 2, 96),
    ('candidate-3x128', 'candidate_attention_v2', 3, 128),
)
PHASES = ('screen', 'finalists', 'rewards')
RANK_FIELDS = ('wins', 'reach_ante8', 'reach_ante6', 'reach_ante4', 'mean_rounds', 'training_dps')
SHUFFLE_SEED = 197208
VALIDATION_START = 20000
DECAY_FINAL_SCALE = .1


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _save(path: Path, value: dict) -> None:
    from balatro_ai.train import write_json
    write_json(path, value)


def _sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _job(phase, arm, seed, config, steps, prior_steps=0):
    batch = config['num_envs'] * config['horizon']
    if type(steps) is not int or steps <= prior_steps or steps % batch or prior_steps % batch:
        raise ValueError('decision budget must be a positive multiple of environments times horizon')
    return dict(id=f'{phase}-{arm}-{seed}', phase=phase, arm=arm, seed=seed, config=config, steps=steps,
                updates=steps//batch, additional_updates=(steps-prior_steps)//batch, restarts=int(prior_steps > 0))


def build_screen(base: dict, seeds: list[int], steps: int) -> list[dict]:
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)):
        raise ValueError('training seeds must be nonempty, unique nonnegative integers below 2**63')
    if any(type(base.get(k)) is not int or base[k] <= 0 for k in ('num_envs', 'horizon')):
        raise ValueError('environments and horizon must be positive integers')
    heads = base.get('heads', 4)
    if type(heads) is not int or heads <= 0 or any(width % heads for _, _, _, width in ARMS):
        raise ValueError('attention heads must divide all model widths')
    fixed = copy.deepcopy(base)
    fixed.pop('progress_reward_schedule', None)
    fixed.update(decks=list(DECKS), universal_decks=True, stakes=[1], curriculum=False, eval_every=0,
                 gamma=1., heads=heads, progress_reward_scale=.5, terminal_reward_scale=1.)
    jobs = [_job('screen', arm, seed, dict(fixed, seed=seed, architecture=architecture,
                                         layers=layers, width=width), steps)
            for arm, architecture, layers, width in ARMS for seed in seeds]
    random.Random(SHUFFLE_SEED).shuffle(jobs)
    return jobs


def build_finalists(screen: list[dict], arms: list[str], results: dict, steps: int) -> list[dict]:
    jobs = []
    for parent in screen:
        if parent['arm'] in arms:
            job = _job('finalists', parent['arm'], parent['seed'], parent['config'], steps, parent['steps'])
            jobs.append(dict(job, parent=parent['id'], parent_sha256=results[parent['id']]['checkpoint_sha256']))
    random.Random(SHUFFLE_SEED + 1).shuffle(jobs)
    return jobs


def build_rewards(finalists: list[dict], selected: str) -> list[dict]:
    jobs = []
    for parent in finalists:
        if parent['arm'] == selected:
            cfg, steps, seed = parent['config'], parent['steps'], parent['seed']
            jobs.append(_job('rewards', 'control', seed, cfg, steps))
            jobs.append(_job('rewards', 'terminal', seed, dict(cfg, progress_reward_scale=0.), steps))
            schedule = dict(kind='linear', start_steps=0, end_steps=steps, final_scale=DECAY_FINAL_SCALE)
            jobs.append(_job('rewards', 'decay', seed, dict(cfg, progress_reward_schedule=schedule), steps))
    random.Random(SHUFFLE_SEED + 2).shuffle(jobs)
    return jobs


def freeze_manifest(path: Path, frozen: dict) -> dict:
    if path.exists():
        manifest = _read(path)
        if manifest.get('protocol') != PROTOCOL or manifest.get('frozen') != frozen:
            raise ValueError('study request differs from frozen manifest')
        return manifest
    if any(p.name != 'trainer.lock' for p in path.parent.iterdir()):
        raise ValueError(f'study directory contains existing artifacts: {path.parent}')
    manifest = dict(protocol=PROTOCOL, frozen=frozen, jobs={'screen': frozen['screen']}, results={}, rankings={})
    _save(path, manifest)
    return manifest


def _rank(row: dict) -> tuple:
    return tuple(row['metrics'][k] for k in RANK_FIELDS)


def paired_ranking(rows: list[dict], seeds: list[int]) -> list[dict]:
    by_arm = {}
    for row in rows:
        arm, seed = row['arm'], row['seed']
        group = by_arm.setdefault(arm, {})
        if seed in group:
            raise ValueError(f'duplicate result for {arm} seed {seed}')
        group[seed] = row
    complete = {arm: group for arm, group in by_arm.items() if set(group) == set(seeds)}
    ranks = {arm: {} for arm in complete}
    for seed in seeds:
        keys = {arm: _rank(group[seed]) for arm, group in complete.items()}
        for arm, key in keys.items():
            above = sum(other > key for other in keys.values())
            tied = sum(other == key for other in keys.values())
            ranks[arm][str(seed)] = 1 + above + (tied-1)/2
    ranking = [dict(arm=arm, mean_rank=statistics.mean(ranks[arm].values()), ranks_by_seed=ranks[arm],
                    mean_metrics={k: statistics.mean(group[s]['metrics'][k] for s in seeds) for k in RANK_FIELDS},
                    seeds=seeds) for arm, group in complete.items()]
    return sorted(ranking, key=lambda r: (r['mean_rank'], tuple(-r['mean_metrics'][k] for k in RANK_FIELDS), r['arm']))


def validation_metrics(result, rows, update, checkpoint_sha256, start, per_deck):
    def require(condition, detail):
        if not condition:
            raise ValueError('validation artifact mismatch: '+detail)

    total = len(DECKS) * per_deck
    require(result.get('split') == 'validation' and result.get('stake') == 1
            and result.get('seed_schema') == SEED_SCHEMA and result.get('index_start') == start,
            'split/stake/seed scheme')
    require(all(result.get(k, 0) == 0 for k in ('search_simulations', 'search_refusals', 'search_observer_refusals'))
            and result.get('search_budget') == 0, 'policy-only evaluation')
    require(result.get('checkpoint_update') == update and result.get('checkpoint_sha256') == checkpoint_sha256,
            'checkpoint identity')
    require(result.get('episodes') == result.get('attempts') == total == len(rows)
            and result.get('quality_valid') is True and result.get('censored') == 0, 'episode budget or quality')
    require(result.get('diagnostics', {}).get('engine_faults_all_lanes') ==
            dict(refusals=0, rebuild_errors=0, overflows=0), 'native fault counts')
    expected = {(d, i) for d in DECKS for i in range(start, start+per_deck)}
    require({(r.get('deck'), r.get('index')) for r in rows} == expected, 'episode identities')
    for row in rows:
        d, i = row['deck'], row['index']
        require(row.get('split') == 'validation' and row.get('stake') == 1
                and row.get('seed') == seed_for('validation', d, 1, i), 'episode seed or split')
        if 'public_seed' in row:
            require(row['public_seed'] == public_seed_for('validation', d, 1, i), 'public sampler seed')
        require(row.get('reason') in {'win', 'loss', 'won', 'lost'} and not row.get('truncated', False)
                and row.get('won') is (row['reason'] in {'win', 'won'}), 'natural completion')
        require(type(row.get('max_ante')) is int and row['max_ante'] >= 1
                and type(row.get('rounds')) is int and row['rounds'] >= 0, 'historical round and Ante counts')
    cells = result.get('cells', [])
    require(len(cells) == len(DECKS) and {c.get('deck') for c in cells} == set(DECKS), 'deck coverage')
    for cell in cells:
        deck = cell['deck']
        recount = summarize_cell(deck, 1, [r for r in rows if r['deck'] == deck])
        require(all(cell.get(k) == v for k, v in recount.items()), 'per-deck recount')
    wins = sum(r['won'] for r in rows)
    require(result.get('wins') == wins, 'aggregate wins')
    return dict(wins=wins, episodes=total, mean_rounds=statistics.mean(r['rounds'] for r in rows),
                **{f'reach_ante{a}': sum(r['max_ante'] >= a for r in rows)/total for a in (4, 6, 8)})


def source_identity(base: dict) -> dict:
    import torch
    identity = learning_source_identity(base)
    root = Path(__file__).resolve().parents[2]
    package = root/'balatro_ai'
    files = (*(package/name for name in identity['python_sha256']), package/'reward_schedule.py',
             package/'search.py', *root.glob('native/src/*.rs'), root/'native/Cargo.toml',
             root/'native/Cargo.lock', Path(__file__), Path(__file__).with_name('research_cycle.py'),
             Path(__file__).with_name('public_memory.py'))
    identity['source_sha256'] = {p.relative_to(root).as_posix(): _sha(p) for p in files}
    identity['runtime'] = dict(python=platform.python_version(), torch=str(torch.__version__),
                               torch_cuda=torch.version.cuda, platform=platform.system())
    expected = dict(schema_version=5, action_version=3, global_dim=1171, entity_count=96,
                    inventory_count=128, inventory_dim=8, candidate_dim=40)
    if any(identity['schema'].get(k) != v for k, v in expected.items()):
        raise ValueError('study requires schema 5 with public history and the complete inventory interface')
    return identity


def _artifact(directory: Path, job: dict, frozen: dict, seconds: float, parent_seconds: float) -> dict:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('job requires measured positive training time')
    saved_config = directory/'config.json'
    cfg_hash = check_config(saved_config, job['config'])
    schema = frozen['source']['schema']
    checkpoint = directory/'checkpoint.pt'
    checkpoint_sha, progress = check_checkpoint(checkpoint, job['config'], schema, update=job['updates'],
                                                steps=job['steps'], restarts=job['restarts'])
    status, status_sha = check_latest(directory/'training', job['config'], schema, progress)
    if _sha(directory/'training'/'checkpoints'/'latest.pt') != checkpoint_sha:
        raise ValueError('trainer checkpoint differs from immutable validation snapshot')
    expected_device = job['config'].get('device', 'auto')
    if expected_device != 'auto' and status.get('device') != expected_device:
        raise ValueError('trainer device differs from the frozen job')
    evaluation_dir = directory/'validation'
    evaluation = evaluation_dir/'evaluation.json'
    result = _read(evaluation)
    eval_id = result['eval_id']
    if not eval_id.startswith('validation-') or any(c not in '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-' for c in eval_id):
        raise ValueError('invalid evaluation identifier')
    episodes = evaluation_dir/f'{eval_id}-episodes.jsonl'
    rows = [json.loads(line) for line in episodes.read_bytes().splitlines()]
    val = frozen['validation']
    if val['device'] != 'auto' and result.get('device') != val['device']:
        raise ValueError('validation device differs from the frozen job')
    metrics = validation_metrics(result, rows, job['updates'], checkpoint_sha, val['index_start'], val['episodes'])
    total_seconds = seconds + parent_seconds
    metrics.update(training_dps=job['steps']/total_seconds, validation_seconds=result['seconds'])
    return dict(id=job['id'], arm=job['arm'], seed=job['seed'], phase=job['phase'],
                updates=job['updates'], steps=job['steps'], restarts=job['restarts'], job=job,
                training_seconds=seconds, total_training_seconds=total_seconds, metrics=metrics,
                checkpoint=str(checkpoint.resolve()), checkpoint_sha256=checkpoint_sha, config_sha256=cfg_hash,
                status_sha256=status_sha, evaluation_sha256=_sha(evaluation), episodes_sha256=_sha(episodes),
                eval_id=eval_id, per_deck=result['cells'], validation_diagnostics=result.get('diagnostics', {}),
                sample_coverage=progress.get('sample_coverage', {}), model_parameters=status.get('model_parameters'),
                train_wins=progress['train']['wins'], train_episodes=progress['train']['episodes'])


def _launch(command: list[str], log: Path) -> float:
    start = time.perf_counter()
    with log.open('x', encoding='utf-8') as stream:
        print(json.dumps(command), file=stream, flush=True)
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return time.perf_counter() - start


def _run_job(root: Path, job: dict, frozen: dict, completed: dict, launch: bool) -> dict:
    from balatro_ai.checkpoint import atomic_copy
    directory = root/'jobs'/job['id']
    finished = directory/'result.json'
    parent = completed[job['parent']] if 'parent' in job else None
    parent_seconds = parent['total_training_seconds'] if parent else 0.
    if parent and (parent['checkpoint_sha256'] != job['parent_sha256']
                   or _sha(Path(parent['checkpoint'])) != job['parent_sha256']):
        raise ValueError('continuation parent changed after the finalist plan was frozen')
    if finished.exists():
        saved = _read(finished)
        verified = _artifact(directory, job, frozen, saved['training_seconds'], parent_seconds)
        if saved != verified:
            raise ValueError(f'completed job artifact changed: {directory}')
        return verified
    if directory.exists():
        raise ValueError(f'partial or unverified trainer job at {directory}; use a fresh --run path')
    if not launch:
        raise ValueError(f'prerequisite job has no verified result: {job["id"]}')
    directory.mkdir(parents=True)
    config = directory/'config.json'
    _save(config, job['config'])
    train_dir = directory/'training'
    command = [sys.executable, '-m', 'balatro_ai.train', '--config', str(config), '--run', str(train_dir),
               '--updates', str(job['additional_updates'])]
    if parent:
        command.extend(('--resume', parent['checkpoint']))
    seconds = _launch(command, directory/'training.log')
    source = train_dir/'checkpoints'/'latest.pt'
    sha, progress = check_checkpoint(source, job['config'], frozen['source']['schema'], update=job['updates'],
                                     steps=job['steps'], restarts=job['restarts'])
    check_latest(train_dir, job['config'], frozen['source']['schema'], progress)
    checkpoint = directory/'checkpoint.pt'
    atomic_copy(source, checkpoint)
    if _sha(checkpoint) != sha:
        raise ValueError('checkpoint changed while creating the immutable validation snapshot')
    val = frozen['validation']
    command = [sys.executable, '-m', 'balatro_ai.evaluate', '--checkpoint', str(checkpoint),
               '--run', str(directory/'validation'), '--split', 'validation', '--all-decks', '--stakes', '1',
               '--index-start', str(val['index_start']), '--episodes', str(val['episodes']),
               '--num-envs', str(val['envs']), '--threads', str(val['threads']), '--device', val['device']]
    _launch(command, directory/'validation.log')
    verified = _artifact(directory, job, frozen, seconds, parent_seconds)
    _save(finished, verified)
    return verified


def _run_phase(root: Path, name: str, jobs: list[dict], manifest: dict, base: dict, launch: bool) -> list[dict]:
    if manifest['jobs'].setdefault(name, jobs) != jobs:
        raise ValueError(f'{name} job plan differs from the frozen study')
    path = root/'manifest.json'
    if launch and any(job['id'] not in manifest['results'] for job in jobs):
        manifest['phase'] = name
    _save(path, manifest)
    rows = []
    for job in jobs:
        if source_identity(base) != manifest['frozen']['source']:
            raise ValueError('study source, native binary, schema or runtime changed')
        print(json.dumps(dict(phase=name, job=job['id'])), flush=True)
        result = _run_job(root, job, manifest['frozen'], manifest['results'], launch)
        if source_identity(base) != manifest['frozen']['source']:
            raise ValueError('study source, native binary, schema or runtime changed during a job')
        if manifest['results'].setdefault(job['id'], result) != result:
            raise ValueError(f'{job["id"]} differs from recorded study evidence')
        _save(path, manifest)
        rows.append(result)
    return rows


def run(args: argparse.Namespace) -> dict:
    from balatro_ai.train import run_lock
    config_path = Path(args.config)
    raw = config_path.read_bytes()
    base = json.loads(raw)
    root = Path(args.run).resolve()
    if min(args.eval_episodes, args.eval_envs, args.eval_threads) <= 0:
        raise ValueError('validation episodes, environments and threads must be positive')
    screen = build_screen(base, args.seeds, args.screen_decisions)
    _job('budget-check', 'check', screen[0]['seed'], screen[0]['config'], args.final_decisions, args.screen_decisions)
    frozen = dict(config_sha256=hashlib.sha256(raw).hexdigest(), source=source_identity(base),
                  seeds=args.seeds, screen=screen, final_steps=args.final_decisions, finalist_count=2,
                  validation=dict(split='validation', stake=1, decks=list(DECKS), index_start=VALIDATION_START,
                                  episodes=args.eval_episodes, envs=args.eval_envs, threads=args.eval_threads,
                                  device=args.eval_device, seed_schema=SEED_SCHEMA),
                  ranking=list(RANK_FIELDS), reward_recipes=dict(control=.5, terminal=0., decay_final=DECAY_FINAL_SCALE))
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        path = root/'manifest.json'
        manifest = freeze_manifest(path, frozen)
        screen_rows = _run_phase(root, 'screen', screen, manifest, base, args.phase in {'screen', 'all'})
        ranking = paired_ranking(screen_rows, args.seeds)
        manifest['rankings']['screen'] = ranking
        _save(path, manifest)
        if args.phase == 'screen':
            return manifest
        finalists = build_finalists(screen, [r['arm'] for r in ranking[:2]], manifest['results'], args.final_decisions)
        finalist_rows = _run_phase(root, 'finalists', finalists, manifest, base, args.phase in {'finalists', 'all'})
        ranking = paired_ranking(finalist_rows, args.seeds)
        manifest['rankings']['finalists'] = ranking
        _save(path, manifest)
        if args.phase == 'finalists':
            return manifest
        architecture = ranking[0]['arm']
        rewards = build_rewards(finalists, architecture)
        reward_rows = _run_phase(root, 'rewards', rewards, manifest, base, True)
        ranking = paired_ranking(reward_rows, args.seeds)
        manifest['rankings']['rewards'] = ranking
        selected = ranking[0]['arm']
        source = max((r for r in reward_rows if r['arm'] == selected), key=lambda r: (_rank(r), -r['seed']))
        manifest['recommendation'] = dict(architecture_arm=architecture, reward_arm=selected, seed=source['seed'],
                                          job_id=source['id'], config=source['job']['config'],
                                          checkpoint=source['checkpoint'], checkpoint_sha256=source['checkpoint_sha256'],
                                          steps=source['steps'], update=source['updates'], metrics=source['metrics'],
                                          provisional=ranking[0]['mean_metrics']['wins'] == 0,
                                          caveats=[
                                              'Selection reuses one validation pool; use untouched test identities after freezing the choice.',
                                              'One paired rank per independent training seed; short budgets do not establish a global optimum.',
                                              'Finalists continue screen checkpoints with fresh environments. All three reward arms start fresh and use the same uninterrupted budget.',
                                              'Training timing includes subprocess setup and checkpoint writes, and excludes validation.',
                                              'The initial-skill study concerns White Stake; higher stakes require separate validation.',
                                          ])
        manifest['phase'] = 'complete'
        _save(path, manifest)
        _save(root/'recommendation.json', manifest['recommendation'])
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--phase', choices=(*PHASES, 'all'), default='all')
    parser.add_argument('--screen-decisions', type=int, default=524288)
    parser.add_argument('--final-decisions', type=int, default=1048576)
    parser.add_argument('--seeds', type=int, nargs='+', default=[27011, 39019])
    parser.add_argument('--eval-episodes', type=int, default=16, help='Validation episodes per White Stake deck')
    parser.add_argument('--eval-envs', type=int, default=16)
    parser.add_argument('--eval-threads', type=int, default=4)
    parser.add_argument('--eval-device', choices=('cuda', 'cpu', 'auto'), default='cuda')
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps(dict(phase=result['phase'], jobs=len(result['results']),
                          recommendation=result.get('recommendation'))), flush=True)


if __name__ == '__main__':
    main()
