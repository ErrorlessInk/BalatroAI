"""Experiment 3: matched learner factorial, precision guards and real online PPO.

Example (GPU, >=3 repetitions of final configurations):
    python -m balatro_ai.experiments.performance --config configs/laptop.json \
        --output runs/experiments/e3.json --device cuda --repeats 3

The fixed-data factorial isolates execution changes; recommendations use repeated
online collection + learning, never frozen-batch forward throughput. No network
service is created and no other host is contacted.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, _revision, model_from_config
from balatro_ai.env import NativeEnv
from balatro_ai.performance import (behavior_replay, execution_settings, make_optimizer, measure_transport,
                                    precision_comparison)
from balatro_ai.ppo import OutcomeReservoir
from balatro_ai.train import NATURAL_REASONS, collect, device_for, learn, training_decks, write_json


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _env(cfg, seed):
    return NativeEnv(num_envs=cfg['num_envs'], num_threads=cfg.get('num_threads', 12), seed=seed,
                     stakes=cfg.get('stakes', [1]), decks=training_decks(cfg),
                     candidates=cfg.get('candidates', 64), preview_budget=cfg.get('preview_budget', 16),
                     max_steps=cfg.get('max_steps', 1500))


def _model(schema, cfg, initial, device):
    model = model_from_config(schema, cfg).to(device)
    model.load_state_dict(initial)
    return model.train()


def _finite(metrics):
    return all(math.isfinite(v) for v in metrics.values())


def _moments(values):
    return dict(median=statistics.median(values), minimum=min(values), maximum=max(values),
                repeats=len(values), samples=values)


def _merge_counts(total, update):
    for key, value in update.items():
        if isinstance(value, dict):
            _merge_counts(total.setdefault(key, {}), value)
        elif isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


def _episode_reasons(total, episodes):
    for episode in episodes:
        reason = str(episode.get('reason', 'unknown'))
        total[reason] = total.get(reason, 0)+1


def _quality(stats, reasons, generated, accepted):
    return dict(faults=sum(stats.get(k, 0) for k in ('refusals', 'overflows', 'rebuild_errors')),
                censored_transitions=generated-accepted,
                censored_episodes=sum(n for reason,n in reasons.items() if reason not in NATURAL_REASONS))


def _state_agreement(reference, candidate):
    largest = 0.
    equivalent = True
    for name, expected in reference.items():
        actual = candidate[name]
        largest = max(largest, (actual-expected).abs().max().item())
        equivalent &= torch.allclose(actual, expected, atol=1e-6, rtol=1e-4)
    return dict(max_parameter_abs_error=largest, passes_guard=bool(equivalent),
                guard='all parameters atol=1e-6, rtol=1e-4 after identical PPO minibatch permutations')


def _fixed_update(schema, initial, batch, cfg, device, seed):
    model = _model(schema, cfg, initial, device)
    optimizer = make_optimizer(model, cfg)
    _seed(seed)
    _sync(device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = learn(model, optimizer, batch, cfg)
    _sync(device)
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20 if device == 'cuda' else 0.
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    row = dict(seconds=elapsed, losses=losses, finite=_finite(losses), peak_allocated_mib=peak,
               accepted=int(batch['valid'].sum()), generated=batch['valid'].numel())
    del model, optimizer
    return row, state


def _online(schema, initial, cfg, device, seed, updates, warmup_updates):
    """Real environment + stochastic actor + complete production learn(), no replay."""
    _seed(seed)
    model = _model(schema, cfg, initial, device)
    optimizer = make_optimizer(model, cfg)
    env = _env(cfg, seed)
    if env.spec() != schema:
        raise ValueError('native schema changed during benchmark')
    packet = env.reset()
    reservoir = OutcomeReservoir(cfg['num_envs'], cfg.get('outcome_states_per_episode', 4),
                                 cfg.get('outcome_samples_per_update', 1024), seed+1)
    precision = execution_settings(device, cfg)['precision']
    _seed(seed+2)  # Model construction and setup do not consume the sampling seed.
    behavior = None
    warmup = dict(stats={}, episode_reasons={}, generated=0, accepted=0)
    # The real recorded actor probabilities are checked outside the timing window.
    # With no update warmup, a small explicitly excluded preflight is still required.
    for warm in range(max(1, warmup_updates)):
        horizon = cfg['horizon'] if warmup_updates else min(4, cfg['horizon'])
        packet, batch, episodes, stats, _ = collect(env, packet, model, horizon, device,
                                                   outcome_memory=reservoir, precision=precision)
        _merge_counts(warmup['stats'], stats)
        _episode_reasons(warmup['episode_reasons'], episodes)
        warmup['generated'] += batch['valid'].numel()
        warmup['accepted'] += int(batch['valid'].sum())
        warmup.update(_quality(warmup['stats'], warmup['episode_reasons'],
                               warmup['generated'], warmup['accepted']))
        if warm == 0:
            valid = batch['valid'].flatten()
            if not bool(valid.any()):
                return dict(config=cfg, seed=seed, passes_guard=False,
                            error='warmup_no_valid_transitions', warmup=warmup)
            selection = slice(None) if bool(valid.all()) else valid
            behavior = behavior_replay(model, {k:v[selection] for k,v in batch['obs'].items()},
                                       batch['actions'][selection], batch['old_logp'][selection],
                                       precision, cfg['minibatch'], batch['values'].flatten()[selection])
            if not behavior['passes_guard']:
                return dict(config=cfg, seed=seed, passes_guard=False, error='behavior_replay_failed',
                            behavior_replay=behavior, warmup=warmup)
        if warmup_updates:
            learn(model, optimizer, batch, cfg)
    _sync(device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    rows, total_stats, reasons = [], {}, {}
    accepted = generated = 0
    collect_seconds = learner_seconds = 0.
    started = time.perf_counter()
    for update in range(updates):
        start = time.perf_counter()
        packet, batch, episodes, stats, _ = collect(env, packet, model, cfg['horizon'], device,
                                                   outcome_memory=reservoir, precision=precision)
        _sync(device)
        ctime = time.perf_counter()-start
        start = time.perf_counter()
        losses = learn(model, optimizer, batch, cfg)
        _sync(device)
        ltime = time.perf_counter()-start
        collect_seconds += ctime
        learner_seconds += ltime
        accepted += int(batch['valid'].sum())
        generated += batch['valid'].numel()
        _merge_counts(total_stats, stats)
        _episode_reasons(reasons, episodes)
        rows.append(dict(update=update+1, collection_seconds=ctime, learner_seconds=ltime,
                         stats=stats, losses=losses, completed_episodes=len(episodes)))
    _sync(device)
    wall = time.perf_counter()-started
    quality = _quality(total_stats, reasons, generated, accepted)
    finite = all(_finite(row['losses']) for row in rows)
    result = dict(seed=seed, config=cfg, updates=rows, stats=total_stats, episode_reasons=reasons,
                  generated=generated, accepted=accepted, censored=generated-accepted,
                  accepted_fraction=accepted/max(1, generated), finite=finite, **quality,
                  passes_guard=finite and not any(quality.values()) and
                               not any(warmup[key] for key in quality),
                  behavior_replay=behavior,
                  warmup=warmup,
                  warmup_updates_excluded=warmup_updates, collection_seconds=collect_seconds,
                  preflight_decisions_excluded=cfg['num_envs']*min(4, cfg['horizon']) if not warmup_updates else 0,
                  learner_seconds=learner_seconds, end_to_end_wall_seconds=wall,
                  applied_dps=total_stats.get('decisions', 0)/wall,
                  meaningful_dps=total_stats.get('meaningful_decisions', 0)/wall,
                  accepted_dps=accepted/wall,
                  collection_applied_dps=total_stats.get('decisions', 0)/max(collect_seconds, 1e-9),
                  cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device == 'cuda' else 0.,
                  cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device == 'cuda' else 0.)
    del model, optimizer, env, batch
    gc.collect()
    return result


def _online_record(schema, initial, cfg, device, seed, updates, warmup_updates):
    """A failing optional path is recorded and excluded; unrelated errors still surface."""
    try:
        return _online(schema, initial, cfg, device, seed, updates, warmup_updates)
    except torch.OutOfMemoryError as exc:
        row = dict(config=cfg, seed=seed, passes_guard=False, error='out_of_memory', detail=str(exc))
    except RuntimeError as exc:
        if 'non-finite' not in str(exc):
            raise
        row = dict(config=cfg, seed=seed, passes_guard=False, error='nonfinite_gradient', detail=str(exc))
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return row


def benchmark(args):
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    for name, value in dict(num_envs=args.envs, horizon=args.horizon, minibatch=args.minibatch,
                            num_threads=args.threads, torch_threads=args.torch_threads).items():
        if value is not None:
            cfg[name] = value
    cfg.setdefault('num_envs', 512)
    cfg.setdefault('horizon', 32)
    cfg.setdefault('minibatch', 1024)
    cfg.setdefault('phase_advantage_norm', True)
    cfg.setdefault('credit_assignment', 'primitive')
    cfg['universal_decks'] = True
    cfg['decks'] = training_decks(cfg)
    if args.mixed_stakes:
        cfg['stakes'] = list(range(1, 9))
    device = device_for(args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but this process has no CUDA device')
    cfg['device'] = device
    torch.set_num_threads(cfg.get('torch_threads', 2))
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    seed = int(args.seed if args.seed is not None else cfg.get('seed', 473819))
    _seed(seed)
    env = _env(cfg, seed)
    schema = env.spec()
    model = model_from_config(schema, cfg).to(device).train()
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if any(checkpoint['schema'].get(k) != schema.get(k) for k in SCHEMA_KEYS):
            raise ValueError('benchmark checkpoint schema does not match the actual native engine')
        model.load_state_dict(checkpoint['model'])
    initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    packet = env.reset()
    reservoir = OutcomeReservoir(cfg['num_envs'], cfg.get('outcome_states_per_episode', 4),
                                 cfg.get('outcome_samples_per_update', 1024), seed+1)
    packet, _, _, _, _ = collect(env, packet, model, min(4, cfg['horizon']), device,
                                outcome_memory=reservoir, precision='fp32')
    _, batch, episodes, stats, _ = collect(env, packet, model, cfg['horizon'], device,
                                         outcome_memory=reservoir, precision='fp32')
    valid = batch['valid'].flatten()
    if not bool(valid.any()):
        raise RuntimeError('fixed rollout contains no valid decisions')
    comparison_obs = {k:v[valid] for k,v in batch['obs'].items()}
    comparison_actions = batch['actions'][valid]
    bf16 = precision_comparison(model, comparison_obs, comparison_actions, 'bf16', cfg['minibatch'])
    extra = {k:batch[k].flatten() for k in ('actions', 'old_logp', 'rewards', 'values', 'next_values',
                                           'terminated', 'truncated', 'valid', 'outcomes')}
    transport = measure_transport(batch['obs'], extra, args.repeats)
    report = dict(experiment=3, status='running', source_revision=_revision(), schema=schema,
                  config=cfg, initial_checkpoint=args.checkpoint, seed=seed,
                  machine=dict(platform=platform.platform(), processor=platform.processor(),
                               torch=str(torch.__version__), cuda=torch.version.cuda,
                               gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                               matmul_precision=torch.get_float32_matmul_precision()),
                  parameters=sum(p.numel() for p in model.parameters()),
                  fixed_data=dict(generated=valid.numel(), accepted=int(valid.sum()),
                                  stats=stats, completed_episodes=len(episodes),
                                  outcome_samples=len(batch.get('completed_outcomes') or [])),
                  precision=bf16, transport=transport, paired_factorial={}, online_screen=[], finalists=[],
                  limitations=[
                      'A synchronous actor and learner; no actor-policy lag or networking is introduced.',
                      'Online times include simulation, public reconstruction, candidates/previews, sampling, transfer, GAE and optimizer; exclude checkpoint/dashboard/evaluation I/O.',
                      'Short newly initialized runs underrepresent late-Antes and large inventories; repeat with an appropriate trained checkpoint.',
                      'Compression is measured locally; two-host throughput and link utilization are not measured.',
                      'Payload bytes include observation and flat rollout arrays, but exclude the separate completed-outcome reservoir and model snapshots.',
                      'Fixed-data times include first optimizer-state allocation; final online times exclude explicit warmup updates.',
                  ])
    package = Path(__file__).resolve().parents[1]
    report['source_sha256'] = {name:hashlib.sha256((package/name).read_bytes()).hexdigest()
                               for name in ('train.py', 'ppo.py', 'model.py', 'credit.py', 'env.py',
                                            'performance.py', 'experiments/performance.py')}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        write_json(output, report)
    save()
    # Initialize autograd/optimizer kernels outside all reported measurements.
    warm_cfg = {**cfg, 'rollout_device':'cpu', 'fused_optimizer':False, 'precision':'fp32'}
    learn(model, make_optimizer(model, warm_cfg), batch, warm_cfg)
    del model, env, comparison_obs, comparison_actions
    gc.collect()
    arms = [(f'{storage}_{"fused" if fused else "ordinary"}',
             {**cfg, 'rollout_device':storage, 'fused_optimizer':fused, 'precision':'fp32'})
            for storage in ('cpu', 'cuda') for fused in (False, True)]
    if device != 'cuda':
        # Do not report four copies of the same CPU fallback as a measured 2x2 factorial.
        report['factorial_scope'] = 'CPU diagnostic only; CUDA residency/fused cells unavailable'
        arms = arms[:1]
    else:
        report['factorial_scope'] = 'matched 2x2 on one CUDA model: transfer placement x AdamW implementation'
    states = {}
    for repeat in range(args.repeats):
        order = arms.copy()
        random.Random(seed+repeat).shuffle(order)
        for name, arm_cfg in order:
            print(json.dumps(dict(stage='paired_factorial', arm=name, repeat=repeat+1)), flush=True)
            row, state = _fixed_update(schema, initial, batch, arm_cfg, device, seed+10)
            row['repeat'] = repeat+1
            report['paired_factorial'].setdefault(name, dict(config=arm_cfg, runs=[]))['runs'].append(row)
            if repeat == 0:
                states[name] = state
            save()
    reference = states['cpu_ordinary']
    for name, arm in report['paired_factorial'].items():
        arm['seconds'] = _moments([row['seconds'] for row in arm['runs']])
        arm['equivalence'] = _state_agreement(reference, states[name])
        arm['passes_guard'] = arm['equivalence']['passes_guard'] and all(row['finite'] for row in arm['runs'])
    eligible = [(name, arm) for name, arm in report['paired_factorial'].items() if arm['passes_guard']]
    if not eligible:
        raise RuntimeError('all fixed-data paths failed their numerical guards')
    best_name, best_arm = min(eligible, key=lambda pair:pair[1]['seconds']['median'])
    selected = best_arm['config']
    report['fixed_data_selected_path'] = best_name
    if bf16['effective_precision'] == 'bf16' and bf16['passes_guard']:
        candidate_cfg = {**selected, 'precision':'bf16'}
        rows = []
        for repeat in range(args.repeats):
            try:
                row, _ = _fixed_update(schema, initial, batch, candidate_cfg, device, seed+10)
            except RuntimeError as exc:
                if 'non-finite' not in str(exc):
                    raise
                report['bf16_fixed_data'] = dict(config=candidate_cfg, runs=rows, passes_guard=False,
                                                 error='nonfinite_gradient', detail=str(exc))
                save()
                break
            rows.append(row)
            report['bf16_fixed_data'] = dict(config=candidate_cfg, runs=rows)
            save()
        else:
            report['bf16_fixed_data'].update(seconds=_moments([r['seconds'] for r in rows]),
                                             passes_guard=all(r['finite'] for r in rows))
    del reference, states, batch
    gc.collect()
    precisions = ['fp32']
    if report.get('bf16_fixed_data', {}).get('passes_guard'):
        precisions.append('bf16')
    grid = [{**selected, 'num_envs':envs, 'minibatch':minibatch, 'precision':precision}
            for envs in args.sweep_envs for minibatch in args.sweep_minibatches for precision in precisions]
    random.Random(seed+101).shuffle(grid)
    for screen_cfg in grid:
        label = f"n{screen_cfg['num_envs']}_b{screen_cfg['minibatch']}_{screen_cfg['precision']}"
        print(json.dumps(dict(stage='online_screen', config=label)), flush=True)
        row = _online_record(schema, initial, screen_cfg, device, seed+1000,
                             args.online_updates, args.warmup_updates)
        report['online_screen'].append(row)
        save()
    screened = sorted((r for r in report['online_screen'] if r['passes_guard']),
                      key=lambda r:r['applied_dps'], reverse=True)[:args.finalists]
    report['finalists'] = [dict(config=candidate['config'], runs=[]) for candidate in screened]
    # Interleave paired repetitions so laptop temperature/order is not a path effect.
    # Seed the initial order and rotate it, balancing positions better than blocked runs.
    final_order = list(range(len(report['finalists'])))
    random.Random(seed+3000).shuffle(final_order)
    report['finalist_run_order'] = []
    for repeat in range(args.repeats):
        shift = repeat % max(1, len(final_order))
        order = final_order[shift:] + final_order[:shift]
        for index in order:
            final = report['finalists'][index]
            final_cfg = final['config']
            print(json.dumps(dict(stage='online_final', envs=final_cfg['num_envs'],
                                  minibatch=final_cfg['minibatch'], precision=final_cfg['precision'],
                                  repeat=repeat+1)), flush=True)
            report['finalist_run_order'].append(dict(repeat=repeat+1, finalist=index, seed=seed+2000+repeat))
            final['runs'].append(_online_record(schema, initial, final_cfg, device, seed+2000+repeat,
                                                args.online_updates, args.warmup_updates))
            save()
    for final in report['finalists']:
        timed = [r for r in final['runs'] if 'applied_dps' in r]
        final['passes_guard'] = all(r['passes_guard'] for r in final['runs'])
        if timed:
            final.update(applied_dps=_moments([r['applied_dps'] for r in timed]),
                         meaningful_dps=_moments([r['meaningful_dps'] for r in timed]),
                         peak_mib=max(r['cuda_peak_allocated_mib'] for r in timed))
    qualified = [r for r in report['finalists'] if r['passes_guard']]
    if qualified:
        winner = max(qualified, key=lambda r:r['applied_dps']['median'])
        report['recommendation'] = dict(config=winner['config'], applied_dps=winner['applied_dps'],
                                         meaningful_dps=winner['meaningful_dps'], peak_mib=winner['peak_mib'],
                                         minimum_3_repeats_met=args.repeats >= 3,
                                         measured_20k=winner['applied_dps']['median'] >= 20000,
                                         basis='highest median complete online PPO applied dps among measured qualifying finalists')
    else:
        report['recommendation'] = None
    report['status'] = 'complete'
    save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/laptop.json')
    parser.add_argument('--output', default='runs/experiments/e3.json')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--checkpoint', help='Trusted checkpoint with exactly the current native schema')
    parser.add_argument('--envs', type=int)
    parser.add_argument('--horizon', type=int)
    parser.add_argument('--minibatch', type=int)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--torch-threads', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--online-updates', type=int, default=2)
    parser.add_argument('--warmup-updates', type=int, default=1)
    parser.add_argument('--sweep-envs', nargs='+', type=int, default=[256, 512, 1024])
    parser.add_argument('--sweep-minibatches', nargs='+', type=int, default=[1024, 2048])
    parser.add_argument('--finalists', type=int, default=2)
    parser.add_argument('--mixed-stakes', action='store_true')
    args = parser.parse_args(argv)
    positive = [args.repeats, args.online_updates, args.finalists, *args.sweep_envs,
                *args.sweep_minibatches, *(v for v in (args.envs, args.horizon, args.minibatch,
                                                      args.threads, args.torch_threads) if v is not None)]
    if min(positive) < 1 or args.warmup_updates < 0:
        parser.error('counts must be positive; warmup-updates may be zero')
    report = benchmark(args)
    print(json.dumps(dict(output=str(Path(args.output).resolve()), status=report['status'],
                          recommendation=report['recommendation']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
