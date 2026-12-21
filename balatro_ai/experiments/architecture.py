"""Experiment 3 sub-study: matched online throughput for 2x96, 3x128 and 4x192.

This measures execution cost, memory and protocol guards, not learning strength.
Use --performance-report to hold the selected E3 execution/workload settings fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, _revision, model_from_config
from balatro_ai.experiments.performance import _env, _moments, _online_record, _seed
from balatro_ai.performance import execution_settings
from balatro_ai.train import device_for, training_decks, write_json


ARCHITECTURES = ((2, 96), (3, 128), (4, 192))
FIXED_FIELDS = ('num_envs', 'horizon', 'minibatch', 'candidates', 'preview_budget', 'heads',
                'num_threads', 'torch_threads', 'precision', 'rollout_device', 'fused_optimizer',
                'score_prior', 'epochs', 'credit_assignment', 'phase_advantage_norm', 'stakes', 'decks')


def load_configuration(config, performance_report):
    if performance_report:
        source = json.loads(Path(performance_report).read_text(encoding='utf-8'))
        if source.get('status') != 'complete' or not source.get('recommendation'):
            raise ValueError('architecture study requires a completed qualifying E3 recommendation')
        return dict(source['recommendation']['config'])
    return json.loads(Path(config).read_text(encoding='utf-8'))


def _initial_state(schema, cfg, seed, checkpoint):
    _seed(seed)
    model = model_from_config(schema, cfg)
    initialization = 'fresh'
    if checkpoint:
        previous = checkpoint['config']
        keys = ('architecture', 'layers', 'width', 'heads')
        defaults = dict(architecture='entity_transformer_v1', layers=3, width=128, heads=4)
        compatible = all(previous.get(key, defaults[key]) == cfg.get(key, defaults[key]) for key in keys)
        if compatible:
            if any(checkpoint['schema'].get(key) != schema.get(key) for key in SCHEMA_KEYS):
                raise ValueError('matching-architecture checkpoint has an incompatible native schema')
            if previous.get('score_prior', 0.) != cfg.get('score_prior', 0.):
                raise ValueError('checkpoint score prior differs from the fixed study configuration')
            model.load_state_dict(checkpoint['model'])
            initialization = 'matching_checkpoint'
    parameters = sum(p.numel() for p in model.parameters())
    initial = {name:value.detach().clone() for name,value in model.state_dict().items()}
    return initial, parameters, initialization


def benchmark(args):
    source_cfg = load_configuration(args.config, args.performance_report)
    cfg = dict(source_cfg)
    cfg.setdefault('heads', 4)
    cfg.setdefault('torch_threads', 2)
    cfg.setdefault('phase_advantage_norm', True)
    cfg.setdefault('credit_assignment', 'primitive')
    cfg['universal_decks'] = True
    cfg['decks'] = training_decks(cfg)
    device = device_for(args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    settings = execution_settings(device, cfg)
    cfg.update({key:settings[key] for key in ('precision', 'rollout_device', 'fused_optimizer')})
    cfg['device'] = device
    if any(width % cfg['heads'] for _,width in ARCHITECTURES):
        raise ValueError('fixed head count must divide 96, 128 and 192')
    torch.set_num_threads(cfg['torch_threads'])
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    seed = args.seed if args.seed is not None else int(cfg.get('seed', 473819))
    env = _env(cfg, seed)
    schema = env.spec()
    del env
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if checkpoint.get('format_version') != 1:
            raise ValueError('unknown checkpoint format')
    report = dict(experiment='3.architecture', status='running', source_revision=_revision(),
                  source_config=source_cfg, performance_report=args.performance_report,
                  schema=schema, execution_settings=settings,
                  fixed_workload={key:cfg.get(key) for key in FIXED_FIELDS},
                  machine=dict(platform=platform.platform(), torch=str(torch.__version__),
                               gpu=torch.cuda.get_device_name() if device == 'cuda' else None),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  repeats=args.repeats, timed_updates=args.updates, warmup_updates=args.warmup_updates,
                  minimum_3_repeats_met=args.repeats >= 3, checkpoint=args.checkpoint,
                  learning_quality_measured=False, architecture_recommendation=None,
                  architectures=[dict(name=f'{layers}x{width}', config={**cfg, 'layers':layers, 'width':width},
                                      runs=[]) for layers,width in ARCHITECTURES], run_order=[],
                  limitations=[
                      'Throughput/memory study only: there is no trained-model strength or win-rate comparison.',
                      'All arms keep environment count, horizon, minibatch, candidate/preview budgets and execution path fixed.',
                      'Trial seeds are paired, but differently shaped models cannot share identical initial weights or action trajectories.',
                      'The short online pipeline underrepresents late-game large inventories; phase and Ante coverage remain in raw runs.',
                      'A supplied checkpoint initializes only its matching architecture; others are explicitly fresh, introducing a workload confound.',
                      'Timing/behavior/fault guards are reused unchanged from the audited E3 online pipeline.',
                  ])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    for repeat in range(args.repeats):
        trial_seed = seed+10000+repeat
        order = list(range(len(ARCHITECTURES)))
        random.Random(seed+20000+repeat).shuffle(order)
        for index in order:
            arm = report['architectures'][index]
            initial, parameters, initialization = _initial_state(schema, arm['config'], trial_seed, checkpoint)
            arm['parameters'] = parameters
            print(json.dumps(dict(stage='architecture_online', architecture=arm['name'],
                                  repeat=repeat+1, seed=trial_seed, initialization=initialization)), flush=True)
            report['run_order'].append(dict(architecture=arm['name'], repeat=repeat+1, seed=trial_seed))
            row = _online_record(schema, initial, arm['config'], device, trial_seed,
                                 args.updates, args.warmup_updates)
            row.update(repeat=repeat+1, initialization=initialization, parameters=parameters)
            arm['runs'].append(row)
            write_json(output, report)
    for arm in report['architectures']:
        timed = [row for row in arm['runs'] if 'applied_dps' in row]
        arm['passes_guard'] = all(row['passes_guard'] for row in arm['runs'])
        if timed:
            arm.update(applied_dps=_moments([row['applied_dps'] for row in timed]),
                       meaningful_dps=_moments([row['meaningful_dps'] for row in timed]),
                       peak_allocated_mib=max(row['cuda_peak_allocated_mib'] for row in timed))
    eligible = [arm for arm in report['architectures'] if arm['passes_guard']]
    report['fastest_observed'] = None
    if eligible:
        fastest = max(eligible, key=lambda arm:arm['applied_dps']['median'])
        report['fastest_observed'] = dict(architecture=fastest['name'], applied_dps=fastest['applied_dps'],
                                           parameters=fastest['parameters'],
                                           interpretation='highest measured online throughput only; no model-quality selection')
    report['status'] = 'complete'
    write_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config')
    source.add_argument('--performance-report')
    parser.add_argument('--output', default='runs/experiments/e3-architecture.json')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--checkpoint', help='Trusted weights; only a matching architecture uses them')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--updates', type=int, default=3)
    parser.add_argument('--warmup-updates', type=int, default=1)
    args = parser.parse_args(argv)
    if min(args.repeats, args.updates) < 1 or args.warmup_updates < 0:
        parser.error('positive repeats/updates required; warmup-updates may be zero')
    result = benchmark(args)
    print(json.dumps(dict(output=str(Path(args.output).resolve()), fastest_observed=result['fastest_observed'],
                          learning_quality_measured=False), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
