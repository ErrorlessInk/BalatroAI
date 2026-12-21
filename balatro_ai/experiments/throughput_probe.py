"""Short end-to-end PPO throughput probe for one machine (real collection + real updates).

Each variant trains a fresh model for a few updates in a throwaway run directory and reports
the median of the later updates: collection, optimization and end-to-end decisions per second.
It measures speed only; nothing here is a learning result.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    'n512': dict(),
    'n512-info': dict(exhaustive_preview=True, lookahead_samples=4),
    'n1024': dict(num_envs=1024),
    'n1024-gpu-rollout': dict(num_envs=1024, rollout_device='cuda', fused_optimizer=True),
    'n2048-gpu-rollout': dict(num_envs=2048, minibatch=4096, rollout_device='cuda', fused_optimizer=True),
    'n2048-info-gpu-rollout': dict(num_envs=2048, minibatch=4096, rollout_device='cuda', fused_optimizer=True,
                                   exhaustive_preview=True, lookahead_samples=4),
    'big-6x256-n1024-gpu': dict(num_envs=1024, rollout_device='cuda', fused_optimizer=True, width=256, layers=6),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', default='configs/selected-v5.json')
    parser.add_argument('--work', default='runs/throughput-probe')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS))
    parser.add_argument('--updates', type=int, default=8)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--output', default='runs/throughput-probe.json')
    args = parser.parse_args(argv)
    base = json.loads(Path(args.base_config).read_text(encoding='utf-8'))
    work = Path(args.work)
    results = {}
    for name in args.variants:
        run = work / name
        if run.exists():
            shutil.rmtree(run)
        run.mkdir(parents=True)
        cfg = dict(base, eval_every=0, curriculum=False, inspect_every=0, print_every=0, save_every=0,
                   free_moves=False, num_threads=args.threads, **VARIANTS[name])
        (run / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
        with (run / 'train.log').open('w', encoding='utf-8') as log:
            code = subprocess.call([sys.executable, '-u', '-m', 'balatro_ai.train', '--config', str(run / 'config.json'),
                                    '--run', str(run), '--updates', str(args.updates)],
                                   stdout=log, stderr=subprocess.STDOUT)
        if code != 0:
            results[name] = dict(error=(run / 'train.log').read_text(encoding='utf-8')[-600:])
            print(name, 'FAILED', results[name]['error'][-200:], flush=True)
            continue
        rows = [json.loads(line) for line in (run / 'metrics.jsonl').open(encoding='utf-8')][2:]
        med = lambda key: statistics.median(r[key] for r in rows)
        results[name] = dict(overrides=VARIANTS[name], decisions_per_update=cfg['num_envs'] * cfg['horizon'],
                             train_dps=med('train_dps'), collection_dps=med('collection_dps'),
                             collect_seconds=med('collect_seconds'), optimize_seconds=med('optimize_seconds'),
                             env_seconds=statistics.median(r['interval_stats']['env_seconds'] for r in rows),
                             policy_seconds=statistics.median(r['interval_stats']['policy_seconds'] for r in rows),
                             parameters=rows[-1]['model_parameters'])
        r = results[name]
        print(f"{name:26s} {r['train_dps']:7.0f} dps end-to-end | collect {r['collect_seconds']:.2f}s "
              f"(env {r['env_seconds']:.2f} + policy {r['policy_seconds']:.2f}) optimize {r['optimize_seconds']:.2f}s "
              f"| {r['decisions_per_update']} decisions/update | {r['parameters']} params", flush=True)
        shutil.rmtree(run, ignore_errors=True)
    Path(args.output).write_text(json.dumps(results, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
