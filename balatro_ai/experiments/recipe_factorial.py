"""Decision-matched 2^3 training-recipe factorial, forked from one frozen parent.

Factors (each arm changes only what its label names):
  free   offered support: engine default (free reorders allowed) vs mask_free_moves
  credit primitive per-step GAE vs the macro chain (rewards between run-level decisions
         summed into the earlier one, macro lambda 0.95)
  batch  16,384 decisions/update at lr 3e-4 vs 65,536 decisions/update at lr 1.5e-4

Every arm continues the same parent weights and optimizer state for the same number of
real decisions, then its final checkpoint is evaluated greedily on one shared set of
validation identities. With one run per cell a main effect averages four runs against
four; it is a screening design, not a replicated estimate of run-to-run variance.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

FACTORS = dict(free=('default', 'nofree'), credit=('primitive', 'macro'), batch=('b16k', 'b64k'))
ORDER = [('default', 'primitive', 'b16k'), ('nofree', 'primitive', 'b16k'), ('nofree', 'macro', 'b16k'),
         ('nofree', 'primitive', 'b64k'), ('nofree', 'macro', 'b64k'), ('default', 'macro', 'b16k'),
         ('default', 'primitive', 'b64k'), ('default', 'macro', 'b64k')]


def arm_config(parent_config, levels, decisions):
    free, credit, batch = levels
    cfg = dict(parent_config)
    cfg.update(eval_every=0, save_every=0, inspect_every=0, print_every=16, curriculum=False,
               mask_free_moves=free == 'nofree', credit_assignment=credit)
    if credit == 'macro':
        cfg['macro_gae_lambda'] = .95
    if batch == 'b64k':
        cfg.update(num_envs=1024, horizon=64, minibatch=4096, lr=1.5e-4)
    per_update = cfg['num_envs'] * cfg['horizon']
    updates = decisions // per_update
    if updates * per_update != decisions:
        raise ValueError('decision budget must be a whole number of updates in every arm')
    cfg['save_every'] = max(1, updates // 2)  # midpoint and final only
    return cfg, updates


def window_stats(run, last_decisions):
    """Sampled-training statistics over the final window of real decisions."""
    rows = []
    with (run / 'metrics.jsonl').open(encoding='utf-8') as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    end = rows[-1]
    start = next((r for r in rows if r['steps'] >= end['steps'] - last_decisions), rows[0])
    def total(row, field):
        return sum(d[field] for d in row['train']['by_stake'].values())
    episodes = total(end, 'episodes') - total(start, 'episodes')
    hist_end, hist_start = end['train']['ante_histogram'], start['train']['ante_histogram']
    ante = {k: hist_end.get(k, 0) - hist_start.get(k, 0) for k in hist_end}
    tail = rows[-max(1, len(rows) // 8):]
    def mean(path):
        values = []
        for r in tail:
            value = r
            for key in path:
                value = value.get(key, {}) if isinstance(value, dict) else {}
            if isinstance(value, (int, float)):
                values.append(value)
        return float(np.mean(values)) if values else None
    return dict(window_decisions=end['steps'] - start['steps'], episodes=episodes,
                wins=total(end, 'wins') - total(start, 'wins'),
                mean_terminal_ante=(total(end, 'ante_sum') - total(start, 'ante_sum')) / max(episodes, 1),
                reach5_share=sum(v for k, v in ante.items() if int(k) >= 5) / max(episodes, 1),
                reach7_share=sum(v for k, v in ante.items() if int(k) >= 7) / max(episodes, 1),
                train_dps=mean(('train_dps',)), meaningful_train_dps=mean(('meaningful_train_dps',)),
                kl=mean(('ppo', 'kl')), clip_fraction=mean(('ppo', 'clip_fraction')),
                entropy_hand=mean(('ppo', 'entropy_hand')), entropy_macro=mean(('ppo', 'entropy_macro')),
                value_loss=mean(('ppo', 'value_loss')), epochs=mean(('ppo', 'epochs')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--decisions', type=int, default=6291456)
    parser.add_argument('--episodes', type=int, default=64, help='validation identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--arms', type=int, default=len(ORDER), help='run only the first N arms of ORDER')
    parser.add_argument('--only', nargs='+', help='run exactly these arm names, in the given order')
    args = parser.parse_args(argv)
    plan = ORDER[:args.arms]
    if args.only:
        known = {'-'.join(levels): levels for levels in ORDER}
        plan = [known[name] for name in args.only]
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for
    from balatro_ai.experiments.macro_rules import paired, run_arm, summarize
    root = Path(args.run).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    parent_state = torch.load(args.parent, map_location='cpu', weights_only=False)
    parent_config = parent_state['config']
    manifest = (json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else
                dict(protocol='recipe-factorial-fork-v1', parent=str(args.parent),
                     parent_sha256=hashlib.sha256(Path(args.parent).read_bytes()).hexdigest(),
                     parent_update=parent_state['progress']['update'], parent_steps=parent_state['progress']['steps'],
                     decisions_per_arm=args.decisions, factors=FACTORS, arms={}, evaluation={},
                     identities=dict(split='validation', index_start=args.index_start, per_deck=args.episodes)))
    del parent_state
    identities = [dict(deck=deck, stake=1, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, 1, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    episodes = {}

    def evaluate(name, checkpoint):
        model, state = load_model_checkpoint(checkpoint, 'cuda')
        cfg = state['config']
        rows, decisions, seconds = run_arm(model, (), identities, device='cuda', threads=8,
                                           k=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                                           max_steps=int(cfg['max_steps']),
                                           mask_free_moves=bool(cfg.get('mask_free_moves', False)))
        with (root / f'{name}.episodes.jsonl').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        del model
        torch.cuda.empty_cache()
        return rows, dict(checkpoint=str(checkpoint), update=state['progress']['update'],
                          steps=state['progress']['steps'], seconds=seconds, **summarize(rows))

    def save():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')

    if 'parent' not in manifest['evaluation']:
        episodes['parent'], manifest['evaluation']['parent'] = evaluate('parent', args.parent)
        save()
        s = manifest['evaluation']['parent']
        print(f"parent: wins {s['wins']}/{s['episodes']} stage {s['mean_stage']:.2f} reach6 {s['reach6']:.3f}", flush=True)
    env = dict(os.environ)
    for levels in plan:
        name = '-'.join(levels)
        if manifest['arms'].get(name, {}).get('status') == 'completed':
            continue
        run = root / name
        if run.exists():
            raise FileExistsError(f'{run} exists without a completed record; inspect before rerunning')
        cfg, updates = arm_config(parent_config, levels, args.decisions)
        cfg['num_threads'] = args.threads
        run.mkdir()
        config_path = run / 'arm-config.json'
        config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
        manifest['arms'][name] = dict(levels=dict(zip(FACTORS, levels)), updates=updates, status='running',
                                      started=time.time())
        save()
        started = time.perf_counter()
        with (run / 'train.log').open('w', encoding='utf-8') as log:
            code = subprocess.call([sys.executable, '-u', '-m', 'balatro_ai.train', '--config', str(config_path),
                                    '--run', str(run), '--resume', str(args.parent), '--updates', str(updates)],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
        record = manifest['arms'][name]
        record.update(train_seconds=time.perf_counter() - started, exit_code=code)
        if code != 0:
            record['status'] = 'failed'
            save()
            raise RuntimeError(f'{name} training failed with exit code {code}; see {run / "train.log"}')
        latest = json.loads((run / 'latest.json').read_text(encoding='utf-8'))
        added = latest['steps'] - manifest['parent_steps']
        faults = {k: latest['stats'].get(k, 0) for k in ('refusals', 'rebuild_errors', 'overflows')}
        record.update(added_decisions=added, cumulative_faults=faults, training=window_stats(run, args.decisions // 4))
        if added != args.decisions:
            record['status'] = 'failed'
            save()
            raise RuntimeError(f'{name} added {added} decisions, expected {args.decisions}')
        episodes[name], manifest['evaluation'][name] = evaluate(name, run / 'checkpoints' / 'latest.pt')
        if 'parent' in episodes:
            manifest['evaluation'][name]['paired_vs_parent'] = paired(episodes['parent'], episodes[name])
        record['status'] = 'completed'
        save()
        s, t = manifest['evaluation'][name], record['training']
        print(f"{name:26s} eval wins {s['wins']:3d}/{s['episodes']} stage {s['mean_stage']:.2f} reach6 {s['reach6']:.3f} "
              f"reach8 {s['reach8']:.3f} | train window: ante {t['mean_terminal_ante']:.3f} wins {t['wins']}/{t['episodes']} "
              f"kl {t['kl']:.4f} dps {t['train_dps']:.0f} | {record['train_seconds']:.0f}s", flush=True)
    done = [n for n, r in manifest['arms'].items() if r['status'] == 'completed']
    if len(done) == len(ORDER):
        effects = {}
        for index, (factor, (low, high)) in enumerate(FACTORS.items()):
            effects[factor] = {}
            for metric in ('mean_stage', 'reach6', 'reach8', 'win_rate'):
                hi = [manifest['evaluation']['-'.join(l)][metric] for l in ORDER if l[index] == high]
                lo = [manifest['evaluation']['-'.join(l)][metric] for l in ORDER if l[index] == low]
                effects[factor][metric] = dict(high=high, low=low, effect=float(np.mean(hi) - np.mean(lo)),
                                               high_runs=hi, low_runs=lo)
            hi = [manifest['arms']['-'.join(l)]['training']['mean_terminal_ante'] for l in ORDER if l[index] == high]
            lo = [manifest['arms']['-'.join(l)]['training']['mean_terminal_ante'] for l in ORDER if l[index] == low]
            effects[factor]['train_terminal_ante'] = dict(effect=float(np.mean(hi) - np.mean(lo)), high_runs=hi, low_runs=lo)
        manifest['main_effects'] = effects
        manifest['status'] = 'completed'
        save()
        for factor, table in effects.items():
            print(f"main effect {factor}: stage {table['mean_stage']['effect']:+.3f}  reach6 {table['reach6']['effect']:+.4f}  "
                  f"train ante {table['train_terminal_ante']['effect']:+.3f}")


if __name__ == '__main__':
    main()
