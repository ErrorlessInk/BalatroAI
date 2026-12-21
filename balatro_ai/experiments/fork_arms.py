"""Decision-matched continuation arms forked from main-line checkpoints, with paired evaluation.

A plan is a JSON list of arms: ``{"name", "parent", "overrides"}``. Every arm resumes its
parent's weights, optimizer moments and RNG state, changes only the training-config keys
its overrides name, and trains for the same number of updates. Model shape, fixed priors
and the reward objective cannot change in a fork (the trainer refuses that), so an arm
that needs a different prior starts from its own surgery checkpoint of the same source.

Each final checkpoint is archived and evaluated greedily on one fixed set of validation
identities (67 per deck = 1,005 games by default); arms are compared pairwise on them.
One run per arm: a screening comparison, not an estimate of run-to-run variance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, help='JSON file with the list of arms')
    parser.add_argument('--run', required=True)
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--episodes', type=int, default=67)
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for
    from balatro_ai.experiments.macro_rules import paired, run_arm, summarize
    from balatro_ai.experiments.scratch_arms import curve
    plan = json.loads(Path(args.plan).read_text(encoding='utf-8'))
    if args.only:
        plan = [arm for name in args.only for arm in plan if arm['name'] == name]
    root = Path(args.run).resolve()
    (root / 'archive').mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    manifest = (json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else
                dict(protocol='fork-arms-v2', updates_per_arm=args.updates, arms={}, evaluation={}, pairs={},
                     identities=dict(split='validation', index_start=args.index_start, per_deck=args.episodes)))
    identities = [dict(deck=deck, stake=1, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, 1, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]

    def save():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')

    def load_rows(label):
        path = root / f'{label}.episodes.jsonl'
        return [json.loads(line) for line in path.open(encoding='utf-8')] if path.exists() else None

    def evaluate(label, checkpoint, config_override=None):
        model, state = load_model_checkpoint(checkpoint, 'cuda')
        cfg = dict(state['config'], **(config_override or {}))
        rows, decisions, seconds = run_arm(model, (), identities, device='cuda', threads=8,
                                           k=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                                           max_steps=int(cfg['max_steps']), native_options=native_options(cfg),
                                           mask_free_moves=bool(cfg.get('mask_free_moves', False)))
        del model
        torch.cuda.empty_cache()
        with (root / f'{label}.episodes.jsonl').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        return rows, dict(checkpoint=str(checkpoint), update=state['progress']['update'],
                          steps=state['progress']['steps'], seconds=seconds, decisions=decisions,
                          native_options=native_options(cfg), **summarize(rows))

    def line(label, s):
        return (f"{label:26s} wins {s['wins']:3d}/{s['episodes']} ({100 * s['win_rate']:.2f}%) stage {s['mean_stage']:.2f} "
                f"reach4 {s['reach4']:.3f} reach6 {s['reach6']:.3f} reach8 {s['reach8']:.3f}")

    episodes = {}
    for arm in plan:
        name, parent, overrides = arm['name'], Path(arm['parent']), arm.get('overrides', {})
        updates = int(arm.get('updates', args.updates))   # arms with a larger batch need fewer updates
        parent_label = 'parent-' + parent.stem
        if parent_label not in manifest['evaluation']:
            # A parent is scored as its arm will see the world (the arm's native options).
            episodes[parent_label], manifest['evaluation'][parent_label] = evaluate(parent_label, parent, overrides)
            manifest['evaluation'][parent_label]['scored_with_overrides_of'] = name
            save()
            print(line(parent_label, manifest['evaluation'][parent_label]), flush=True)
        if manifest['arms'].get(name, {}).get('status') == 'completed':
            episodes[name] = load_rows(name)
            continue
        run = root / name
        if run.exists():
            raise FileExistsError(f'{run} exists without a completed record; inspect before rerunning')
        parent_state = torch.load(parent, map_location='cpu', weights_only=False)
        cfg = dict(parent_state['config'], eval_every=0, curriculum=False, inspect_every=0, print_every=16,
                   save_every=64, num_threads=args.threads, **overrides)
        parent_steps = parent_state['progress']['steps']
        del parent_state
        run.mkdir()
        config_path = run / 'arm-config.json'
        config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
        manifest['arms'][name] = dict(parent=str(parent), overrides=overrides, status='running', updates=updates,
                                      parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                                      started=time.time())
        save()
        started = time.perf_counter()
        with (run / 'train.log').open('w', encoding='utf-8') as log:
            code = subprocess.call([sys.executable, '-u', '-m', 'balatro_ai.train', '--config', str(config_path),
                                    '--run', str(run), '--resume', str(parent), '--updates', str(updates)],
                                   stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
        record = manifest['arms'][name]
        record.update(seconds=time.perf_counter() - started, exit_code=code)
        if code != 0:
            record['status'] = 'failed'
            save()
            raise RuntimeError(f'{name} failed with exit code {code}; see {run / "train.log"}')
        latest = json.loads((run / 'latest.json').read_text(encoding='utf-8'))
        checkpoint = run / 'checkpoints' / 'latest.pt'
        archived = root / 'archive' / f"{name}@{latest['update']}.pt"
        shutil.copyfile(checkpoint, archived)
        record.update(update=latest['update'], steps=latest['steps'], added_decisions=latest['steps'] - parent_steps,
                      faults={k: latest['stats'].get(k, 0) for k in ('refusals', 'rebuild_errors', 'overflows')},
                      practice=latest['train'].get('practice'), curve=curve(run, points=4),
                      archived=str(archived), archived_sha256=hashlib.sha256(archived.read_bytes()).hexdigest())
        episodes[name], manifest['evaluation'][name] = evaluate(name, checkpoint)
        record['status'] = 'completed'
        save()
        last = record['curve'][-1]
        print(line(name, manifest['evaluation'][name]) +
              f" | train: ante {last['mean_terminal_ante']:.2f} wins {last['wins']}/{last['episodes']} "
              f"kl {last['kl']:.4f} dps {last['train_dps']:.0f} collect {last['collect_seconds']:.1f}s "
              f"opt {last['optimize_seconds']:.1f}s | {record['seconds']:.0f}s", flush=True)
        for other, rows in episodes.items():
            if other == name or not rows:
                continue
            p = paired(rows, episodes[name])
            manifest['pairs'][f'{name} vs {other}'] = p
            print(f"    vs {other}: stage {p['stage_delta']:+.3f} [{p['stage_ci'][0]:+.3f},{p['stage_ci'][1]:+.3f}] "
                  f"wins +{p['wins_gained']}/-{p['wins_lost']} p={p['mcnemar_p']:.4f}", flush=True)
        save()


if __name__ == '__main__':
    main()
