"""From-scratch, decision-matched training arms on one native build, with paired evaluation.

Each arm starts from the same seed (identical initial weights when the model shape is the
same) and differs only by the overrides its label names. Arms run one after another; each
final checkpoint is evaluated greedily on one shared set of validation identities, and
the sampled training statistics give a learning curve per arm. One run per arm: a
screening comparison, not an estimate of run-to-run variance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ARMS = {
    # Schema-7 native table without any new information: the control for the two below.
    's0-nofree': dict(free_moves=False),
    # Every offered play scored by the engine, plus what-if strength for run-level actions.
    's1-info': dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4),
    # The same information with a fixed prior on the measured what-if gain.
    's2-info-prior': dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4, whatif_prior=3.),
    # Variants for later screens.
    's3-info-prior-macro': dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4, whatif_prior=3.,
                                credit_assignment='macro', macro_gae_lambda=.95),
    's4-lookahead-only': dict(free_moves=False, lookahead_samples=4, whatif_prior=3.),
    # AlphaDefect-style candidate scorer: an MLP over [candidate, referenced entities, state].
    's5-info-prior-mlp': dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4, whatif_prior=3.,
                              candidate_scorer='mlp'),
    # Growth screens: one change each relative to s0-nofree.
    # Run-level entropy weight 0.05 from the first update (AlphaDefect: 0.01 in combat, 0.05 outside),
    # because an option that has already collapsed to near zero is not revived by entropy later.
    's7-nofree-entm': dict(free_moves=False, entropy_coef_macro=.05),
    # No selling of a consumable that can be used now, no buying into a slot when buy-and-use is offered.
    's8-nofree-mustuse': dict(free_moves=False, must_use=True),
    # Run-level decisions get their own advantage chain (rewards between them summed, lambda 0.95).
    's9-nofree-macro': dict(free_moves=False, credit_assignment='macro', macro_gae_lambda=.95),
}


def curve(run, points=8):
    """Sampled-training progress in equal slices of real decisions."""
    rows = []
    with (run / 'metrics.jsonl').open(encoding='utf-8') as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    def total(row, field):
        return sum(d[field] for d in row['train']['by_stake'].values())
    out = []
    edges = np.linspace(0, len(rows) - 1, points + 1).round().astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        start, end = rows[a], rows[b]
        episodes = total(end, 'episodes') - total(start, 'episodes')
        hist = {k: end['train']['ante_histogram'].get(k, 0) - start['train']['ante_histogram'].get(k, 0)
                for k in end['train']['ante_histogram']}
        tail = rows[a:b + 1]
        def mean(*path):
            values = []
            for r in tail:
                value = r
                for key in path:
                    value = value.get(key) if isinstance(value, dict) else None
                if isinstance(value, (int, float)):
                    values.append(value)
            return float(np.mean(values)) if values else None
        out.append(dict(steps=end['steps'], episodes=episodes, wins=total(end, 'wins') - total(start, 'wins'),
                        mean_terminal_ante=(total(end, 'ante_sum') - total(start, 'ante_sum')) / max(episodes, 1),
                        reach5=sum(v for k, v in hist.items() if int(k) >= 5) / max(episodes, 1),
                        reach7=sum(v for k, v in hist.items() if int(k) >= 7) / max(episodes, 1),
                        train_dps=mean('train_dps'), collection_dps=mean('collection_dps'), env_dps=mean('env_dps'),
                        collect_seconds=mean('collect_seconds'), optimize_seconds=mean('optimize_seconds'),
                        kl=mean('ppo', 'kl'), entropy_hand=mean('ppo', 'entropy_hand'),
                        entropy_macro=mean('ppo', 'entropy_macro'), value_loss=mean('ppo', 'value_loss')))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', default='configs/selected-v5.json')
    parser.add_argument('--run', required=True)
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--arms', nargs='+', default=['s0-nofree', 's1-info', 's2-info-prior'])
    parser.add_argument('--episodes', type=int, default=64, help='validation identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=14)
    parser.add_argument('--resume', action='store_true', help='continue existing arm runs by --updates more')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for
    from balatro_ai.experiments.macro_rules import paired, run_arm, summarize
    root = Path(args.run).resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = json.loads(Path(args.base_config).read_text(encoding='utf-8'))
    manifest_path = root / 'manifest.json'
    manifest = (json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else
                dict(protocol='scratch-arms-v1', base_config=args.base_config, arms={}, evaluation={},
                     identities=dict(split='validation', index_start=args.index_start, per_deck=args.episodes)))
    identities = [dict(deck=deck, stake=1, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, 1, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]

    def save():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')

    episodes = {}
    for name in args.arms:
        run = root / name
        record = manifest['arms'].get(name)
        if record and record.get('status') == 'completed' and not args.resume:
            continue
        cfg = dict(base, eval_every=0, curriculum=False, inspect_every=0, print_every=16, save_every=64,
                   num_threads=args.threads, **ARMS[name])
        command = [sys.executable, '-u', '-m', 'balatro_ai.train', '--run', str(run), '--updates', str(args.updates)]
        if run.exists():
            if not args.resume:
                raise FileExistsError(f'{run} exists; pass --resume to continue it or inspect it first')
            cfg = json.loads((run / 'arm-config.json').read_text(encoding='utf-8'))
            command += ['--resume', 'auto']
        else:
            run.mkdir()
            (run / 'arm-config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
        command += ['--config', str(run / 'arm-config.json')]
        manifest['arms'][name] = dict(overrides=ARMS[name], status='running', started=time.time(),
                                      segments=(record or {}).get('segments', []))
        save()
        started = time.perf_counter()
        with (run / 'train.log').open('a', encoding='utf-8') as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
        record = manifest['arms'][name]
        record['segments'].append(dict(updates=args.updates, seconds=time.perf_counter() - started, exit_code=code))
        if code != 0:
            record['status'] = 'failed'
            save()
            raise RuntimeError(f'{name} training failed with exit code {code}; see {run / "train.log"}')
        latest = json.loads((run / 'latest.json').read_text(encoding='utf-8'))
        record.update(update=latest['update'], steps=latest['steps'],
                      faults={k: latest['stats'].get(k, 0) for k in ('refusals', 'rebuild_errors', 'overflows')},
                      train_wins=latest['train']['wins'], train_episodes=latest['train']['episodes'],
                      model_parameters=latest.get('model_parameters'), curve=curve(run))
        checkpoint = run / 'checkpoints' / 'latest.pt'
        (root / 'archive').mkdir(exist_ok=True)
        archived = root / 'archive' / f"{name}@{latest['update']}.pt"
        if not archived.exists():
            import shutil
            shutil.copyfile(checkpoint, archived)
        model, state = load_model_checkpoint(checkpoint, 'cuda')
        rows, decisions, seconds = run_arm(model, (), identities, device='cuda', threads=8,
                                           k=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                                           max_steps=int(cfg['max_steps']), native_options=native_options(cfg))
        del model
        torch.cuda.empty_cache()
        label = f"{name}@{latest['update']}"
        with (root / f'{label}.episodes.jsonl').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        episodes[name] = rows
        manifest['evaluation'][label] = dict(arm=name, checkpoint=str(checkpoint),
                                             checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                             update=latest['update'], steps=latest['steps'], seconds=seconds,
                                             **summarize(rows))
        reference = args.arms[0]
        if name != reference and reference in episodes:
            manifest['evaluation'][label]['paired_vs_' + reference] = paired(episodes[reference], rows)
        record['status'] = 'completed'
        save()
        s, last = manifest['evaluation'][label], record['curve'][-1]
        print(f"{label:28s} eval wins {s['wins']:3d}/{s['episodes']} stage {s['mean_stage']:.2f} reach4 {s['reach4']:.3f} "
              f"reach6 {s['reach6']:.3f} reach8 {s['reach8']:.3f} | last train slice: ante {last['mean_terminal_ante']:.2f} "
              f"reach5 {last['reach5']:.3f} wins {last['wins']}/{last['episodes']} dps {last['train_dps']:.0f} | "
              f"{record['segments'][-1]['seconds']:.0f}s", flush=True)
        if 'paired_vs_' + reference in s:
            p = s['paired_vs_' + reference]
            print(f"    vs {reference}: stage {p['stage_delta']:+.3f} [{p['stage_ci'][0]:+.3f},{p['stage_ci'][1]:+.3f}] "
                  f"wins +{p['wins_gained']}/-{p['wins_lost']} p={p['mcnemar_p']:.4f}", flush=True)


if __name__ == '__main__':
    main()
