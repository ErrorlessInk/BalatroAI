"""The project's standard evaluation: fixed identities, greedy, paired.

Scores any number of checkpoints on the same validation identities (67 per deck = 1,005
games by default) with argmax actions and no search, on one machine, and reports every
checkpoint against the first one with a paired bootstrap on the furthest cleared stage and
an exact McNemar test on wins. Each checkpoint is played with the native options stored
in its own training config, i.e. as it was trained.

Sampled training curves are only a reference; this is the number a decision should rest on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', required=True, help='label=path, the first is the reference')
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=67, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--split', default='validation', choices=['validation', 'test'])
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for
    from balatro_ai.experiments.macro_rules import paired, run_arm, summarize
    identities = [dict(deck=deck, stake=1, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for(args.split, deck, 1, args.index_start + i),
                       public_seed=public_seed_for(args.split, deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(protocol='fixed-identity-greedy-paired-v1', split=args.split, index_start=args.index_start,
                  identities=len(identities), device=args.device,
                  gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None, checkpoints={}, pairs={})
    rows = {}
    reference = None
    for item in args.checkpoints:
        label, path = item.split('=', 1)
        model, state = load_model_checkpoint(path, args.device)
        cfg = state['config']
        rows[label], decisions, seconds = run_arm(
            model, (), identities, device=args.device, threads=args.threads, k=int(cfg['candidates']),
            preview_budget=int(cfg['preview_budget']), max_steps=int(cfg['max_steps']),
            native_options=native_options(cfg), mask_free_moves=bool(cfg.get('mask_free_moves', False)))
        del model
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        summary = summarize(rows[label])
        result['checkpoints'][label] = dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                            update=state['progress']['update'], steps=state['progress']['steps'],
                                            native_options=native_options(cfg), decisions=decisions, seconds=seconds,
                                            **summary)
        with output.with_name(output.stem + f'.{label}.episodes.jsonl').open('w', encoding='utf-8') as f:
            for row in rows[label]:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"{label:22s} @{state['progress']['steps'] / 1e6:6.2f}M  wins {summary['wins']:3d}/{summary['episodes']} "
              f"({100 * summary['win_rate']:.2f}% [{100 * summary['ci_low']:.2f},{100 * summary['ci_high']:.2f}])  "
              f"stage {summary['mean_stage']:.2f}  reach4 {summary['reach4']:.3f} reach6 {summary['reach6']:.3f} "
              f"reach8 {summary['reach8']:.3f}  steps/game {summary['mean_steps']:.0f}", flush=True)
        if reference is None:
            reference = label
        else:
            p = paired(rows[reference], rows[label])
            result['pairs'][f'{label} vs {reference}'] = p
            print(f"    vs {reference}: stage {p['stage_delta']:+.3f} [{p['stage_ci'][0]:+.3f},{p['stage_ci'][1]:+.3f}]  "
                  f"win rate {100 * p['win_delta']:+.2f}pp [{100 * p['win_ci'][0]:+.2f},{100 * p['win_ci'][1]:+.2f}]  "
                  f"wins +{p['wins_gained']}/-{p['wins_lost']} p={p['mcnemar_p']:.4f}", flush=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    return result


if __name__ == '__main__':
    main()
