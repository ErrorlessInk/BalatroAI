"""How a checkpoint trained on some stakes plays every stake (fixed identities, greedy).

The stake reaches the policy through one embedding row per stake. A checkpoint that never
trained on a stake has a random row for it, so two variants are reported: the checkpoint
as trained, and the same checkpoint with every untrained row replaced by a copy of the
row of the highest trained stake. The second is the starting point a stake curriculum
would use: at launch the policy then plays a new stake exactly as it plays the old one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=20, help='identities per deck and stake')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--stakes', nargs='+', type=int, default=list(range(1, 9)))
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for
    from balatro_ai.experiments.macro_rules import run_arm, summarize
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    trained = sorted(int(s) for s in state['progress'].get('stakes', cfg.get('stakes', [1])))
    result = dict(checkpoint=str(args.checkpoint), update=state['progress']['update'], steps=state['progress']['steps'],
                  trained_stakes=trained, per_deck=args.episodes, index_start=args.index_start, variants={})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for variant in ('as-trained', 'copied-stake-row'):
        if variant == 'copied-stake-row':
            with torch.no_grad():
                for stake in range(1, 9):
                    if stake not in trained:
                        model.stake.weight[stake] = model.stake.weight[max(trained)]
        result['variants'][variant] = {}
        for stake in args.stakes:
            if variant == 'copied-stake-row' and stake in trained:
                result['variants'][variant][str(stake)] = result['variants']['as-trained'][str(stake)]
                continue
            identities = [dict(deck=deck, stake=stake, index=args.index_start + i,
                               index_key=f'{deck}/{stake}/{args.index_start + i}',
                               seed=seed_for('validation', deck, stake, args.index_start + i),
                               public_seed=public_seed_for('validation', deck, stake, args.index_start + i))
                          for deck in DECKS for i in range(args.episodes)]
            rows, _, seconds = run_arm(model, (), identities, device=args.device, threads=args.threads,
                                       k=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                                       max_steps=int(cfg['max_steps']), native_options=native_options(cfg),
                                       mask_free_moves=bool(cfg.get('mask_free_moves', False)))
            s = summarize(rows)
            result['variants'][variant][str(stake)] = dict(
                wins=s['wins'], episodes=s['episodes'], win_rate=s['win_rate'], ci=[s['ci_low'], s['ci_high']],
                mean_stage=s['mean_stage'], reach4=s['reach4'], reach6=s['reach6'], reach8=s['reach8'], seconds=seconds)
            print(f"{variant:17s} stake {stake}: wins {s['wins']:3d}/{s['episodes']} ({100 * s['win_rate']:.1f}%)  "
                  f"stage {s['mean_stage']:.2f}  reach6 {s['reach6']:.3f} reach8 {s['reach8']:.3f}", flush=True)
            output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    return result


if __name__ == '__main__':
    main()
