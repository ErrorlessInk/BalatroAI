"""A frozen checkpoint on the standard 1,005 identities with some native options changed.

    python -m balatro_ai.experiments.frozen_options --checkpoint <ckpt> --output <rows.jsonl>
                                                    --options '{"auto_order": true}'

Answers "what does this switch do to a policy that never trained with it", before any
training is spent on it. ``--rules`` lays hand-written rules over the policy the same way
(``save`` with ``--rule-options '{"save_floor": 10}'``: never spend below ten dollars). The rows have the tracker's format, so compare them with
``compare_rows`` against the same checkpoint's rows in runs/mainline-track.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--options', default='{}', help='JSON native options that replace the trained ones')
    parser.add_argument('--episodes', type=int, default=67, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--stake', type=int, default=1)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rules', nargs='*', default=[], help='hand-written rules of macro_rules.choose laid over the policy')
    parser.add_argument('--rule-options', default='{}', help='JSON options of those rules, e.g. {"save_floor": 10}')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    from balatro_ai.experiments.macro_rules import run_arm, summarize
    identities = [dict(deck=deck, stake=args.stake, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, args.stake, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, args.stake, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    options = dict(native_options(cfg), **json.loads(args.options))
    rows, decisions, seconds = run_arm(
        model, tuple(args.rules), identities, device=args.device, threads=args.threads, k=int(cfg['candidates']),
        preview_budget=int(cfg['preview_budget']), max_steps=int(cfg['max_steps']), native_options=options,
        mask_free_moves=bool(cfg.get('mask_free_moves', False)), rule_options=json.loads(args.rule_options))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    s = summarize(rows)
    print(f"{json.dumps(options)} wins {s['wins']}/{s['episodes']} ({s['win_rate']:.1%}) stage {s['mean_stage']:.2f} "
          f"reach8 {s['reach8']:.3f} | {decisions} decisions in {seconds:.0f}s")


if __name__ == '__main__':
    main()
