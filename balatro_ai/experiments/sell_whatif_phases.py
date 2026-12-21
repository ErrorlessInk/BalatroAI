"""Which phases' sale consequences does a frozen policy depend on?

    python -m balatro_ai.experiments.sell_whatif_phases --checkpoint <ckpt> --output <dir>
                                                        [--drop "0" "2" "4" "1" "0 2 4" "0 1 2 4"]

For each set of phases (0 blind select, 1 hand, 2 round end, 3 shop, 4 pack) the frozen
checkpoint plays the standard 1,005 identities greedily while the consequence columns of
every offered joker sale are blanked in those phases, before the policy sees them. That is
what the native switch ``sell_what_if_shop_only`` does for phases 0, 1, 2 and 4, except that
here the arithmetic is still run (the budget of what-ifs per state is spent as before), so
this is a screen of what the policy relies on, not a speed measurement. With
``--mode remove`` the sales themselves are taken off the offer in those phases instead: that
separates "the numbers carry information" from "a sale without numbers looks free".
Rows have the tracker's format; compare them with ``compare_rows``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SELL_JOKER = 9


def blank_sales(packet, phases):
    """A copy of the packet with columns 40..44 zeroed on joker sales in the given phases."""
    candidates = packet['candidates'].copy()
    rows = np.isin(packet['meta'][:, 0].astype(int), list(phases))[:, None] & (candidates[:, :, 0] == SELL_JOKER)
    candidates[rows, 40:45] = 0.
    return dict(packet, candidates=candidates)


def remove_sales(packet, phases):
    """A copy of the packet in which joker sales are not on offer in the given phases.

    A state whose only legal actions are such sales keeps them.
    """
    legal = packet['mask'].astype(bool)
    sales = np.isin(packet['meta'][:, 0].astype(int), list(phases))[:, None] & (packet['candidates'][:, :, 0] == SELL_JOKER)
    kept = legal & ~sales
    kept = np.where(kept.any(1, keepdims=True), kept, legal)
    return dict(packet, mask=kept.astype(np.uint8))


def blanking_env(base, phases, change=blank_sales):
    """``base`` is the unwrapped environment class: wrappers for different sets never stack."""
    class Blanked(base):
        def reset_fixed(self, *args, **kwargs):
            return change(super().reset_fixed(*args, **kwargs), phases)

        def step(self, actions):
            return change(super().step(actions), phases)
    return Blanked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True, help='folder for the episode rows')
    parser.add_argument('--drop', nargs='+', default=['0', '2', '4', '1', '0 2 4', '0 1 2 4'],
                        help='each item is one set of phases, space separated')
    parser.add_argument('--mode', choices=['blank', 'remove'], default='blank',
                        help='blank the consequence columns of the sales, or take the sales off the offer')
    parser.add_argument('--episodes', type=int, default=67)
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    import balatro_ai.env as env_module
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    from balatro_ai.experiments.macro_rules import run_arm, summarize
    identities = [dict(deck=deck, stake=1, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, 1, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    original = env_module.NativeEnv
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    try:
        for item in args.drop:
            phases = sorted(int(p) for p in item.split())
            # run_arm imports the class by name
            env_module.NativeEnv = blanking_env(original, phases, blank_sales if args.mode == 'blank' else remove_sales)
            rows, decisions, seconds = run_arm(
                model, (), identities, device=args.device, threads=args.threads, k=int(cfg['candidates']),
                preview_budget=int(cfg['preview_budget']), max_steps=int(cfg['max_steps']),
                native_options=native_options(cfg), mask_free_moves=bool(cfg.get('mask_free_moves', False)))
            name = ('drop-' if args.mode == 'blank' else 'remove-') + '-'.join(map(str, phases))
            (out / f'{name}.episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            s = summarize(rows)
            print(f"{name}: wins {s['wins']}/{s['episodes']} ({s['win_rate']:.1%}) stage {s['mean_stage']:.2f} "
                  f"| {decisions} decisions in {seconds:.0f}s", flush=True)
    finally:
        env_module.NativeEnv = original


if __name__ == '__main__':
    main()
