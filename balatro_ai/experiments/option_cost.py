"""What a cheaper native option costs a trained policy: moves changed on the same states, and
games won or lost on the same games.

    python -m balatro_ai.experiments.option_cost --checkpoint ck.pt --options '{"lookahead_samples": 1}' \
        --output runs/option-cost/la1 [--episodes 80] [--lanes 256 --steps 200]

1. Same states: two environments with the same games step in lockstep, the moves chosen by the
   policy on the checkpoint's own options; on each frame the policy is also asked on the other
   options' frame. Counted: decisions whose observation differs, and those whose greedy move
   differs (same candidate rows: options that only change what candidates show).
2. Same games: ``--episodes`` validation games per deck (from index 60000, never the test split)
   played greedily with each setting, compared game by game (``search_eval.paired``).
The policy was trained on its own options, so this is the cost of switching a trained model; a
model trained on the cheaper options may adapt to them.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch


def lockstep(model, cfg, options, lanes, steps, threads, device):
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    from balatro_ai.performance import policy_forward

    ids = [(DECKS[i % len(DECKS)], 65000 + i) for i in range(lanes)]
    envs = []
    for opts in (native_options(cfg), dict(native_options(cfg), **options)):
        env = NativeEnv(num_envs=lanes, num_threads=threads, seed=880318, stakes=[8], decks=list(DECKS), max_steps=1500,
                        candidates=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']), **opts)
        packet = env.reset_fixed([seed_for('validation', d, 8, i) for d, i in ids], [8] * lanes, [d for d, _ in ids],
                                 public_seeds=[public_seed_for('validation', d, 8, i) for d, i in ids])
        envs.append([env, packet])
    differ = changed = decisions = 0
    for _ in range(steps):
        a_packet, b_packet = envs[0][1], envs[1][1]
        if not np.array_equal(a_packet['mask'], b_packet['mask']) or not np.array_equal(
                a_packet['candidates'][:, :, :7], b_packet['candidates'][:, :, :7]):
            # The option changes which moves are offered: the same move index is another move,
            # so the games would part; only the paired games measure it.
            return dict(comparable=False, decisions_before_parting=decisions)
        with torch.inference_mode():
            a = policy_forward(model, legacy_inputs(model, to_tensors(a_packet, device)), cfg.get('precision', 'fp32'))[0]
            b = policy_forward(model, legacy_inputs(model, to_tensors(b_packet, device)), cfg.get('precision', 'fp32'))[0]
        ga, gb = a.argmax(-1).cpu().numpy(), b.argmax(-1).cpu().numpy()
        real = a_packet['mask'].sum(1) > 1
        obs_differ = np.zeros(lanes, bool)
        for key in ('global', 'candidates'):
            obs_differ |= (a_packet[key] != b_packet[key]).reshape(lanes, -1).any(1)
        decisions += int(real.sum())
        differ += int((real & obs_differ).sum())
        changed += int((real & (ga != gb)).sum())
        for slot, packet_actions in ((0, ga), (1, ga)):
            envs[slot][1] = envs[slot][0].step(packet_actions.tolist())
    return dict(decisions=decisions, observation_differs=differ / max(decisions, 1), greedy_changed=changed / max(decisions, 1))


def main(argv=None):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.experiments.search_eval import identities, paired, play, summary

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--options', required=True, help='JSON native options to try')
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=80, help='games per deck (0: only the lockstep part)')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--lanes', type=int, default=256)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    if args.index_start + args.episodes > 70000:
        parser.error('validation identities only: the test split starts at 70000')
    options = json.loads(args.options)
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    model.eval()
    cfg = state['config']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint=args.checkpoint, options=options)
    report['same_states'] = lockstep(model, cfg, options, args.lanes, args.steps, args.threads, args.device)
    print(json.dumps(report['same_states']), flush=True)
    if args.episodes:
        games = identities(8, args.episodes, args.index_start, list(DECKS))
        base, _ = play(model, state, games, device=args.device, threads=args.threads, precision=cfg.get('precision', 'fp32'))
        other_state = copy.copy(state)
        other_state['config'] = dict(cfg, **options)
        other, _ = play(model, other_state, games, device=args.device, threads=args.threads,
                        precision=cfg.get('precision', 'fp32'))
        for name, rows in (('base', base), ('option', other)):
            (out / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        report.update(base=summary(base), option=summary(other), option_vs_base=paired(base, other))
        print(json.dumps({k: report[k] for k in ('base', 'option', 'option_vs_base')}), flush=True)
    (out / 'summary.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
