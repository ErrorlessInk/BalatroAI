"""How much switching the discard what-ifs on moves a trained policy at the start of a fork.

    python -m balatro_ai.experiments.discard_start --checkpoint ck.pt [--samples 2] [--steps 60] [--lanes 64]

With ``discard_samples`` on, the native module fills a discard row's consequence columns 40-44
(the same columns the build what-ifs fill, read by trained weights) and its flag, column 47. This
plays ``--lanes`` gold games greedily with the what-ifs on and, at every hand decision, scores the
frame twice: as shown, and with the discard rows' columns 40-47 set to zero (what the policy saw
before). Printed: the share of hand decisions where the greedy move changes, the mean total
variation between the two move distributions, and how often a discard is chosen in each.

12-01, u5456: 27.6% of hand decisions change (total variation 0.20; discards 46% -> 54%), so a
fork that switches the option on would start from a shaken policy. After ``surgery
--split-discard-whatifs`` (the discard what-ifs get their own zero-initialised reader) both are
exactly 0 on 5,092 hand decisions, 3,486 of them with discard what-ifs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

DISCARD = 1


def main(argv=None):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    from balatro_ai.performance import policy_forward

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--steps', type=int, default=60)
    parser.add_argument('--lanes', type=int, default=64)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    model.eval()
    cfg = state['config']
    env = NativeEnv(num_envs=args.lanes, num_threads=args.threads, seed=880311, stakes=[8], decks=list(cfg['decks']),
                    max_steps=1500, candidates=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                    **dict(native_options(cfg), discard_samples=args.samples))
    packet = env.reset()
    hands = changed = discard_on = discard_off = filled = 0
    tv = 0.
    for _ in range(args.steps):
        obs = to_tensors(packet, args.device)
        cand = obs['candidates']
        rows = cand[:, :, 0].long() == DISCARD
        blank = cand.clone()
        blank[:, :, 40:48] = torch.where(rows[..., None], torch.zeros_like(blank[:, :, 40:48]), blank[:, :, 40:48])
        with torch.inference_mode():
            on = policy_forward(model, legacy_inputs(model, obs))[0].float()
            off = policy_forward(model, legacy_inputs(model, dict(obs, candidates=blank)))[0].float()
        hand = (obs['meta'][:, 0] == 1) & (rows & obs['mask']).any(1)
        a_on, a_off = on.argmax(-1), off.argmax(-1)
        hands += int(hand.sum())
        changed += int((hand & (a_on != a_off)).sum())
        tv += float((0.5 * (on.softmax(-1) - off.softmax(-1)).abs().sum(-1))[hand].sum())
        discard_on += int((hand & rows.gather(1, a_on[:, None]).squeeze(1)).sum())
        discard_off += int((hand & rows.gather(1, a_off[:, None]).squeeze(1)).sum())
        filled += int((hand[:, None] & rows & (cand[:, :, 47] > 0)).any(1).sum())
        packet = env.step(a_on.cpu().tolist())
    out = dict(hand_decisions=hands, with_discard_what_ifs=filled, greedy_changed=changed / max(hands, 1),
               mean_total_variation=tv / max(hands, 1), discard_share_on=discard_on / max(hands, 1),
               discard_share_off=discard_off / max(hands, 1))
    print(json.dumps(out))
    return out


if __name__ == '__main__':
    main()
