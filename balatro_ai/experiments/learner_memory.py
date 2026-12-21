"""The learner's GPU memory and time, with and without recomputed activations, on real frames.

    python -m balatro_ai.experiments.learner_memory --checkpoint ck.pt [--lanes 2048] [--steps 4]

Plays ``--lanes`` gold games ``--steps`` moves with the checkpoint's policy (sampled), then runs the
same PPO update (``ppo.optimize`` with the checkpoint's own learner settings) three times from the
same weights and a fresh optimizer: plain, plain again, and with ``recompute_activations``. Printed
per run: the GPU memory PyTorch allocated at its peak, the update's seconds, and whether its
trained weights equal the first run's bit for bit (the second plain run says whether the update
repeats exactly at all on this GPU).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import warnings

import numpy as np
import torch


def main(argv=None):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import OBS_KEYS, to_tensors
    from balatro_ai.performance import make_optimizer, policy_forward
    from balatro_ai.ppo import optimize

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--lanes', type=int, default=2048)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=30, help='moves played before the frames are kept')
    parser.add_argument('--threads', type=int, default=12)
    args = parser.parse_args(argv)
    device = 'cuda'
    model, state = load_model_checkpoint(args.checkpoint, device)
    cfg = dict(state['config'], rollout_device='cpu')
    env = NativeEnv(num_envs=args.lanes, num_threads=args.threads, seed=880313, stakes=[8], decks=list(cfg['decks']),
                    max_steps=1500, candidates=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                    **native_options(cfg))
    packet = env.reset()
    frames, actions, logps = [], [], []
    torch.manual_seed(7)
    for step in range(args.warmup + args.steps):
        obs = to_tensors(packet, device, compact=False)
        with torch.inference_mode():
            logits = policy_forward(model, legacy_inputs(model, obs), cfg.get('precision', 'fp32'))[0].float()
        a = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
        if step >= args.warmup:
            frames.append({k: packet[k].copy() for k in OBS_KEYS if k in packet})
            actions.append(a.cpu())
            logps.append(logits.log_softmax(-1).gather(1, a[:, None]).squeeze(1).cpu())
        packet = env.step(a.cpu().tolist())
    obs = {k: torch.as_tensor(np.concatenate([f[k] for f in frames]),
                              dtype=torch.bool if k == 'mask' else torch.float32) for k in frames[0]}
    obs = legacy_inputs(model, obs)
    n = len(obs['mask'])
    actions, old = torch.cat(actions), torch.cat(logps)
    gen = torch.Generator().manual_seed(11)
    adv, ret = torch.randn(n, generator=gen), torch.randn(n, generator=gen) * 0.5 - 0.5
    outcomes = torch.full((n,), float('nan'))
    start = copy.deepcopy(model.state_dict())
    rows, first = [], None
    for name, recompute in (('plain', False), ('plain again', False), ('recompute', True)):
        model.load_state_dict(start)
        model.train()
        run_cfg = dict(cfg, recompute_activations=recompute)
        optimizer = make_optimizer(model, run_cfg)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(5)
        began = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            optimize(model, optimizer, obs, actions, old, adv, ret, outcomes, run_cfg)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if first is None:
            first = weights
        same = all(torch.equal(first[k], weights[k]) for k in first)
        worst = max(float((first[k].float() - weights[k].float()).abs().max()) for k in first)
        rows.append(dict(run=name, peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                         reserved_gb=torch.cuda.max_memory_reserved() / 2**30, seconds=seconds,
                         equal_to_first=same, max_abs_difference=worst, samples=n))
        print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == '__main__':
    main()
