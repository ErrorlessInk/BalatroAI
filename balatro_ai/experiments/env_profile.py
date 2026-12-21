"""Where environment time goes: single-thread step cost by the phase of the frame being built.

Runs independent single-environment batches driven by one trained policy, timing every
native step on its own. A step applies the action and builds the next public frame
(candidates, previews, what-if rows), so its cost is attributed to the phase of that next
frame. Variants switch native information options on the same policy; the policy acts on
whatever it is given, so state mixes differ slightly between variants. Speed only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

VARIANTS = {
    'none': dict(exhaustive_preview=False, lookahead_samples=0),
    'exhaustive': dict(exhaustive_preview=True, lookahead_samples=0),
    'lookahead': dict(exhaustive_preview=False, lookahead_samples=4),
    'both': dict(exhaustive_preview=True, lookahead_samples=4),
    'both-2': dict(exhaustive_preview=True, lookahead_samples=2),
    'lookahead-1': dict(exhaustive_preview=True, lookahead_samples=1),
    # The checkpoint's own options (the main line's), and the same with the discard what-ifs on.
    'main': dict(),
    'main+discard2': dict(discard_samples=2),
    'main+discard1': dict(discard_samples=1),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--envs', type=int, default=48)
    parser.add_argument('--warmup', type=int, default=150)
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--variants', nargs='+', default=['both', 'exhaustive', 'lookahead', 'none'])
    parser.add_argument('--stake', type=int, default=1, help='stake the games are played on (8 = gold)')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import OBS_KEYS, to_tensors
    from balatro_ai.performance import policy_forward
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, state = load_model_checkpoint(args.checkpoint, device)
    cfg = state['config']
    results = {}
    import balatro_native
    # Section timers exist only in a module built with the `profile` cargo feature.
    counters = getattr(balatro_native, "profile_counters", None)
    if counters is not None and not counters(True):
        counters = None
    for name in args.variants:
        options = dict(native_options(cfg), **VARIANTS[name])
        envs = [NativeEnv(num_envs=1, num_threads=1, seed=9000 + i, stakes=[args.stake], decks=cfg['decks'],
                          max_steps=cfg['max_steps'], candidates=cfg['candidates'], preview_budget=cfg['preview_budget'],
                          progress_reward_scale=float(cfg.get('progress_reward_scale', 0.)),
                          mask_free_moves=bool(cfg.get('mask_free_moves', False)), **options) for i in range(args.envs)]
        packets = [env.reset() for env in envs]
        cost, count, ante_cost, ante_count = {}, {}, {}, {}
        torch.manual_seed(7)
        with torch.no_grad():
            for step in range(args.warmup + args.steps):
                stacked = {k: np.concatenate([p[k] for p in packets]) for k in OBS_KEYS if k in packets[0]}
                logits, _, _ = policy_forward(model, to_tensors(stacked, device), cfg.get('precision', 'fp32'))
                actions = torch.multinomial(logits.softmax(-1), 1).squeeze(1).cpu().tolist()
                if step == args.warmup and counters is not None:
                    counters(True)
                for i, env in enumerate(envs):
                    started = time.perf_counter()
                    packets[i] = env.step([actions[i]])
                    elapsed = time.perf_counter() - started
                    if step >= args.warmup:
                        phase, ante = int(packets[i]['meta'][0, 0]), int(packets[i]['meta'][0, 3])
                        cost[phase] = cost.get(phase, 0.) + elapsed
                        count[phase] = count.get(phase, 0) + 1
                        ante_cost[ante] = ante_cost.get(ante, 0.) + elapsed
                        ante_count[ante] = ante_count.get(ante, 0) + 1
        total, n = sum(cost.values()), sum(count.values())
        sections = {name: dict(ms_per_decision=nanos / 1e6 / n, calls_per_decision=calls / n,
                               microseconds_per_call=nanos / 1e3 / max(calls, 1))
                    for name, nanos, calls in (counters(True) if counters is not None else [])}
        results[name] = dict(options=options, mean_ms=1000 * total / n, decisions=n, sections=sections,
                             by_phase={p: dict(share_of_decisions=count[p] / n, mean_ms=1000 * cost[p] / count[p],
                                               share_of_time=cost[p] / total) for p in sorted(cost)},
                             by_ante={a: dict(share_of_decisions=ante_count[a] / n,
                                              mean_ms=1000 * ante_cost[a] / ante_count[a]) for a in sorted(ante_cost)})
        print(f"{name:11s} {results[name]['mean_ms']:.3f} ms/decision over {n} decisions", flush=True)
        for p, row in results[name]['by_phase'].items():
            print(f"    phase {p}: {100 * row['share_of_decisions']:5.1f}% of decisions, {row['mean_ms']:.3f} ms, "
                  f"{100 * row['share_of_time']:5.1f}% of time", flush=True)
        print('    by ante: ' + '  '.join(f"{a}: {row['mean_ms']:.2f}ms" for a, row in results[name]['by_ante'].items()),
              flush=True)
        for section, row in sections.items():
            print(f"    {section:12s} {row['ms_per_decision']:.3f} ms/decision  {row['calls_per_decision']:7.2f} calls/decision  "
                  f"{row['microseconds_per_call']:8.1f} us/call", flush=True)
        del envs
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
