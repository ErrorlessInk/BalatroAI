"""How does environment throughput grow with threads on this machine? (the learner is not run)

    python -m balatro_ai.experiments.thread_scan --output <json> [--threads 8 16 24 32] [--envs 2048]
                                                 [--checkpoint <ckpt>] [--options '{"lookahead_samples": 2}']

Steps the main line's environment (its native options) and reports decisions per second
inside the environment for each thread count, with the share of ideal scaling against the
smallest count. Only the time spent in the environment step is counted, so the cost of the
environment is separated from inference and optimisation.

Two policies. The default needs no network: the best previewed play when there is one, else
a random legal action; it is enough to see how a machine scales with threads. With
``--checkpoint`` that trained policy is sampled instead, so the lanes hold the jokers and
reach the antes a training run sees; use it to compare native options, whose cost depends on
what the lanes hold. Run it on an idle machine: anything else using the cores shows up as
lost scaling.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4)


def heuristic_policy():
    rng = np.random.default_rng(7)

    def act(packet):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        shown = mask & (cand[:, :, 0] == 0) & (cand[:, :, 7] > 0)
        best = np.where(shown, cand[:, :, 8], -np.inf).argmax(1)
        noise = rng.random(mask.shape)
        anything = np.where(mask, noise, -1.).argmax(1)
        return np.where(shown.any(1), best, anything)
    return act


def checkpoint_policy(model, config, device):
    import torch
    from balatro_ai.model import OBS_KEYS, to_tensors
    from balatro_ai.performance import policy_forward
    torch.manual_seed(7)

    def act(packet):
        with torch.no_grad():
            tensors = to_tensors({k: packet[k] for k in OBS_KEYS if k in packet}, device)
            logits, _, _ = policy_forward(model, tensors, config.get('precision', 'fp32'))
            return torch.multinomial(logits.float().softmax(-1), 1).squeeze(1).cpu().numpy()
    return act


def measure(threads, envs, warmup, steps, options, act, lanes=None, stake=1):
    """``lanes``: the environment settings of the policy's own config, when it has one."""
    from balatro_ai.env import NativeEnv
    from balatro_ai.evaluation_utils import DECKS
    lanes = lanes or dict(decks=list(DECKS), max_steps=1500, candidates=64, preview_budget=16)
    env = NativeEnv(num_envs=envs, num_threads=threads, seed=41, stakes=[stake], **lanes, **options)
    packet = env.reset()
    for _ in range(warmup):
        packet = env.step(act(packet))
    import balatro_native
    counters = getattr(balatro_native, 'profile_counters', None)
    if counters is not None:
        counters(True)
    started = time.perf_counter()
    inside = 0.
    for _ in range(steps):
        action = act(packet)
        t0 = time.perf_counter()
        packet = env.step(action)
        inside += time.perf_counter() - t0
    wall = time.perf_counter() - started
    # With a module built with the `profile` feature: microseconds per decision in each timed
    # section (thread time summed over threads; batch_parallel and output are wall time).
    sections = {name: dict(us_per_decision=nanos / 1e3 / (envs * steps), calls_per_decision=calls / (envs * steps))
                for name, nanos, calls in (counters(True) if counters is not None else []) if calls}
    return dict(threads=threads, envs=envs, decisions=envs * steps, env_seconds=inside, wall_seconds=wall,
                env_dps=envs * steps / inside, ms_of_thread_time_per_decision=1000 * inside * threads / (envs * steps),
                sections=sections)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True)
    parser.add_argument('--threads', nargs='+', type=int, default=[4, 8, 16, 24, 32])
    parser.add_argument('--envs', type=int, default=2048)
    parser.add_argument('--warmup', type=int, default=24)
    parser.add_argument('--steps', type=int, default=48)
    parser.add_argument('--options', default='{}', help='JSON native options on top of the main line ones')
    parser.add_argument('--checkpoint', help='sample this trained policy instead of the heuristic one')
    parser.add_argument('--device', default='cuda')
    parser.add_argument("--stake", type=int, default=1, help="stake the lanes play (8 = gold, as the main line)")
    args = parser.parse_args(argv)
    base_options, lanes, policy = MAINLINE, None, heuristic_policy
    if args.checkpoint:
        from balatro_ai.checkpoint import load_model_checkpoint
        from balatro_ai.env import native_options
        model, state = load_model_checkpoint(args.checkpoint, args.device)
        config = state['config']
        base_options = native_options(config)
        lanes = dict(decks=config['decks'], max_steps=config['max_steps'], candidates=config['candidates'],
                     preview_budget=config['preview_budget'])

        def policy():
            return checkpoint_policy(model, config, args.device)
    options = dict(base_options, **json.loads(args.options))
    rows = [measure(t, args.envs, args.warmup, args.steps, options, policy(), lanes, args.stake) for t in args.threads]
    base = rows[0]
    for row in rows:
        row['scaling_against_first'] = row['env_dps'] / base['env_dps'] / (row['threads'] / base['threads'])
        print(f"threads {row['threads']:2d}: {row['env_dps']:8.0f} decisions/s in the environment, "
              f"{row['ms_of_thread_time_per_decision']:.2f} ms of thread time per decision, "
              f"scaling {row['scaling_against_first']:.0%} of ideal", flush=True)
        for name, s in row['sections'].items():
            print(f"    {name:14s} {s['us_per_decision']:8.1f} us/decision  {s['calls_per_decision']:6.2f} calls/decision", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(options=options, policy='checkpoint' if args.checkpoint else 'heuristic',
                                                 warmup=args.warmup, rows=rows), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
