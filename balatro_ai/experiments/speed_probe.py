"""Where the time of one PPO update goes on this machine, measured for the speed plan (11-27).

    python -m balatro_ai.experiments.speed_probe --checkpoint <checkpoint> [--lanes 512] [--steps 32]
        [--output runs/takeover/speed-1127/probe.json]

A public project trains at 22-26k decisions/s on the same GPU model as this laptop, against our
2.8k; before changing anything, this measures our side. It collects a short gold rollout with
the checkpoint's own native options and policy, then reports:

  1. collection: seconds per step of the environment alone and of the policy forward;
  2. how many rows a state really has: entities present, the last occupied entity slot (what a
     trimmed forward has to cover), candidates offered, inventory groups;
  3. the policy forward on 2,048 rows: all entity slots, trimmed to the chunk's last occupied
     slot (what `to_tensors` does already), and trimmed after sorting rows by size into four
     chunks; with the largest logit difference of the trimmed forward against the full one;
  4. one optimiser step (forward, backward, clipping, Adam) on minibatches of 2,048 and 8,192
     rows (micro-batches of 2,048), full, trimmed per micro-batch, and, for 8,192, with the
     rows sorted by size before they are cut into micro-batches (the minibatch's gradient is
     the same sum however its micro-batches are formed), as rows per second;
  5. the host-to-device copy of one dense 2,048-row minibatch.

Speed only: the model and optimiser used for timing are copies, nothing is saved or trained.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np


def quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(mean=float(values.mean()), p50=float(np.percentile(values, 50)), p90=float(np.percentile(values, 90)),
                p99=float(np.percentile(values, 99)), max=float(values.max()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--lanes', type=int, default=512)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=16)
    parser.add_argument('--stake', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=12)
    parser.add_argument('--optimize', action='store_true', help="also time and profile the trainer's own ppo.optimize")
    parser.add_argument('--optimize-packed', action='store_true', help='with --optimize: the rollout stored packed, as on the laptop')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import OBS_KEYS, to_tensors
    from balatro_ai.performance import make_optimizer, policy_forward

    device = 'cuda'
    model, state = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    cfg = state['config']
    precision = cfg.get('precision', 'bf16')
    env = NativeEnv(num_envs=args.lanes, num_threads=args.threads, seed=4242, stakes=[args.stake], decks=cfg['decks'],
                    max_steps=cfg['max_steps'], candidates=cfg['candidates'], preview_budget=cfg['preview_budget'],
                    progress_reward_scale=float(cfg.get('progress_reward_scale', 0.)),
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg))
    report = dict(checkpoint=str(args.checkpoint), lanes=args.lanes, threads=args.threads, stake=args.stake,
                  options=native_options(cfg), gpu=torch.cuda.get_device_name())

    # 1. Collection.
    packet = env.reset()
    frames, actions = [], []
    env_seconds = policy_seconds = 0.
    torch.manual_seed(3)
    with torch.no_grad():
        for step in range(args.warmup + args.steps):
            started = time.perf_counter()
            logits, _, _ = policy_forward(model, to_tensors({k: packet[k] for k in OBS_KEYS if k in packet}, device), precision)
            chosen = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
            chosen_list = chosen.cpu().tolist()
            torch.cuda.synchronize()
            middle = time.perf_counter()
            if step >= args.warmup:
                frames.append({k: packet[k] for k in OBS_KEYS if k in packet})
                actions.append(np.asarray(chosen_list))
            packet = env.step(chosen_list)
            ended = time.perf_counter()
            if step >= args.warmup:
                policy_seconds += middle - started
                env_seconds += ended - middle
    rows = args.lanes * args.steps
    report['collection'] = dict(env_ms_per_step=1e3 * env_seconds / args.steps, policy_ms_per_step=1e3 * policy_seconds / args.steps,
                                env_decisions_per_s=rows / env_seconds, policy_decisions_per_s=rows / policy_seconds,
                                both_decisions_per_s=rows / (env_seconds + policy_seconds))
    data = {k: np.concatenate([f[k] for f in frames]) for k in frames[0]}
    acts = np.concatenate(actions)
    del frames

    # 2. Rows per state.
    present = data['entities'][:, :, 0] != 0
    slots = present.shape[1]
    last = (present * np.arange(1, slots + 1)).max(1)
    report['rows'] = dict(entity_slots=slots, entities_present=quantiles(present.sum(1)), last_entity_slot=quantiles(last),
                          candidates_offered=quantiles(data['mask'].sum(1)),
                          inventory_groups=quantiles((data['inventory'][:, :, 6] > 0).sum(1)) if 'inventory' in data else None)

    def batch(index, compact=True):
        # compact: entities and inventory cut after the last slot any of these rows occupies.
        return to_tensors({k: v[index] for k, v in data.items()}, device, compact=compact)

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - started)
        return float(np.median(times))

    # 3. Policy forward on 2,048 rows.
    rng = np.random.default_rng(11)
    index = rng.choice(len(acts), size=2048, replace=False)
    full = batch(index, compact=False)
    bound = int(last[index].max())
    trimmed = batch(index)
    order = index[np.argsort(last[index])]
    sorted_parts = [batch(part) for part in np.array_split(order, 4)]
    with torch.no_grad():
        a, _, _ = policy_forward(model, full, precision)
        b, _, _ = policy_forward(model, trimmed, precision)
        finite = torch.isfinite(a)
        difference = float((a[finite] - b[finite]).abs().max())
        full_s = timed(lambda: policy_forward(model, full, precision))
        trimmed_s = timed(lambda: policy_forward(model, trimmed, precision))
        sorted_s = timed(lambda: [policy_forward(model, part, precision) for part in sorted_parts])
    report['forward_2048'] = dict(full_ms=1e3 * full_s, trimmed_ms=1e3 * trimmed_s, trimmed_bound=bound,
                                  sorted_four_chunks_ms=1e3 * sorted_s,
                                  sorted_bounds=[int(last[p].max()) for p in np.array_split(order, 4)],
                                  largest_logit_difference_trimmed=difference)

    # 4. One optimiser step.
    learner = copy.deepcopy(model).train()
    optimizer = make_optimizer(learner, cfg)

    def step(parts):
        optimizer.zero_grad(set_to_none=True)
        total = sum(len(p['mask']) for p, _ in parts)
        for part, act in parts:
            logits, value, _ = policy_forward(learner, part, precision)
            logp = logits.log_softmax(-1)
            chosen_lp = logp.gather(1, act[:, None]).squeeze(1)
            entropy = -(logp.exp() * logp.masked_fill(~part['mask'], 0.)).sum(-1)
            loss = (-chosen_lp.mean() - .01 * entropy.mean() + 16. * value.square().mean()) * (len(act) / total)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.parameters(), .5)
        optimizer.step()

    report['optimiser_step'] = {}
    for size in (2048, 8192):
        if size > len(acts):
            continue
        index = rng.choice(len(acts), size=size, replace=False)
        arms = [('full', False, index), ('trimmed', True, index)]
        if size > 2048:
            arms.append(('sorted', True, index[np.argsort(last[index])]))
        for name, trim, rows_in_order in arms:
            parts = []
            for chunk in np.array_split(rows_in_order, size // 2048):
                part = batch(chunk, compact=trim)
                parts.append((part, torch.as_tensor(acts[chunk], device=device, dtype=torch.long)))
            try:
                seconds = timed(lambda: step(parts))
                report['optimiser_step'][f'{size}-{name}'] = dict(ms=1e3 * seconds, rows_per_s=size / seconds)
            except torch.cuda.OutOfMemoryError:
                report['optimiser_step'][f'{size}-{name}'] = 'out of memory'
                torch.cuda.empty_cache()
            del parts

    # 6. The trainer's own update (ppo.optimize, one epoch over the collected rows, minibatch
    # 2,048), timed whole and profiled: where its time goes on the CPU and on the GPU.
    if args.optimize:
        from balatro_ai.ppo import optimize
        from balatro_ai.sparse_rows import SparseRows
        rows = len(acts)
        rollout = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in data.items()}
        rollout['mask'] = rollout['mask'].bool()
        if args.optimize_packed:
            for k in ('entities', 'inventory', 'candidates'):
                rollout[k] = SparseRows.from_blocks([data[k]])
        learner = copy.deepcopy(model).train()
        optimizer = make_optimizer(learner, dict(cfg, minibatch=2048))
        run_cfg = dict(cfg, epochs=1, minibatch=2048, target_kl=10.)
        actions_t = torch.as_tensor(acts, dtype=torch.long)
        old_logp = torch.zeros(rows)
        advantages = torch.randn(rows, generator=torch.Generator().manual_seed(5))
        returns = torch.full((rows,), -.95)
        outcomes = torch.full((rows,), torch.nan)
        # A packed rollout stays on the CPU (SparseRows.to refuses a GPU).
        for rollout_device in (('cpu',) if args.optimize_packed else ('cpu', 'cuda')):
            run_cfg['rollout_device'] = rollout_device
            optimize(learner, optimizer, rollout, actions_t, old_logp, advantages, returns, outcomes, run_cfg)
            torch.cuda.synchronize()
            started = time.perf_counter()
            optimize(learner, optimizer, rollout, actions_t, old_logp, advantages, returns, outcomes, run_cfg)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            report[f'optimize_{rollout_device}'] = dict(seconds=seconds, rows=rows, minibatches=rows // 2048,
                                                        ms_per_minibatch=1e3 * seconds / max(1, rows // 2048),
                                                        rows_per_s=rows / seconds)
        run_cfg['rollout_device'] = 'cpu'
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            optimize(learner, optimizer, rollout, actions_t, old_logp, advantages, returns, outcomes, run_cfg)
            torch.cuda.synchronize()
        events = prof.key_averages()
        report['optimize_profile'] = dict(
            cpu_total_ms=sum(e.self_cpu_time_total for e in events) / 1e3,
            cuda_total_ms=sum(getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0)) for e in events) / 1e3,
            top_cpu=[(e.key, round(e.self_cpu_time_total / 1e3, 1), e.count) for e in
                     sorted(events, key=lambda e: -e.self_cpu_time_total)[:15]],
            top_cuda=[(e.key, round(getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0)) / 1e3, 1), e.count)
                      for e in sorted(events, key=lambda e: -getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0)))[:15]])

    # 5. Host-to-device copy of a dense 2,048-row minibatch.
    index = rng.choice(len(acts), size=2048, replace=False)
    host = {k: v[index] for k, v in data.items()}
    report['copy_2048_ms'] = 1e3 * timed(lambda: to_tensors(host, device))
    report['copy_2048_megabytes'] = sum(v.nbytes for v in host.values()) / 2 ** 20

    text = json.dumps(report, indent=1)
    print(text, flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
