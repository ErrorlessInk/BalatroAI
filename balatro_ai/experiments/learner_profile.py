"""Where the learner's GPU time goes, by kernel, on real gold frames.

    python -m balatro_ai.experiments.learner_profile --checkpoint ck.pt [--lanes 2048] [--steps 16]
        [--set key=value ...] [--output profile.json]

Plays ``--lanes`` gold games with the checkpoint's policy, keeps ``--steps`` moves of frames as a
packed rollout (as training stores it), runs one PPO update to warm up and a second under the
PyTorch profiler, with the checkpoint's learner settings (``--set`` overrides them, values as
JSON). Printed: milliseconds per minibatch, the GPU time by kernel group (attention, matrix
products, normalisation, element-wise, gathers, optimizer, copies) and the top kernels.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

GROUPS = (('attention', ('attention', 'fmha', 'flash', 'efficient', 'sdpa', 'cudnn_')),
          ('matmul', ('gemm', 'cutlass', 'sm80_', 'sm90_', 'sm100', 'sm120', 'xmma', 'ampere', 'cublas', 'matmul', 'gemv')),
          ('normalisation', ('layer_norm', 'layernorm', 'norm_')),
          ('optimizer', ('adam', 'foreach', 'multi_tensor', 'fused_')),
          ('gather/scatter/index', ('index', 'gather', 'scatter', 'embedding', 'take')),
          ('copy/convert', ('copy', 'memcpy', 'memset', 'cast', 'convert', 'fill')),
          ('reduction', ('reduce', 'sum', 'softmax', 'max', 'mean', 'cumsum')),
          ('element-wise', ('elementwise', 'vectorized', 'unrolled', 'gelu', 'tanh', 'where', 'mul', 'add', 'pow')))


def group_of(name):
    lower = name.lower()
    for group, keys in GROUPS:
        if any(k in lower for k in keys):
            return group
    return 'other'


def rollout(model, cfg, lanes, steps, warmup, threads):
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import OBS_KEYS, to_tensors
    from balatro_ai.performance import policy_forward
    from balatro_ai.sparse_rows import SparseRows
    from balatro_ai.train import PACKED_KEYS

    env = NativeEnv(num_envs=lanes, num_threads=threads, seed=880315, stakes=[8], decks=list(cfg['decks']), max_steps=1500,
                    candidates=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']), **native_options(cfg))
    packet = env.reset()
    frames, actions, logps = [], [], []
    torch.manual_seed(7)
    for step in range(warmup + steps):
        obs = to_tensors(packet, 'cuda', compact=False)
        with torch.inference_mode():
            logits = policy_forward(model, legacy_inputs(model, obs), cfg.get('precision', 'fp32'))[0].float()
        a = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
        if step >= warmup:
            frames.append({k: packet[k].copy() for k in OBS_KEYS if k in packet})
            actions.append(a.cpu())
            logps.append(logits.log_softmax(-1).gather(1, a[:, None]).squeeze(1).cpu())
        packet = env.step(a.cpu().tolist())
    obs = {}
    for k in frames[0]:
        if k in PACKED_KEYS:
            obs[k] = SparseRows.from_blocks([f[k] for f in frames])
        else:
            obs[k] = torch.as_tensor(np.concatenate([f[k] for f in frames]),
                                     dtype=torch.bool if k == 'mask' else torch.float32)
    return obs, torch.cat(actions), torch.cat(logps)


def main(argv=None):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.performance import make_optimizer
    from balatro_ai.ppo import optimize

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--lanes', type=int, default=2048)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--set', nargs='*', default=[], help='learner settings, key=JSON value')
    parser.add_argument('--runs', type=int, default=2, help='updates timed after the profiled one')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    model, state = load_model_checkpoint(args.checkpoint, 'cuda')
    cfg = dict(state['config'], rollout_device='cpu')
    for item in args.set:
        key, value = item.split('=', 1)
        cfg[key] = json.loads(value)
    obs, actions, old = rollout(model, cfg, args.lanes, args.steps, args.warmup, args.threads)
    n = len(actions)
    gen = torch.Generator().manual_seed(1)
    adv, ret = torch.randn(n, generator=gen), torch.randn(n, generator=gen) * 0.5 - 0.5
    outcomes = torch.full((n,), float('nan'))
    start = {k: v.clone() for k, v in model.state_dict().items()}
    batches = -(-n // int(cfg['minibatch']))

    def update():
        model.load_state_dict(start)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            optimize(model, make_optimizer(model, cfg), obs, actions, old, adv, ret, outcomes, cfg)
        torch.cuda.synchronize()

    update()                                                # warm-up (and compilation, if any)
    times = []
    for _ in range(args.runs):
        began = time.perf_counter()
        update()
        times.append(time.perf_counter() - began)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        update()
    kernels = defaultdict(float)
    for e in prof.key_averages():
        t = getattr(e, 'self_device_time_total', 0) or getattr(e, 'self_cuda_time_total', 0)
        if t and e.device_type == torch.autograd.DeviceType.CUDA:
            kernels[e.key] += t / 1e3
    total = sum(kernels.values())
    groups = defaultdict(float)
    for name, ms in kernels.items():
        groups[group_of(name)] += ms
    report = dict(samples=n, minibatches=batches, settings={k: cfg.get(k) for k in (
        'precision', 'minibatch', 'recompute_activations', 'compile_learner', 'fused_optimizer')} | dict(
        (item.split('=', 1)[0], json.loads(item.split('=', 1)[1])) for item in args.set),
        ms_per_minibatch=1000 * min(times) / batches, gpu_ms_per_minibatch=total / batches,
        groups={g: round(100 * ms / total, 1) for g, ms in sorted(groups.items(), key=lambda kv: -kv[1])},
        top=[(name[:110], round(ms / batches, 2)) for name, ms in sorted(kernels.items(), key=lambda kv: -kv[1])[:18]])
    print(f"{n} samples, {batches} minibatches: {report['ms_per_minibatch']:.0f} ms per minibatch wall, "
          f"{report['gpu_ms_per_minibatch']:.0f} ms of GPU kernels", flush=True)
    print('by group (% of GPU time): ' + ', '.join(f'{g} {p}' for g, p in report['groups'].items()), flush=True)
    for name, ms in report['top']:
        print(f'  {ms:7.2f} ms  {name}', flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1), encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
