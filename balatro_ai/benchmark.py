"""Measure the real components of decision throughput; never label forward passes as training."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch


def benchmark(args):
    from balatro_ai.env import NativeEnv
    from balatro_ai.model import ActorCritic, to_tensors
    from balatro_ai.train import collect, learn
    from balatro_ai.ppo import OutcomeReservoir

    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(78123)
    rng = np.random.default_rng(78123)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()
    kwargs = dict(num_envs=args.envs, num_threads=args.threads, seed=78123,
                  stakes=[1, 2, 3, 4, 5, 6, 7, 8] if args.mixed else [1],
                  decks=["b_red"], candidates=args.candidates, preview_budget=args.preview_budget,
                  max_steps=1500)
    env = NativeEnv(**kwargs)
    packet = env.reset()

    def random_actions(p):
        return (rng.random(args.envs) * p["mask"].sum(1)).astype(np.int64).tolist()

    for _ in range(32):
        packet = env.step(random_actions(packet))
    t0 = time.perf_counter()
    native_stats = {}
    for _ in range(args.steps):
        packet = env.step(random_actions(packet))
        for k, v in packet["stats"].items():
            native_stats[k] = native_stats.get(k, 0) + v
    native_seconds = time.perf_counter() - t0
    model = ActorCritic(env.spec(), width=args.width, layers=args.layers, heads=args.heads,
                        score_prior=.7).to(device).eval()
    frozen = to_tensors(packet, device)
    with torch.inference_mode():
        for _ in range(16):
            model(frozen)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            model(frozen)
        if device == "cuda":
            torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - t0

    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, eps=1e-5)
    model.train()
    cfg = dict(epochs=2, minibatch=args.minibatch, gamma=1., gae_lambda=.98,
               target_kl=.03, clip_ratio=.2, entropy_coef=.01)
    # One warm collection removes first-use overhead; it is not counted below.
    outcomes = OutcomeReservoir(args.envs, seed=78124)
    packet, _, _, _, _ = collect(env, packet, model, 4, device, outcome_memory=outcomes)
    t0 = time.perf_counter()
    packet, batch, episodes, stats, _ = collect(env, packet, model, args.horizon, device,
                                              outcome_memory=outcomes)
    if device == "cuda":
        torch.cuda.synchronize()
    collection_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    losses = learn(model, optimizer, batch, cfg)
    if device == "cuda":
        torch.cuda.synchronize()
    learn_seconds = time.perf_counter() - t0
    total_seconds = collection_seconds + learn_seconds
    row = {
        "target_decisions_per_second": 20000,
        "settings": vars(args), "device": device,
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "torch": str(torch.__version__),
                    "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None},
        "schema": env.spec(), "parameters": sum(p.numel() for p in model.parameters()),
        "outcome_auxiliary": "full-episode initial + reservoir samples, same as training",
        "native": {"seconds": native_seconds, **native_stats,
                   "applied_dps": native_stats.get("decisions", 0) / native_seconds,
                   "meaningful_dps": native_stats.get("meaningful_decisions", 0) / native_seconds,
                   "description": "public reconstruction + candidates + previews + random choice + applied engine transitions"},
        "inference_only": {"seconds": inference_seconds,
                           "forward_dps": args.envs * args.steps / inference_seconds,
                           "description": "fixed already encoded batch; no simulation or optimizer"},
        "collection": {"seconds": collection_seconds, **stats,
                       "applied_dps": stats["decisions"] / collection_seconds,
                       "meaningful_dps": stats["meaningful_decisions"] / collection_seconds},
        "learner": {"seconds": learn_seconds, **losses},
        "end_to_end": {"seconds": total_seconds,
                       "applied_dps": stats["decisions"] / total_seconds,
                       "meaningful_dps": stats["meaningful_decisions"] / total_seconds,
                       "meets_20k": stats["decisions"] / total_seconds >= 20000},
        "episodes": len(episodes),
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
        "limitation": "A short benchmark on an untrained policy, not a sustained late-game/large-Joker benchmark.",
    }
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--candidates", type=int, default=64)
    p.add_argument("--preview-budget", type=int, default=16)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--output")
    args = p.parse_args()
    if min(args.envs, args.threads, args.torch_threads, args.steps, args.horizon, args.minibatch) < 1:
        p.error("counts must be positive")
    print(json.dumps(benchmark(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
