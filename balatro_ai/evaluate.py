"""Frozen full-run evaluation, independently logged from sampled training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, public_seed_for, summarize_cell


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def evaluate(args: argparse.Namespace) -> dict:
    import torch
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import to_tensors
    from balatro_ai.search import heuristic_actions, search_action
    from balatro_ai.reward_schedule import decision_diagnostics

    torch.set_num_threads(1)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    state: dict = {}
    checkpoint_sha256 = None
    if args.checkpoint:
        from balatro_ai.checkpoint import load_model_checkpoint
        model, state = load_model_checkpoint(args.checkpoint, device)
        model.eval()
        checkpoint_sha256 = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    cfg = state.get("config", {})
    if args.search_budget and float(cfg.get('progress_reward_scale', 0.)) != 0.:
        raise ValueError('search does not yet support progress_reward_scale; use policy-only evaluation')
    if args.search_budget and (float(cfg.get('terminal_reward_scale', 1.)) != 1.
                              or cfg.get('progress_reward_schedule') is not None):
        raise ValueError('search does not yet support the configured reward objective; use policy-only evaluation')
    native_cfg = cfg.get("env", {})
    k = int(native_cfg.get("candidates", cfg.get("candidates", 64)))
    preview_budget = int(native_cfg.get("preview_budget", cfg.get("preview_budget", 16)))
    max_steps = int(native_cfg.get("max_steps", cfg.get("max_steps", 1500)))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    eval_id = f"{args.split}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    started = time.perf_counter()
    all_rows, cells = [], []
    index_start = int(getattr(args, 'index_start', 0))
    if index_start < 0:
        raise ValueError('index_start must be nonnegative')
    action_types = {}
    probability_support = dict(discard_actions=0, supported_discard_actions=0)
    engine_faults = dict(refusals=0, rebuild_errors=0, overflows=0)
    decisions = sim_nodes = search_refusals = search_observer_refusals = 0
    decks = list(DECKS) if args.all_decks else args.decks
    for deck in decks:
        for stake in args.stakes:
            rows = []
            for offset in range(0, args.episodes, args.num_envs):
                n = min(args.num_envs, args.episodes - offset)
                env = NativeEnv(num_envs=n, num_threads=args.threads, seed=880301,
                                stakes=[stake], decks=[deck], max_steps=max_steps,
                                candidates=k, preview_budget=preview_budget,
                                mask_free_moves=bool(cfg.get('mask_free_moves', False)),
                                **native_options(cfg))
                seeds = [seed_for(args.split, deck, stake, index_start + offset + i) for i in range(n)]
                public_seeds = [public_seed_for(args.split, deck, stake, index_start + offset + i) for i in range(n)]
                packet = env.reset_fixed(seeds, [stake] * n, [deck] * n, public_seeds=public_seeds)
                for key in engine_faults:
                    engine_faults[key] += int(packet.get('stats', {}).get(key, 0))
                if state:
                    from balatro_ai.checkpoint import SCHEMA_KEYS
                    if any(state['schema'].get(key) != env.spec().get(key) for key in SCHEMA_KEYS):
                        raise ValueError("checkpoint observation/action schema differs from installed native engine")
                finished = np.zeros(n, dtype=bool)
                free_counts = np.zeros(n, dtype=np.int64)
                trackers = None
                observers = None
                if args.search_budget:
                    from jackdaw.core import ViewTracker
                    from balatro_ai.env import PublicObserver
                    worlds = max(1, args.search_budget // (4 * max(1, args.search_depth)))
                    trackers = [[ViewTracker(seed=f"PUBLIC_HISTORY_{public_seeds[i]}_{w}")
                                 for w in range(worlds)] for i in range(n)]
                    observers = [PublicObserver(seed=f"PUBLIC_ACTOR_HISTORY_{public_seeds[i]}") for i in range(n)]
                guard = 0
                while not finished.all():
                    guard += 1
                    if guard > max_steps + 2:
                        raise RuntimeError("native environment failed to end an evaluation episode")
                    logits_np = None
                    if model is None:
                        actions = heuristic_actions(packet)
                    else:
                        with torch.inference_mode():
                            logits, _, _ = model(to_tensors(packet, device))
                            actions = logits.argmax(-1).cpu().numpy()
                            if args.search_budget:
                                logits_np = logits.cpu().numpy()
                    # Search is optional and counted separately; by default only tactical
                    # decisions have an affordable, interpretable planning horizon.
                    if args.search_budget:
                        for i in np.flatnonzero(~finished):
                            inspected = env.inspect(int(i))
                            public_view = inspected["view"]
                            observers[i].update(public_view)
                            shadows = [tracker.update(public_view) for tracker in trackers[i]]
                            choices = inspected["candidates"]
                            if int(packet["meta"][i, 0]) == 1 and len(choices) > 1:
                                result = search_action(
                                    public_view, choices, model=model, device=device,
                                    logits=None if logits_np is None else logits_np[i, :len(choices)],
                                    budget=args.search_budget, depth=args.search_depth,
                                    seed=guard * 1009 + index_start + offset + i, root_rounds=int(packet["meta"][i, 4]),
                                    shadows=shadows, candidate_limit=k, preview_budget=preview_budget,
                                    root_free=int(free_counts[i]), greedy_index=int(actions[i]),
                                    observer=observers[i],
                                )
                                actions[i] = result.action_index
                                sim_nodes += result.simulations
                                search_refusals += result.refused_simulations
                                search_observer_refusals += result.observer_refusals
                            for tracker in trackers[i]:
                                tracker.step(choices[int(actions[i])])
                            if not observers[i].step(choices[int(actions[i])]):
                                search_observer_refusals += 1
                            kind = int(choices[int(actions[i])]["action_type"])
                            free_counts[i] = free_counts[i] + 1 if kind in (15, 16, 17, 18, 19, 20) else 0
                    counted = ~finished.copy()
                    decisions += int(counted.sum())
                    previous_packet = packet
                    packet = env.step(actions.tolist())
                    for key in engine_faults:
                        engine_faults[key] += int(packet.get('stats', {}).get(key, 0))
                    applied = counted.copy()
                    for episode in packet.get('episodes', []):
                        if episode.get('reason') == 'refused':
                            applied[int(episode['env'])] = False
                    chosen, support = decision_diagnostics(previous_packet, actions, applied)
                    for key, count in chosen.items():
                        action_types[key] = action_types.get(key, 0) + count
                    for key, count in support.items():
                        probability_support[key] += count
                    for episode in packet.get("episodes", []):
                        i = int(episode["env"])
                        if counted[i] and "refus" in str(episode.get("reason", "")):
                            decisions -= 1
                        if not finished[i]:
                            finished[i] = True
                            row = dict(episode)
                            row.update({"seed": seeds[i], "split": args.split, "deck": deck,
                                        "stake": stake, "index": index_start + offset + i})
                            rows.append(row)
                if hasattr(env, "close"):
                    env.close()
            cell = summarize_cell(deck, stake, rows)
            cells.append(cell)
            all_rows.extend(rows)
            print(json.dumps({"cell": cell, "eval_id": eval_id}, ensure_ascii=False), flush=True)
    elapsed = time.perf_counter() - started
    wins = sum(c["wins"] for c in cells)
    episodes = sum(c["episodes"] for c in cells)
    attempts = sum(c["attempts"] for c in cells)
    censored = sum(c["censored"] for c in cells)
    result = {
        "eval_id": eval_id, "timestamp": datetime.now(timezone.utc).isoformat(),
        "split": args.split, "stake": max(args.stakes), "wins": wins, "episodes": episodes,
        "win_rate": wins / episodes if episodes else None,
        "attempts": attempts, "censored": censored,
        "quality_valid": censored == 0 and not any(engine_faults.values()) and not search_refusals and not search_observer_refusals,
        "conservative_win_rate": wins / attempts if attempts else None,
        "checkpoint_update": state.get("progress", {}).get("update"),
        "checkpoint": str(args.checkpoint) if args.checkpoint else "public_heuristic",
        "checkpoint_sha256": checkpoint_sha256,
        "cells": cells, "seconds": elapsed, "decisions": decisions, "dps": decisions / elapsed,
        "search_budget": args.search_budget, "search_simulations": sim_nodes,
        "search_refusals": search_refusals,
        "search_observer_refusals": search_observer_refusals,
        "seed_schema": SEED_SCHEMA, "device": device,
        "index_start": index_start,
        "diagnostics": {"decisions": decisions, "action_types": action_types,
                        "probability_support": probability_support,
                        "engine_faults_all_lanes": engine_faults,
                        "fault_counts_include_finished_lane_autoresets": True},
    }
    with (run / "evaluations.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    atomic_json(run / ("evaluation.json" if args.split == "validation" else "evaluation_test.json"), result)
    with (run / f"{eval_id}-episodes.jsonl").open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--run", default="runs/evaluation")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--stakes", type=int, nargs="+", default=[1])
    parser.add_argument("--decks", nargs="+", choices=DECKS, default=["b_red"])
    parser.add_argument("--all-decks", action="store_true")
    parser.add_argument("--episodes", type=int, default=32, help="Full episodes per deck/stake cell")
    parser.add_argument("--index-start", type=int, default=0, help="First identity index in the chosen split")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--search-budget", type=int, default=0)
    parser.add_argument("--search-depth", type=int, default=2)
    args = parser.parse_args()
    if min(args.episodes, args.num_envs, args.threads) < 1 or args.index_start < 0 or any(s < 1 or s > 8 for s in args.stakes):
        parser.error("positive counts and stakes 1–8 are required")
    print(json.dumps(evaluate(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
