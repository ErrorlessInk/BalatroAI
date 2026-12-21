"""Budgeted paired-world rollout search. It is not an optimal A* solver.

The only root information accepted is a public player view, optional public-history
shadow, and the already offered candidate list. Every rollout policy also sees a
public encoding. Random worlds are synthetic and are shared across root actions.
This optional decision-time mode is measured separately from training throughput.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchResult:
    action_index: int
    values: dict[int, float]
    simulations: int
    root_worlds: int
    refused_simulations: int = 0
    mode: str = "paired_public_rollouts"
    observer_refusals: int = 0


def heuristic_actions(packet: dict) -> np.ndarray:
    """Public score/economy baseline; useful for diagnostics, not an expert policy."""
    c = np.asarray(packet["candidates"])
    legal = np.asarray(packet["mask"], dtype=bool)
    types = c[:, :, 0].astype(np.int64)
    prior = np.full(types.shape, -1.0, dtype=np.float32)
    # Previews provide an immediate scoring preference, not a forced replacement.
    prior = np.where(types == 0, 0.3 + c[:, :, 8] * 0.1 + c[:, :, 10] * 0.1, prior)
    prior = np.where(types == 1, -0.2, prior)
    prior = np.where(np.isin(types, [2, 4, 6]), 0.1, prior)
    prior = np.where(np.isin(types, [8, 11, 12, 14, 22]), 0.15, prior)
    prior = np.where(types == 13, 0.05, prior)
    prior = np.where(np.isin(types, [9, 10, 15, 16, 17, 18, 19, 20]), -2.0, prior)
    prior[~legal] = -np.inf
    return prior.argmax(axis=1)


def _tape(game: Any, choice: dict) -> Any:
    from jackdaw.core.tracker import engine_action
    for key in ("engine_action", "tape"):
        if key in choice and choice[key] is not None:
            return choice[key]
    return engine_action(game, choice)


def _potential(game: Any, rounds: int) -> float:
    blind = game.blind
    ratio = game.chips / max(blind.chips, 1) if blind else 0.0
    return 0.17 * min(rounds / 24, 1) + 0.025 * max(0, min(ratio, 1))


def _terminal_value(game: Any) -> float | None:
    # Vanilla sets its raw `won` flag before checking loss at the Ante 8 boss.
    # This task stops on its first win; GAME_OVER therefore takes precedence.
    if game.phase.value == "game_over":
        return -1.0
    return 1.0 if game.won else None


def _encode(game: Any, observer: Any, seed: str, candidate_limit: int, preview_budget: int,
            rounds: int = 0, free: int = 0) -> dict:
    # Only the current public outcome crosses from the rollout world to its
    # independent actor observer. Known action history survives this reconciliation.
    observer.update(game.player_view(0xBA1A7))
    return observer.encode(seed=seed, candidates=candidate_limit, preview_budget=preview_budget,
                           rounds_beaten=rounds, free_moves=free)


def _model_choice(packet: dict, model: Any, device: str) -> tuple[int, float]:
    if model is None:
        return int(heuristic_actions(packet)[0]), 0.0
    import torch
    from balatro_ai.model import to_tensors
    with torch.inference_mode():
        logits, value, _ = model(to_tensors(packet, device))
    return int(logits.argmax(dim=-1).item()), float(value.item())


def search_action(
    view: dict, choices: list[dict], *, model: Any = None, device: str = "cpu",
    logits: np.ndarray | None = None, budget: int = 32, depth: int = 2,
    top_k: int = 4, seed: int = 0, root_rounds: int = 0, shadow: Any = None,
    candidate_limit: int = 64, preview_budget: int = 8, root_free: int = 0,
    greedy_index: int | None = None, shadows: list[Any] | None = None,
    observer: Any = None,
) -> SearchResult:
    """Compare policy candidates under a hard number of simulated transitions.

    Pairs use the same root world and equal depth allowance. Legal semantic
    candidates remain distinct: order or card instance is never deduplicated.
    The value is a depth-limited estimate, not a probability or proof of safety.
    When history shadows are supplied, observer must have followed the same
    public views/actions. A root-only call without history builds an observer
    from that root and preserves public history for every subsequent leaf.
    """
    from jackdaw.core import Game, IllegalActionError, NotPortedError
    from balatro_ai.env import PublicObserver, sanitize_public_view

    view = sanitize_public_view(view)

    if not choices:
        raise ValueError("search needs at least one offered candidate")
    if logits is not None:
        prior = np.asarray(logits, dtype=float)[:len(choices)]
        if len(prior) != len(choices):
            raise ValueError("logits and candidate support differ")
    else:
        prior = np.array([
            float(c.get("log_score_low", 0.0))
            + (0.01 if c.get("action_type") == 0 else 0) for c in choices
        ])
    greedy = int(np.argmax(prior)) if greedy_index is None else int(greedy_index)
    if not 0 <= greedy < len(choices):
        raise ValueError("greedy candidate is outside the offered support")
    if budget <= 0 or len(choices) == 1:
        return SearchResult(greedy, {}, 0, 0)
    if (shadow is not None or shadows is not None) and observer is None:
        raise ValueError("history-based search requires a public observer fed the same views and actions")
    count = min(max(top_k, 1), len(choices), budget)
    depth = min(max(depth, 1), max(1, budget // count))
    roots = np.argsort(-prior, kind="stable")[:count].tolist()
    if greedy not in roots:
        roots[-1] = greedy
    worlds = max(1, budget // (count * depth))
    if shadows is not None:
        if not shadows:
            raise ValueError("independent shadow list must not be empty")
        worlds = min(worlds, len(shadows))
    elif shadow is not None:
        # A lone tracker contains one guess for face-down identities. Reseeding
        # its RNG does not create independently sampled hidden hands. Use one
        # world rather than falsely advertising a diverse belief sample.
        worlds = 1
    values: dict[int, list[float]] = {i: [] for i in roots}
    simulations = refused = observer_refusals = 0
    if observer is None:
        observer = PublicObserver(seed=f"PUBLIC_ACTOR_ROOT_{seed}")
        observer.update(view)
    for w in range(worlds):
        world_seed = f"SEARCH_ONLY_{seed}_{w}"
        history = shadows[w] if shadows is not None else shadow
        world = Game.from_player_view(view, shadow=history, seed=world_seed)
        actor_root = observer.fork(view=world.player_view(0xBA1A7), seed=f"ACTOR_ROOT_{seed}_{w}")
        base_potential = _potential(world, root_rounds)
        for i in roots:
            trial = world.clone()
            actor = actor_root.fork()
            rounds = root_rounds
            free = root_free
            choice = choices[i]
            value = 0.0
            try:
                for d in range(depth):
                    phase = trial.phase.value
                    simulations += 1
                    tape = _tape(trial, choice)
                    trial.step(tape)
                    if not actor.step(tape):
                        observer_refusals += 1
                    free = free + 1 if int(choice.get("action_type", -1)) in (15, 16, 17, 18, 19, 20) else 0
                    if phase == "selecting_hand" and trial.phase.value == "round_eval":
                        rounds += 1
                    terminal = _terminal_value(trial)
                    if terminal is not None:
                        value = terminal - base_potential
                        break
                    packet = _encode(trial, actor, f"ACTOR_ONLY_{seed}_{w}_{d}",
                                     candidate_limit, preview_budget, rounds, free)
                    action, leaf_value = _model_choice(packet, model, device)
                    value = _potential(trial, rounds) - base_potential + leaf_value
                    if d + 1 < depth:
                        choice = packet["choices"][action]
            except (IllegalActionError, NotPortedError, ValueError, IndexError):
                # A public reconstruction is an approximate belief, not an oracle.
                refused += 1
                value = -1.0 - base_potential
            values[i].append(value)
    mean = {i: float(np.mean(v)) for i, v in values.items()}
    # Prefer policy greedy on exact ties, rather than systematically choosing the
    # first sorted array index.
    best = max(roots, key=lambda i: (mean[i], i == greedy, float(prior[i])))
    return SearchResult(best, mean, simulations, worlds, refused, observer_refusals=observer_refusals)
