"""Joker-ban probe (author 2026-12-11, 「先做诊断」): the final model plays validation games in which the
named jokers never appear in any pool (shops, packs, tags), greedily, CPU only. The model is not told
of the ban. Paired with the stored greedy scoring of the same identities, the difference says how much
of the model's win rate leans on those jokers.

    PYTHONPATH="runtime/native-v8p6ban;." python -m balatro_ai.experiments.ban_probe \\
        --weights runs/search/weights/u3496.npz --out runs/ban-probe/<name> --ban j_hologram j_supernova \\
        --index-start 60000 --games-per-deck 600 \\
        [--compare-rows runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl]

Validation identities only (60000 to 69999). Needs a native module with the ``banned_jokers`` option
(``native-v8p6ban`` and later); with no ``--ban`` it passes no option, so it also checks, against the
stored scoring, that its greedy play repeats the scorer's. Finished chunks are kept: run it again after
a stop.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def env_options(config, threads, banned):
    """The checkpoint's native options for the probe's games, with the ban when there is one."""
    from balatro_ai.planning.worlds import env_kwargs

    options = env_kwargs(config, threads)
    if banned:
        options['banned_jokers'] = list(banned)
    return options


def play(policy, config, games, *, threads, banned):
    """Greedy play of ``games`` with ``banned`` jokers out of every pool; returns (rows, seconds)."""
    from balatro_ai.env import NativeEnv
    from balatro_ai.planning.worlds import yield_if_memory_is_short

    n = len(games)
    env = NativeEnv(num_envs=n, seed=880301, **env_options(config, threads, banned))
    packet = env.reset_fixed([g['seed'] for g in games], [g['stake'] for g in games], [g['deck'] for g in games],
                             public_seeds=[g['public_seed'] for g in games])
    finished = np.zeros(n, bool)
    rows = [None] * n
    counts = np.zeros(n, np.int64)
    started = time.perf_counter()
    for _ in range(2 * int(config.get('max_steps', 1500)) + 2):
        if finished.all():
            break
        live = ~finished
        yield_if_memory_is_short()
        logits, _, _ = policy(packet, np.flatnonzero(live))
        actions = np.where(live, np.where(np.isfinite(logits).any(1), logits.argmax(1), 0), 0)
        actions[~live] = np.asarray(packet['mask'], bool)[~live].argmax(1)
        counts[live] += 1
        packet = env.step(np.asarray(actions).tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if not finished[i]:
                finished[i] = True
                rows[i] = dict(episode, **games[i], decisions=int(counts[i]), banned=list(banned))
    if not finished.all():
        raise RuntimeError('a game did not finish')
    return rows, time.perf_counter() - started


def summary(rows, stored=None):
    """Wins and blinds of the probe's games, and against the stored greedy games when given."""
    from balatro_ai.experiments.planner_eval import paired

    out = dict(games=len(rows), wins=sum(bool(r['won']) for r in rows),
               blinds=float(np.mean([r['furthest_cleared'] for r in rows])) if rows else 0.)
    if stored is not None:
        reference = [stored[r['index_key']] for r in rows]
        out['stored_wins'] = sum(bool(r['won']) for r in reference)
        out['stored_blinds'] = float(np.mean([r['furthest_cleared'] for r in reference])) if rows else 0.
        out['same_result'] = sum((bool(a['won']), int(a['furthest_cleared'])) == (bool(b['won']), int(b['furthest_cleared']))
                                 for a, b in zip(rows, reference))
        out['paired'] = paired(reference, rows)
    return out


def main(argv=None):
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.experiments.planner_eval import identities, stored_rows
    from balatro_ai.planning.worlds import free_commit_gb

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', required=True, help='the NumPy weights of the model (numpy_policy)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--ban', nargs='*', default=[], help='joker keys kept out of every pool')
    parser.add_argument('--decks', nargs='*')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--games-per-deck', type=int, default=600)
    parser.add_argument('--chunk', type=int, default=30)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--forward-chunk', type=int, default=16)
    parser.add_argument('--min-free-gb', type=float, default=3.)
    parser.add_argument('--compare-rows', help="the stored greedy scoring of the same identities")
    args = parser.parse_args(argv)
    if args.index_start < 60000 or args.index_start + args.games_per_deck > 70000:
        parser.error('validation identities 60000 to 69999 only')
    if any(not k.startswith('j_') for k in args.ban):
        parser.error('--ban names jokers only (keys starting with j_)')
    free = free_commit_gb()
    if free is not None and free < args.min_free_gb:
        raise SystemExit(f'only {free:.1f} GB of commit memory free (need {args.min_free_gb}): not starting')
    from balatro_ai.planning.courtesy import below_normal
    from balatro_ai.planning.numpy_policy import NumpyPolicy

    below_normal()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = NumpyPolicy.load(args.weights, chunk=args.forward_chunk)
    decks = args.decks or list(DECKS)
    stored = stored_rows(args.compare_rows) if args.compare_rows else None
    rows = []
    for start in range(0, args.games_per_deck, args.chunk):
        games = identities(min(args.chunk, args.games_per_deck - start), args.index_start + start, decks)
        path = out/f'ban.{args.index_start + start}-{len(games) // len(decks)}.jsonl'
        if not path.exists():
            free = free_commit_gb()
            if free is not None and free < args.min_free_gb:
                print(f'only {free:.1f} GB of commit memory free: leaving; run again to go on', flush=True)
                break
            got, seconds = play(policy, policy.config, games, threads=args.threads, banned=args.ban)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(r) + '\n' for r in got), encoding='utf-8')
            tmp.replace(path)
            print(f'{path.name}: {sum(bool(r["won"]) for r in got)}/{len(got)} won, {seconds:.0f} s', flush=True)
        rows += [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    report = dict(weights=args.weights, banned=args.ban, decks=decks, index_start=args.index_start,
                  games_per_deck=args.games_per_deck, **summary(rows, stored))
    (out/'summary.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'paired'}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
