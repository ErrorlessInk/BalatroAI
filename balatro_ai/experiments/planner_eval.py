"""Paired evaluation of the shop-aligned rollout search (balatro_ai/planning) against greedy play.

    python -m balatro_ai.experiments.planner_eval --checkpoint X.pt --out runs/search/eval/NAME
        --index-start 62100 --games-per-deck 67 [--chunk 10] [--settings '{"build": {"shops": 1}}']
        [--greedy-only] [--greedy-from runs/search/eval/OTHER] [--greedy-rows scored.episodes.jsonl]

The same validation identities (gold stake, ``--games-per-deck`` per deck from ``--index-start``;
60000 to 69999 only, the test split from 70000 is sealed) are played twice with the frozen
checkpoint: greedily, and with the search choosing at the decisions its gates select. The sealed
test split (the seeds of split ``test``, numbered from 70000) is played only when a call both names
it and unseals it (``--split test --unseal-test-split``), and then both arms are played here: a
stored validation scoring cannot stand in for its greedy arm. With
``--greedy-rows`` the greedy arm is not played: its games are read from a stored scoring file
(first check, with ``--greedy-only --compare-rows``, that this program's greedy play repeats them). Games are
played in chunks of ``--chunk`` identities per deck; every chunk's rows are written when it ends and
a rerun skips finished chunks. ``summary.json`` holds the paired result (wins gained and lost,
exact McNemar, bootstrap intervals of the win-rate and blind differences), the search's cost
(seconds per game, world moves and network rows per game) and when it triggered.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np


def identities(per_deck, index_start, decks, stake=8, split='validation'):
    from balatro_ai.evaluation_utils import public_seed_for, seed_for

    return [dict(deck=d, stake=stake, index=index_start + i, index_key=f'{d}/{index_start + i}', split=split,
                 seed=seed_for(split, d, stake, index_start + i),
                 public_seed=public_seed_for(split, d, stake, index_start + i))
            for i in range(per_deck) for d in decks]


def check_split(split, unseal, index_start, games_per_deck):
    """None if these identities may be played, else why not. Validation games are numbered 60000 to
    69999; the test split is numbered from 70000 and is played only when the call names it and
    unseals it (the author allowed one test run on 2026-12-10; nothing else may open it)."""
    last = index_start + games_per_deck
    if split == 'validation':
        if index_start < 60000 or last > 70000:
            return 'validation identities 60000 to 69999 only (the test split from 70000 is sealed)'
        if unseal:
            return '--unseal-test-split goes with --split test only'
        return None
    if split != 'test':
        return f'unknown split {split!r}'
    if not unseal:
        return 'the test split is sealed: it also needs --unseal-test-split (one run, with the author\'s word)'
    if index_start < 70000 or last > 80000:
        return 'test identities are numbered 70000 to 79999'
    return None


def play(policy, config, games, *, threads, planner=None):
    """Play ``games`` greedily, or with ``planner`` choosing; returns (rows, seconds)."""
    from balatro_ai.env import NativeEnv
    from balatro_ai.planning.worlds import env_kwargs, yield_if_memory_is_short

    n = len(games)
    env = NativeEnv(num_envs=n, seed=880301, **env_kwargs(config, threads))
    packet = env.reset_fixed([g['seed'] for g in games], [g['stake'] for g in games], [g['deck'] for g in games],
                             public_seeds=[g['public_seed'] for g in games])
    finished = np.zeros(n, bool)
    rows = [None] * n
    counts = np.zeros(n, np.int64)
    searched = {c: np.zeros(n, np.int64) for c in ('build', 'round')}
    changed = {c: np.zeros(n, np.int64) for c in ('build', 'round')}
    keys = [g['index_key'] for g in games]
    started = time.perf_counter()
    limit = 2 * int(config.get('max_steps', 1500)) + 2
    for _ in range(limit):
        if finished.all():
            break
        live = ~finished
        yield_if_memory_is_short()
        logits, _, _ = policy(packet, np.flatnonzero(live))
        if planner is None:
            actions = np.where(live, np.where(np.isfinite(logits).any(1), logits.argmax(1), 0), 0)
            actions[~live] = np.asarray(packet['mask'], bool)[~live].argmax(1)
        else:
            safe = np.where(live[:, None], logits, np.where(np.asarray(packet['mask'], bool), 0., -np.inf))
            actions, details = planner.act(env, packet, safe, keys, counts, live)
            for i, d in details.items():
                searched[d['cls']][i] += int(d['searched'])
                changed[d['cls']][i] += int(d['pick'] != 0)
        counts[live] += 1
        packet = env.step(np.asarray(actions).tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if finished[i]:
                continue
            finished[i] = True
            rows[i] = dict(episode, **games[i], decisions=int(counts[i]),
                           searched_build=int(searched['build'][i]), changed_build=int(changed['build'][i]),
                           searched_round=int(searched['round'][i]), changed_round=int(changed['round'][i]))
    if not finished.all():
        raise RuntimeError('a game did not finish')
    return rows, time.perf_counter() - started


def summarize(rows):
    from balatro_ai.evaluation_utils import wilson_interval

    natural = [r for r in rows if r['reason'] in ('win', 'loss')]
    wins = sum(bool(r['won']) for r in natural)
    low, high = wilson_interval(wins, len(natural)) if natural else (None, None)
    return dict(games=len(rows), natural=len(natural), wins=wins, win_rate=wins / max(len(natural), 1), ci_low=low,
                ci_high=high, mean_stage=float(np.mean([r['furthest_cleared'] for r in natural])) if natural else None,
                mean_decisions=float(np.mean([r.get('decisions', r.get('steps', 0)) for r in rows])))


def stored_rows(path):
    """{index_key: row} of a stored scoring file (``mainline_track``'s ``u<P>.episodes.jsonl``)."""
    return {r['index_key']: r for r in (json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines())}


def differences(rows, stored):
    """The games whose result (won, furthest blind) differs from the stored one."""
    return [r['index_key'] for r in rows
            if (bool(r['won']), int(r['furthest_cleared'])) != (bool(stored[r['index_key']]['won']),
                                                                int(stored[r['index_key']]['furthest_cleared']))]


def paired(reference, other, draws=5000, seed=17):
    """``other`` against ``reference`` game by game: wins gained and lost with the exact two-sided
    McNemar test, and bootstrap 95% intervals of the win-rate and blind differences (the same
    statistics as ``experiments.macro_rules.paired``, without importing PyTorch)."""
    a = {r['index_key']: r for r in reference}
    b = {r['index_key']: r for r in other}
    keys = sorted(set(a) & set(b))
    stage = np.array([b[k]['furthest_cleared'] - a[k]['furthest_cleared'] for k in keys], float)
    win = np.array([int(bool(b[k]['won'])) - int(bool(a[k]['won'])) for k in keys], float)
    pick = np.random.default_rng(seed).integers(len(keys), size=(draws, len(keys)))

    def interval(x):
        means = x[pick].mean(1)
        return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    gained, lost = int((win > 0).sum()), int((win < 0).sum())
    discordant = gained + lost
    tail = sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1)) / 2 ** discordant if discordant else 1.
    return dict(pairs=len(keys), stage_delta=float(stage.mean()), stage_ci=interval(stage), win_delta=float(win.mean()),
                win_ci=interval(win), wins_gained=gained, wins_lost=lost, mcnemar_p=float(min(1., 2 * tail)))


def settings_from(text):
    from balatro_ai.planning.planner import Gate, Settings

    raw = json.loads(text) if text else {}
    def gate(d, **defaults):
        d = dict(defaults, **d)
        for key in ('rounds', 'kinds', 'skip_kinds'):
            if key in d:
                d[key] = tuple(d[key])
        return Gate(**d)
    def gates(value, **defaults):                      # one gate, or a list of gates (first match)
        return tuple(gate(d, **defaults) for d in value) if isinstance(value, list) else gate(value, **defaults)
    return Settings(build=gates(raw.get('build', {})), round=gates(raw.get('round', {}), on='round' in raw),
                    seed=int(raw.get('seed', 0)))


def main(argv=None):
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.planning.worlds import free_commit_gb, yield_if_memory_is_short

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', help='a .pt checkpoint (loads PyTorch)')
    parser.add_argument('--weights', help='weights exported by planning.numpy_policy (no PyTorch: about 0.2 GB)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--index-start', type=int, default=62100)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--unseal-test-split', action='store_true',
                        help='with --split test: play the sealed test split (one run, with the author\'s word)')
    parser.add_argument('--games-per-deck', type=int, default=67)
    parser.add_argument('--chunk', type=int, default=10, help='identities per deck played at once')
    parser.add_argument('--decks', nargs='*')
    parser.add_argument('--settings', default='', help='JSON: {"build": {...Gate fields}, "round": {...}, "seed": 0}')
    parser.add_argument('--settings-file', help='the same JSON in a file (a frozen configuration)')
    parser.add_argument('--greedy-only', action='store_true')
    parser.add_argument('--greedy-from', help='reuse the greedy rows of another output folder (same identities)')
    parser.add_argument('--greedy-rows', help='a stored scoring file whose games are the greedy arm (not played here)')
    parser.add_argument('--compare-rows', help='a stored scoring file: report the greedy games that differ from it')
    parser.add_argument('--lanes', type=int, nargs='+', default=[16, 64, 256], help='sizes of the world pools')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument("--torch-threads", type=int, default=1, help="CPU inference threads")
    parser.add_argument('--forward-chunk', type=int, default=96, help='network rows per forward pass (memory)')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--min-free-gb', type=float, default=6.)
    args = parser.parse_args(argv)
    refusal = check_split(args.split, args.unseal_test_split, args.index_start, args.games_per_deck)
    if refusal:
        parser.error(refusal)
    if args.split == 'test' and (args.greedy_rows or args.compare_rows):
        parser.error('the test split has no stored scoring: its greedy arm is played here')
    free = free_commit_gb()
    if free is not None and free < args.min_free_gb:
        raise SystemExit(f'only {free:.1f} GB of commit memory free (need {args.min_free_gb}): not starting')
    if bool(args.checkpoint) == bool(args.weights):
        parser.error('give either --checkpoint or --weights')
    from balatro_ai.planning.courtesy import below_normal
    from balatro_ai.planning.planner import Planner
    from balatro_ai.planning.worlds import PoolSet
    below_normal()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.weights:
        from balatro_ai.planning.numpy_policy import NumpyPolicy

        policy = NumpyPolicy.load(args.weights, chunk=args.forward_chunk)
        config = policy.config
    else:
        # The heavy imports come after the memory check, with a check after each step of the start.
        import torch
        yield_if_memory_is_short()
        from balatro_ai.checkpoint import load_model_checkpoint
        from balatro_ai.planning.worlds import Policy

        torch.set_num_threads(args.torch_threads)
        device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
        model, state = load_model_checkpoint(args.checkpoint, device)
        yield_if_memory_is_short()
        config = state['config']
        policy = Policy(model, device, chunk=args.forward_chunk)
    decks = args.decks or list(DECKS)
    settings = settings_from(Path(args.settings_file).read_text(encoding='utf-8') if args.settings_file else args.settings)
    planner = None
    if not args.greedy_only:
        planner = Planner(PoolSet(policy, config, sizes=args.lanes, threads=args.threads), settings)
    greedy_dir = Path(args.greedy_from) if args.greedy_from else out
    stored = stored_rows(args.greedy_rows) if args.greedy_rows else None

    def read(path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

    arms = dict(greedy=[], search=[])
    cost = dict(greedy={}, search={})
    for start in range(0, args.games_per_deck, args.chunk):
        games = identities(min(args.chunk, args.games_per_deck - start), args.index_start + start, decks, split=args.split)
        tag = f'{args.index_start + start}-{len(games) // len(decks)}'
        for arm in ('greedy', 'search'):
            if arm == 'search' and planner is None:
                continue
            if arm == 'greedy' and stored is not None:
                arms[arm] += [stored[g['index_key']] for g in games]
                continue
            folder = greedy_dir if arm == 'greedy' else out
            path = folder / f'{arm}.{tag}.jsonl'
            if path.exists():
                rows = read(path)
                used = json.loads((folder / f'{arm}.{tag}.time.json').read_text())
            else:
                before = (policy.rows, planner.pool.lane_steps if planner else 0, planner.pool.pool_steps if planner else 0,
                          planner.stats.jobs if planner else 0)
                rows, took = play(policy, config, games, threads=args.threads, planner=planner if arm == 'search' else None)
                used = dict(seconds=took, network_rows=policy.rows - before[0])
                if arm == 'search':
                    used.update(world_moves=planner.pool.lane_steps - before[1], pool_steps=planner.pool.pool_steps - before[2],
                                jobs=planner.stats.jobs - before[3])
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
                (folder / f'{arm}.{tag}.time.json').write_text(json.dumps(used))
            arms[arm] += rows
            for key, value in used.items():
                cost[arm][key] = cost[arm].get(key, 0) + value
        line = f"{tag}: greedy {summarize(arms['greedy'])['wins']}/{len(arms['greedy'])}"
        try:
            import psutil
            line = f"[{psutil.Process().memory_info().private / 2 ** 30:.2f} GB] " + line
        except ImportError:
            pass
        if planner is not None:
            line += f" search {summarize(arms['search'])['wins']}/{len(arms['search'])}"
        print(line, flush=True)
    report = dict(checkpoint=str(args.checkpoint or args.weights), split=args.split, index_start=args.index_start,
                  games_per_deck=args.games_per_deck, decks=decks,
                  settings=asdict(settings), greedy=dict(summarize(arms['greedy']), **cost['greedy'],
                                                         seconds_per_game=cost['greedy'].get('seconds', 0.) / max(len(arms['greedy']), 1)))
    if planner is not None:
        rows = arms['search']
        report['search'] = dict(summarize(rows), **cost['search'], seconds_per_game=cost['search']['seconds'] / len(rows),
                                world_moves_per_game=cost['search'].get('world_moves', 0) / len(rows),
                                searched_build_per_game=float(np.mean([r['searched_build'] for r in rows])),
                                changed_build_per_game=float(np.mean([r['changed_build'] for r in rows])),
                                searched_round_per_game=float(np.mean([r['searched_round'] for r in rows])),
                                changed_round_per_game=float(np.mean([r['changed_round'] for r in rows])),
                                changed_kinds_this_run=planner.stats.by_kind)
        report['search_vs_greedy'] = paired(arms['greedy'], rows)
        by_deck = {}
        for a, b in zip(sorted(arms['greedy'], key=lambda r: r['index_key']), sorted(rows, key=lambda r: r['index_key'])):
            d = by_deck.setdefault(a['deck'], [0, 0, 0])
            d[0] += 1
            d[1] += int(bool(a['won']))
            d[2] += int(bool(b['won']))
        report['by_deck'] = by_deck
    if args.compare_rows:
        differ = differences(arms['greedy'], stored_rows(args.compare_rows))
        report['greedy_differs_from_stored'] = dict(games=len(arms['greedy']), different=len(differ), keys=differ[:50])
        print(f"greedy play against the stored scoring: {len(differ)} of {len(arms['greedy'])} games differ", flush=True)
    (out / 'summary.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('greedy', 'search', 'search_vs_greedy') if k in report}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
