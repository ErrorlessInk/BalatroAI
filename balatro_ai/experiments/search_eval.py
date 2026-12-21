"""Play fixed games with test-time search (balatro_ai/search_native.py), and the same games greedily
for a paired comparison.

    python -m balatro_ai.experiments.search_eval --checkpoint ck.pt --output runs/search/s1 \
        --stake 8 --episodes 40 --top-k 4 --worlds 4 --depth 6 [--greedy]

The games are the validation identities the main-line tracker plays (``--index-start`` 60000 on, never
the sealed test split from 70000): ``--episodes`` per deck. Rows go to ``<output>/search.jsonl`` (and
``greedy.jsonl`` with ``--greedy``), one per game, with the identity, the result and the search's counts;
``summary.json`` has the win rates, the mean blinds, the paired difference and the search's cost.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch


def identities(stake, per_deck, index_start, decks):
    from balatro_ai.evaluation_utils import public_seed_for, seed_for

    return [dict(deck=d, stake=stake, index=index_start + i, index_key=f'{d}/{index_start + i}',
                 seed=seed_for('validation', d, stake, index_start + i),
                 public_seed=public_seed_for('validation', d, stake, index_start + i))
            for d in decks for i in range(per_deck)]


def play(model, state, games, *, device, threads, precision, settings=None, max_steps=1500):
    """Play ``games``; greedy without ``settings``, else with search. Returns rows and search stats."""
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.search_native import NativeSearch

    cfg = state['config']
    env_kwargs = dict(max_steps=max_steps, candidates=int(cfg['candidates']),
                      preview_budget=int(cfg['preview_budget']), **native_options(cfg))
    n = len(games)
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[games[0]['stake']],
                    decks=sorted({g['deck'] for g in games}), **env_kwargs)
    packet = env.reset_fixed([g['seed'] for g in games], [g['stake'] for g in games], [g['deck'] for g in games],
                             public_seeds=[g['public_seed'] for g in games])
    search = None
    if settings is not None:
        search = NativeSearch(model, cfg, dict(env_kwargs, stakes=[games[0]['stake']], decks=sorted({g['deck'] for g in games})),
                              roots=n, settings=settings, device=device, precision=precision, threads=threads)
    finished = np.zeros(n, bool)
    rows = [None] * n
    searched = np.zeros(n, np.int64)
    changed = np.zeros(n, np.int64)
    started = time.perf_counter()
    for _ in range(max_steps + 2):
        if finished.all():
            break
        live = ~finished
        if search is None:
            from balatro_ai.experiments.macro_rules import legacy_inputs
            from balatro_ai.model import to_tensors
            from balatro_ai.performance import policy_forward
            with torch.inference_mode():
                logits = policy_forward(model, legacy_inputs(model, to_tensors(packet, device)), precision)[0]
            actions = logits.argmax(-1).cpu().numpy()
        else:
            logits = search.forward(packet)[0]
            actions = search.act(env, packet, logits, live=live)
            greedy = logits.argmax(-1).cpu().numpy()
            searched[search.last_roots] += 1
            changed[live & (actions != greedy)] += 1
        packet = env.step(actions.tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if finished[i]:
                continue
            finished[i] = True
            rows[i] = dict(episode, **games[i], searched=int(searched[i]), changed=int(changed[i]))
    if not finished.all():
        raise RuntimeError('a game did not finish')
    stats = vars(search.stats) if search is not None else {}
    return rows, dict(stats, seconds=time.perf_counter() - started)


def summary(rows):
    wins = sum(bool(r['won']) for r in rows)
    n = len(rows)
    return dict(games=n, wins=wins, win_rate=wins / n, mean_blinds=float(np.mean([r['furthest_cleared'] for r in rows])))


def paired(a, b):
    """b against a, game by game: wins gained and lost, sign-test p, mean blind difference with 95%."""
    pa = {r['index_key']: r for r in a}
    keys = [r['index_key'] for r in b if r['index_key'] in pa]
    up = sum(1 for k, r in zip(keys, b) if r['won'] and not pa[k]['won'])
    down = sum(1 for k, r in zip(keys, b) if pa[k]['won'] and not r['won'])
    m = up + down
    p = min(1., 2 * sum(math.comb(m, i) for i in range(min(up, down) + 1)) / 2 ** m) if m else 1.
    d = np.array([r['furthest_cleared'] - pa[r['index_key']]['furthest_cleared'] for r in b if r['index_key'] in pa], float)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float('nan')
    return dict(wins_gained=up, wins_lost=down, sign_p=p, blinds=float(d.mean()), blinds_low=float(d.mean() - 1.96 * se),
                blinds_high=float(d.mean() + 1.96 * se))


def main(argv=None):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.search_native import SearchSettings

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stake', type=int, default=8)
    parser.add_argument('--episodes', type=int, default=40, help='games per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--decks', nargs='+', default=list(DECKS))
    parser.add_argument('--top-k', type=int, default=4)
    parser.add_argument('--worlds', type=int, default=4)
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--leaf', choices=('value', 'win'), default='value')
    parser.add_argument("--margin", type=float, default=0.)
    parser.add_argument("--agree", type=float, default=0., help="the share of worlds an alternative must win")
    parser.add_argument('--threshold', type=float, default=1.01)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--greedy', action='store_true', help='also play the same games greedily')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--precision', default='fp32')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args(argv)
    if args.index_start + args.episodes > 70000:
        parser.error('validation identities only: the test split starts at 70000')
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    model.eval()
    games = identities(args.stake, args.episodes, args.index_start, args.decks)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    settings = SearchSettings(top_k=args.top_k, worlds=args.worlds, depth=args.depth, leaf=args.leaf,
                              margin=args.margin, agree=args.agree, threshold=args.threshold, seed=args.seed)
    report = dict(checkpoint=args.checkpoint, settings=vars(settings), stake=args.stake, per_deck=args.episodes,
                  index_start=args.index_start, decks=args.decks)
    rows, stats = play(model, state, games, device=args.device, threads=args.threads, precision=args.precision,
                       settings=settings)
    (out / 'search.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    report['search'] = dict(summary(rows), **stats)
    if args.greedy:
        base, base_stats = play(model, state, games, device=args.device, threads=args.threads, precision=args.precision)
        (out / 'greedy.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in base), encoding='utf-8')
        report['greedy'] = dict(summary(base), **base_stats)
        report['search_vs_greedy'] = paired(base, rows)
    (out / 'summary.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('search', 'greedy', 'search_vs_greedy') if k in report}, indent=1))


if __name__ == '__main__':
    main()
