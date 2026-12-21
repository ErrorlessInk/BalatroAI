"""Two more readings of a search ledger (``ledger.py``): estimators compared head to head, and
the planner's own rule replayed.

    python -m balatro_ai.planning.ledger compare --out runs/search/ledger/c0 [--worlds 4] [--reference shop1:value]
    python -m balatro_ai.planning.ledger replay  --out runs/search/ledger/c0 [--rounds 4 2+2] [--top-k 3]
"""
from __future__ import annotations

import numpy as np

from balatro_ai.planning.ledger_analysis import estimators, interval, load, picks


def compare(args):
    """Paired comparison of estimators: the same decisions and the same splits of the worlds for all.

    Prints each estimator's replicated gain in blinds and its difference to ``--reference`` with a
    bootstrap interval over decisions (the comparison is paired, so it is much tighter than the
    separate intervals suggest)."""
    rng = np.random.default_rng(21)
    n_est, z = args.worlds[0], args.z[0]
    for cls in args.classes:
        roots, data, games = load(args.out, cls)
        if not roots:
            continue
        est = estimators(data)
        keep = np.isfinite(data['final'][:, 0, :, 0]).all(1)
        stage = est['full:stage'][0][keep]
        n, K, W = stage.shape
        names = args.estimators or ['depth1:value', 'depth2:value', 'depth4:value', 'depth8:value', 'shop1:value', 'shop1:win',
                                    'shop1:clear', 'shop2:value', 'shop3:value', 'full:return', 'full:stage']
        gains = {name: np.zeros(n) for name in names}
        rows = np.arange(n)
        for _ in range(args.draws):
            perm = rng.permutation(W)
            a, b = perm[:n_est], perm[n_est:]
            m = stage[:, :, b].mean(2)
            for name in names:
                pick = picks(est[name][0][keep], a, z)
                gains[name] += (m[rows, pick] - m[:, 0]) / args.draws
        print(f'\n=== {cls}: {n} decisions; pick on {n_est} worlds, z {z}; blinds gained per searched decision ===')
        for name in names:
            g = interval(gains[name])
            line = f'  {name:13s} {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  {np.nanmean(est[name][1][keep]):5.1f} moves/job'
            if name != args.reference and args.reference in gains:
                d = interval(gains[args.reference] - gains[name])
                line += f'   {args.reference} minus it: {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]'
            print(line)
    return 0


def replay(args):
    """Replay the planner's own rule on the ledger: worlds in rounds, a challenger behind after a
    round is dropped, the pick is judged on the worlds the rule did not see. Per gate: the gain per
    searched decision, how many decisions of a game pass the gate and what they cost in world moves."""
    rng = np.random.default_rng(9)
    z = args.z[0]
    schemes = [tuple(int(x) for x in text.split('+')) for text in args.rounds]
    for cls in args.classes:
        roots, data, games = load(args.out, cls)
        if not roots:
            continue
        est = estimators(data)
        keep = np.isfinite(data['final'][:, 0, :, 0]).all(1)
        roots = [r for r, k in zip(roots, keep) if k]
        stage, won = est['full:stage'][0][keep], est['full:won'][0][keep]
        n, K, W = stage.shape
        probs = np.full((n, K), np.nan)
        for i, r in enumerate(roots):
            probs[i, :len(r['probs'])] = r['probs']
        ht = np.array([r['weight_sum'] / r['weight'] for r in roots])
        p_top = np.array([r['p_top'] for r in roots])
        ante = np.array([r['ante'] for r in roots])
        kind = np.array([r['kinds'][0] for r in roots])
        gates = {'all (p_top<0.98)': np.ones(n, bool), 'p_top<0.9': p_top < 0.9, 'p_top<0.7': p_top < 0.7,
                 'p_top<0.9, ante<=4': (p_top < 0.9) & (ante <= 4), 'p_top<0.9, ante>=5': (p_top < 0.9) & (ante >= 5),
                 'p_top<0.9, not open/use': (p_top < 0.9) & ~np.isin(kind, (11, 13)),
                 'p_top<0.9, ante<=4, not open/use': (p_top < 0.9) & (ante <= 4) & ~np.isin(kind, (11, 13))}
        v, moves = est[args.reference]
        v, moves = v[keep], np.nanmean(moves[keep], axis=(1, 2))
        ranks = np.arange(K)[None, :]
        allowed = (ranks < args.top_k) & ((probs >= args.p_min) | (ranks == 0)) & np.isfinite(v).all(2)
        print(f'\n=== {cls}: {n} decisions of {games} games; estimator {args.reference}, top {args.top_k}, p_min {args.p_min} ===')
        for rounds in schemes:
            total = sum(rounds)
            print(f"-- worlds {'+'.join(map(str, rounds))}; a challenger behind after a round is dropped; z {z}")
            for gate, select in gates.items():
                idx = np.flatnonzero(select)
                if len(idx) < 10:
                    continue
                g_stage, g_won, jobs, switched = (np.zeros(len(idx)) for _ in range(4))
                for _ in range(args.draws):
                    perm = rng.permutation(W)
                    a, b = perm[:total], perm[total:]
                    for j, i in enumerate(idx):
                        alive, used, lead = [c for c in range(1, K) if allowed[i, c]], 0, {}
                        for add in rounds:
                            if not alive:
                                break
                            jobs[j] += add * (1 + len(alive))
                            used += add
                            w = a[:used]
                            lead = {}
                            for c in alive:
                                d = v[i, c, w] - v[i, 0, w]
                                lead[c] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.)
                            alive = [c for c in alive if lead[c][0] > 0.]
                        pick, best = 0, 0.
                        for c in alive:
                            m, se = lead[c]
                            if m > z * se and m > best:
                                pick, best = c, m
                        switched[j] += pick != 0
                        g_stage[j] += stage[i, pick, b].mean() - stage[i, 0, b].mean()
                        g_won[j] += won[i, pick, b].mean() - won[i, 0, b].mean()
                s, w = interval(g_stage / args.draws), interval(100 * g_won / args.draws)
                per_game = float(ht[idx].sum() / games)
                cost = float((jobs / args.draws * moves[idx] * ht[idx]).sum() / games)
                print(f'   {gate:34s} blinds {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}] | win points {w[0]:+.2f} [{w[1]:+.2f},{w[2]:+.2f}] | '
                      f'switched {100 * switched.mean() / args.draws:4.1f}% | {jobs.mean() / args.draws:4.1f} jobs/decision | '
                      f'{len(idx)} decisions (about {per_game:.0f} per game, {cost:.0f} world moves per game)')
    return 0
