"""Scores of cheap look-ahead estimators on a collected search ledger (``ledger.py``).

For a decision with candidates c = 0 (the policy's own move), 1, 2, ... played in W shared worlds:

- an *estimator* gives every (candidate, world) a number from the part of the rollout it is allowed
  to see: ``shop2:value`` = the rewards up to the second shop entry plus the value head there,
  ``depth8:win`` = the win head after 8 moves, ``full:stage`` = the whole game's furthest blind ...
- a *rule* turns the numbers of a subset A of the worlds into a pick: ``z1.5`` = the candidate with
  the best mean paired difference to the policy's move among those whose difference is at least 1.5
  standard errors above zero, else the policy's move (``z0`` = plain best mean).
- the *replicated gain* of (estimator, rule, |A|) is the pick's full result minus the policy's move's
  full result on the worlds NOT in A, averaged over random splits and decisions. The picked move is
  judged on worlds it was not picked on, so luck in A cannot inflate it.

Printed per class (build / round): the noise budget, then a table of estimators x rules.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from balatro_ai.planning.planner import EPS
from balatro_ai.planning.worlds import DEPTHS, KIND_NAMES, SHOPS

TRUTHS = ('won', 'stage', 'return')


def load(dirs, cls):
    roots, parts, games = [], {}, 0
    for d in dirs:
        d = Path(d)
        if not (d / f'{cls}.npz').exists():
            continue
        z = np.load(d / f'{cls}.npz')
        for key in ('depth', 'shop', 'shop_steps', 'final'):
            parts.setdefault(key, []).append(z[key])
        roots += [json.loads(line) for line in (d / f'{cls}.roots.jsonl').read_text(encoding='utf-8').splitlines()]
        games += json.loads((d / 'census.json').read_text(encoding='utf-8'))['games']
    data = {k: np.concatenate(v) for k, v in parts.items()}
    return roots, data, games


def estimators(data):
    """{name: (values [n, K, W], mean world moves per job)} for every stopping point and head."""
    final, depth, shop = data['final'], data['depth'], data['shop']
    won, stage, ret, steps = (final[..., i] for i in range(4))
    out = {'full:return': (ret, steps), 'full:won': (won, steps), 'full:stage': (stage, steps)}

    def leaf(rows, head):
        r, v, w, alive = (rows[..., i] for i in range(4))
        if head == 'value':
            return r + np.where(alive > 0, v, 0.)
        return np.where(alive > 0, 1 / (1 + np.exp(-w)), won)
    for h in range(SHOPS):
        used = np.where(shop[..., h, 3] > 0, data['shop_steps'][..., h], steps)
        for head in ('value', 'win'):
            out[f'shop{h + 1}:{head}'] = (leaf(shop[..., h, :], head), used)
    # Round decisions: did the candidate get through the current blind (reach the next shop or win)?
    out['shop1:clear'] = (np.where(shop[..., 0, 3] > 0, 1., won), np.where(shop[..., 0, 3] > 0, data['shop_steps'][..., 0], steps))
    for i, d in enumerate(DEPTHS):
        used = np.minimum(steps, d)
        for head in ('value', 'win'):
            out[f'depth{d}:{head}'] = (leaf(depth[..., i, :], head), used)
    return out


def picks(values, worlds, z):
    """The rule's pick per decision from the given worlds: [n] candidate indices (0 = the policy's move)."""
    a = values[:, :, worlds]
    diff = a[:, 1:, :] - a[:, :1, :]
    mean = diff.mean(2)
    if len(worlds) > 1:
        se = diff.std(2, ddof=1) / np.sqrt(len(worlds))
    else:
        se = np.zeros_like(mean)
    ok = np.isfinite(mean) & (mean > z * se) & (mean > EPS)       # a tie within rounding noise is no lead
    score = np.where(ok, mean, -np.inf)
    best = score.argmax(1)
    return np.where(np.isfinite(score.max(1)), best + 1, 0)


def replicated(values, truths, n_est, z, draws, rng):
    """Per-decision replicated gains {truth: [n]}, and how often the rule left the policy's move."""
    n, K, W = values.shape
    gains = {t: np.zeros(n) for t in truths}
    switched = np.zeros(n)
    rows = np.arange(n)
    for _ in range(draws):
        perm = rng.permutation(W)
        a, b = perm[:n_est], perm[n_est:]
        pick = picks(values, a, z)
        switched += pick != 0
        for t, full in truths.items():
            m = full[:, :, b].mean(2)
            gains[t] += m[rows, pick] - m[:, 0]
    return {t: g / draws for t, g in gains.items()}, switched / draws


def interval(x, weights=None, draws=2000, seed=11):
    """Mean with a 95% bootstrap interval over decisions (weights: Horvitz-Thompson factors)."""
    x = np.asarray(x, float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (draws, len(x)))
    if weights is None:
        boot = x[idx].mean(1)
        return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    boot = (x[idx] * w[idx]).sum(1) / len(x)
    return float((x * w).sum() / len(x)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def noise_budget(values, truth):
    """Per world: SD of a candidate's paired difference to the policy's move, the same unpaired, and
    the SD of the true (noise-corrected) differences across decisions and candidates."""
    diff = values[:, 1:, :] - values[:, :1, :]
    ok = np.isfinite(diff).all(2)
    d = diff[ok]
    W = d.shape[1]
    paired = d.var(1, ddof=1).mean()
    a, b = values[:, 1:, :][ok], np.broadcast_to(values[:, :1, :], diff.shape)[ok]
    unpaired = (a.var(1, ddof=1) + b.var(1, ddof=1)).mean()
    true_var = max(d.mean(1).var(ddof=1) - paired / W, 0.)
    t = (truth[:, 1:, :] - truth[:, :1, :])[ok]
    # How well the estimator's mean difference tracks the full result's mean difference (split halves
    # of the worlds, so shared luck does not count as agreement).
    half = W // 2
    track = np.corrcoef(d[:, :half].mean(1), t[:, half:].mean(1))[0, 1]
    ceiling = np.corrcoef(t[:, :half].mean(1), t[:, half:].mean(1))[0, 1]
    return dict(paired_sd=float(np.sqrt(paired)), unpaired_sd=float(np.sqrt(unpaired)), true_sd=float(np.sqrt(true_var)),
                mean=float(d.mean()), track=float(track), ceiling=float(ceiling), pairs=int(ok.sum()))


def ladder(est, keep, head='value'):
    """The shop ladder: is a deep reading cheaper to estimate as a shallow reading on many worlds
    plus corrections on few (multilevel Monte Carlo over shop entries)?

    Per level h: the per-world variance of the paired difference D_h (candidate minus the policy's
    move, read at shop h), of the correction D_h - D_(h-1), their correlation, and the extra world
    moves of the level. Then, for reading at shop H: the variance x cost product of the best
    multilevel allocation against that of reading every world at shop H (below 1: the ladder wins).
    """
    rows, levels = [], []
    previous, previous_moves = None, 0.
    for h in range(1, SHOPS + 1):
        v, moves = est[f'shop{h}:{head}']
        d = (v[:, 1:, :] - v[:, :1, :])[keep]
        ok = np.isfinite(d).all(2)
        d = d[ok]
        m = float(np.nanmean(moves[keep]))
        var = float(d.var(1, ddof=1).mean())
        if previous is None:
            step_var, corr = var, float('nan')
        else:
            step = d - previous
            step_var = float(step.var(1, ddof=1).mean())
            a, b = d - d.mean(1, keepdims=True), previous - previous.mean(1, keepdims=True)
            corr = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        levels.append((step_var, m - previous_moves))
        # Best multilevel allocation for total cost C: n_l ~ sqrt(V_l / c_l); variance x cost = (sum sqrt(V_l c_l))^2.
        multilevel = sum(np.sqrt(sv * max(c, 1e-9)) for sv, c in levels) ** 2
        rows.append(dict(shop=h, var=var, step_var=step_var, corr_with_previous=corr, moves=m, extra_moves=m - previous_moves,
                         single_var_x_cost=var * m, ladder_var_x_cost=float(multilevel), ratio=float(multilevel / (var * m))))
        previous, previous_moves = d, m
    return rows


def analyse(args):
    out = {}
    rng = np.random.default_rng(5)
    for cls in ('build', 'round'):
        roots, data, games = load(args.out, cls)
        if not roots:
            continue
        est = estimators(data)
        n, K, W = data['final'].shape[:3]
        # Drop decisions with a world that gave no result for the policy's move.
        keep = np.isfinite(data['final'][:, 0, :, 0]).all(1)
        truths = {'won': est['full:won'][0], 'stage': est['full:stage'][0], 'return': est['full:return'][0]}
        ht = np.array([r['weight_sum'] / r['weight'] for r in roots])
        p_top = np.array([r['p_top'] for r in roots])
        print(f'\n=== {cls}: {int(keep.sum())} decisions of {games} games, up to {K} candidates x {W} worlds ===')
        print(f"policy's move over all worlds: win {np.nanmean(truths['won'][keep, 0]):.3f}, "
              f"stage {np.nanmean(truths['stage'][keep, 0]):.2f}; eligible decisions per game "
              f"{np.mean([r['eligible'] for r in roots]):.1f}")
        print('\nnoise budget (per world, candidate minus the policy move): paired SD | unpaired SD | true SD | '
              'tracks full stage (ceiling)')
        report = {}
        for name in ['full:won', 'full:stage', 'full:return'] + [f'shop{h}:{x}' for h in range(1, SHOPS + 1) for x in ('value', 'win')] \
                + ['shop1:clear'] + [f'depth{d}:{x}' for d in DEPTHS for x in ('value', 'win')]:
            v = est[name][0][keep]
            target = 'won' if name.endswith(('win', 'won', 'clear')) else ('stage' if name == 'full:stage' else 'return')
            nb = noise_budget(v, truths[target][keep])
            cost = float(np.nanmean(est[name][1][keep]))
            report[name] = dict(nb, moves=cost, target=target)
            print(f"  {name:14s} {nb['paired_sd']:.3f} | {nb['unpaired_sd']:.3f} | {nb['true_sd']:.3f} | "
                  f"track {nb['track']:+.2f} ({nb['ceiling']:+.2f}) of full {target} | {cost:5.1f} moves/job")
        rungs = ladder(est, keep)
        print('\nshop ladder (value head): shop | var of D_h | var of D_h - D_(h-1) | corr with previous | moves | '
              'ladder / single (variance x cost)')
        for r in rungs:
            print(f"  shop {r['shop']}: {r['var']:.4f} | {r['step_var']:.4f} | {r['corr_with_previous']:+.2f} | "
                  f"{r['moves']:5.1f} | {r['ratio']:.2f}")
        report['ladder'] = rungs
        print('\nreplicated gain per searched decision (pick on n worlds, judged on the others): '
              'win points | blinds | switched')
        table = {}
        for name in args.estimators or ['full:stage', 'full:won', 'full:return', 'shop1:value', 'shop2:value', 'shop3:value',
                                       'shop1:win', 'shop2:win', 'shop1:clear', 'depth4:value', 'depth8:value', 'depth16:value',
                                       'depth32:value']:
            v = est[name][0][keep]
            for n_est in args.worlds:
                if n_est >= W:
                    continue
                for z in args.z:
                    g, sw = replicated(v, {t: x[keep] for t, x in truths.items()}, n_est, z, args.draws, rng)
                    win, stage = interval(100 * g['won']), interval(g['stage'])
                    per_game = interval(100 * g['won'], ht[keep])
                    table[f'{name}|{n_est}|{z}'] = dict(win=win, stage=stage, switched=float(sw.mean()), per_game_win=per_game,
                                                        moves=float(np.nanmean(est[name][1][keep])) * n_est)
                    print(f'  {name:13s} n={n_est:2d} z={z:3.1f}: {win[0]:+5.2f} [{win[1]:+5.2f},{win[2]:+5.2f}] | '
                          f'{stage[0]:+5.2f} [{stage[1]:+5.2f},{stage[2]:+5.2f}] | {100 * sw.mean():4.1f}% | '
                          f'all eligible decisions of a game: {per_game[0]:+6.1f} [{per_game[1]:+6.1f},{per_game[2]:+6.1f}] win points')
        # Where the gain is: the reference estimator by top probability, ante and kind of the policy's move.
        ref = args.reference
        if ref in est:
            v = est[ref][0][keep]
            g, sw = replicated(v, {t: x[keep] for t, x in truths.items()}, args.reference_worlds, args.reference_z,
                               args.draws, rng)
            kept = [r for r, k in zip(roots, keep) if k]
            print(f'\nwhere the gain is ({ref}, n={args.reference_worlds}, z={args.reference_z}): '
                  'group: decisions | win points | blinds | switched')
            groups = {}
            for i, r in enumerate(kept):
                keys = [f"p_top<{b}" for b in (0.5, 0.7, 0.9, 0.98) if r['p_top'] < b][:1]
                keys += [f"ante {min(r['ante'], 6)}{'+' if r['ante'] >= 6 else ''}", f"move {KIND_NAMES.get(r['kinds'][0], r['kinds'][0])}"]
                for key in keys:
                    groups.setdefault(key, []).append(i)
            for key in sorted(groups):
                idx = np.array(groups[key])
                if len(idx) < 8:
                    continue
                win, stage = interval(100 * g['won'][idx]), interval(g['stage'][idx])
                print(f'  {key:22s} {len(idx):4d} | {win[0]:+5.2f} [{win[1]:+5.2f},{win[2]:+5.2f}] | '
                      f'{stage[0]:+5.2f} [{stage[1]:+5.2f},{stage[2]:+5.2f}] | {100 * sw[idx].mean():4.1f}%')
        out[cls] = dict(decisions=int(keep.sum()), games=games, noise=report, gains=table)
    if args.save:
        Path(args.save).write_text(json.dumps(out, indent=1), encoding='utf-8')
    return 0
