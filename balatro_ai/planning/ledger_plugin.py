"""The ledger questions of the search plug-in for the final model, with their rules.

    python -m balatro_ai.planning.ledger_plugin build --out runs/search/ledger-u3496/b* [--save x.json]
    python -m balatro_ai.planning.ledger_plugin round --out runs/search/ledger-u3496/r* [--save x.json]

The rules were written before any result (docs/research/2026-12-search-plugin-design.zh-CN.md,
section 5, and the record section of 12-09 that makes them exact). All gains are **blinds per game**:
a decision's gain times the number of decisions of a game it stands for (its sampling weight),
summed over the kept decisions and divided by all the games played, with a 95% bootstrap interval
over games.

``build`` (a ledger collected with ``--ante-targets``):

- Q1, how far the early build search reaches. The plug-in's own rule is replayed on every kept
  decision with top probability under 0.9: top 3 candidates of probability 0.02 or more, 2 worlds,
  challengers behind are dropped, 2 more, read the value head at the next shop entry, switch when the
  mean lead is positive; the pick is judged on the 20 worlds it did not see. The search covers antes
  1..k for the largest k such that, for every j up to k, the gain of antes 1..j has its interval above
  zero and ante j's own gain is positive.
- Q2, whether any reading works from ante 5. The decisions of antes 5 to 8 are split by the parity
  of the game's identity index. On the even half every reading x worlds x threshold x gate of a fixed
  grid is scored and the best is chosen; it is installed only if its gain on the odd half has its
  interval above zero.

``round`` (a ledger collected with ``--risk-worlds 8 --round-top-k 8``):

- Q3, what the safety search rescues. The kept decisions are those whose policy move fails the blind
  in one of worlds 0..7. The rule picks on those same worlds (the candidate that beats the blind in
  strictly more of them, ties between challengers by the value head at the shop entry) and is judged
  on worlds 8..23. It is installed only if the gain's interval is above zero.
- Q4, how many candidates and worlds: the same rule with fewer of each, all judged on worlds 12..23.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from balatro_ai.planning.ledger_analysis import estimators, picks
from balatro_ai.planning.planner import EPS

A_RULE = dict(p_top=0.9, top_k=3, p_min=0.02, rounds=(2, 2), reading='shop1:value')
C_READINGS = ('shop1:value', 'shop1:win', 'shop2:value', 'shop2:win', 'full:return', 'full:won', 'full:stage')
C_WORLDS = (4, 8, 12)
C_Z = (0., 1., 2.)
C_GATES = (0.9, 0.98)
RISK_WORLDS = 8


def load(dirs, cls):
    """Roots, arrays and greedy games of the folders that hold class ``cls``."""
    roots, parts, games, screened = [], {}, [], []
    for d in map(Path, dirs):
        if not (d / f'{cls}.npz').exists():
            continue
        z = np.load(d / f'{cls}.npz')
        for key in ('depth', 'shop', 'shop_steps', 'final'):
            parts.setdefault(key, []).append(z[key])
        roots += [json.loads(line) for line in (d / f'{cls}.roots.jsonl').read_text(encoding='utf-8').splitlines()]
        games += [json.loads(line) for line in (d / 'greedy.jsonl').read_text(encoding='utf-8').splitlines()]
        if (d / f'{cls}.screen.jsonl').exists():
            screened += [json.loads(line) for line in (d / f'{cls}.screen.jsonl').read_text(encoding='utf-8').splitlines()]
    data = {k: np.concatenate(v) for k, v in parts.items()} if parts else {}
    return roots, data, games, screened


def per_game(contribution, games, draws=4000, seed=3):
    """Mean per game of the kept decisions' contributions (a game without one gives zero) with a
    95% bootstrap interval over games."""
    if int(games) == 0:
        return 0., 0., 0.
    x = np.zeros(int(games))
    x[:len(contribution)] = contribution
    counts = np.random.default_rng(seed).multinomial(len(x), np.full(len(x), 1. / len(x)), size=draws)
    boot = counts @ x / len(x)
    return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def text(t, digits=3):
    return f'{t[0]:+.{digits}f} [{t[1]:+.{digits}f}, {t[2]:+.{digits}f}]'


def allowed_candidates(roots, values, top_k, p_min):
    """[n, K] which candidates a rule may play: the policy's move, and challengers among the top
    ``top_k`` with probability ``p_min`` or more and a result in every world."""
    n, K = values.shape[:2]
    probs = np.full((n, K), np.nan)
    for i, r in enumerate(roots):
        probs[i, :len(r['probs'])] = r['probs']
    ranks = np.arange(K)[None, :]
    return (ranks < top_k) & ((probs >= p_min) | (ranks == 0)) & np.isfinite(values).all(2)


def replay_rounds(values, truths, allowed, rounds, draws, rng, z=0.):
    """The planner's rule on random splits of the worlds: worlds in rounds, a challenger behind after
    a round is dropped, the pick judged on the worlds the rule did not see.

    Returns per decision: {truth: mean gain}, the share of splits that switched, jobs played."""
    n, K, W = values.shape
    total = sum(rounds)
    gains = {t: np.zeros(n) for t in truths}
    switched, jobs = np.zeros(n), np.zeros(n)
    for _ in range(draws):
        perm = rng.permutation(W)
        a, b = perm[:total], perm[total:]
        for i in range(n):
            alive, used, lead = [c for c in range(1, K) if allowed[i, c]], 0, {}
            for add in rounds:
                if not alive:
                    break
                jobs[i] += add * (1 + len(alive))
                used += add
                w = a[:used]
                lead = {}
                for c in alive:
                    d = values[i, c, w] - values[i, 0, w]
                    lead[c] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.)
                alive = [c for c in alive if lead[c][0] > EPS]
            pick, best = 0, EPS
            for c in alive:
                m, se = lead[c]
                if m > z * se and m > best:
                    pick, best = c, m
            switched[i] += pick != 0
            for t, full in truths.items():
                gains[t][i] += full[i, pick, b].mean() - full[i, 0, b].mean()
    return {t: g / draws for t, g in gains.items()}, switched / draws, jobs / draws


def replay_single(values, truths, allowed, n_worlds, z, draws, rng):
    """One round of ``n_worlds`` worlds with a threshold of ``z`` standard errors (``picks``)."""
    v = np.where(allowed[:, :, None], values, np.nan)
    n, K, W = v.shape
    gains = {t: np.zeros(n) for t in truths}
    switched = np.zeros(n)
    rows = np.arange(n)
    for _ in range(draws):
        perm = rng.permutation(W)
        a, b = perm[:n_worlds], perm[n_worlds:]
        pick = picks(v, a, z)
        switched += pick != 0
        for t, full in truths.items():
            m = full[:, :, b].mean(2)
            gains[t] += m[rows, pick] - m[:, 0]
    return {t: g / draws for t, g in gains.items()}, switched / draws


def reach_of_early_search(own, cumulative):
    """Q1's rule: the largest k such that for every ante j up to k the gain of antes 1..j has its
    interval above zero and ante j's own gain is positive (0: the search is not supported)."""
    k = 0
    for j in sorted(own):
        if not (cumulative[j][1] > 0. and own[j][0] > 0.):
            break
        k = j
    return k


def build(args):
    roots, data, games, _ = load(args.out, 'build')
    if not roots:
        raise SystemExit('no build decisions in these folders')
    est = estimators(data)
    keep = np.isfinite(data['final'][:, 0, :, 0]).all(1)
    roots = [r for r, k in zip(roots, keep) if k]
    G = len(games)
    truths = {'stage': est['full:stage'][0][keep], 'won': est['full:won'][0][keep]}
    ante = np.array([r['ante'] for r in roots])
    p_top = np.array([r['p_top'] for r in roots])
    weight = np.array([r['weight_sum'] / r['weight'] / r['target_prob'] for r in roots])   # decisions of a game it stands for
    even = np.array([r['index'] % 2 == 0 for r in roots])
    rng = np.random.default_rng(9)
    report = dict(games=G, decisions=len(roots))
    print(f'=== build: {len(roots)} decisions of {G} games ({int(keep.size - keep.sum())} dropped: a world gave no result) ===')

    # Q1: the plug-in's early rule, ante by ante.
    v = est[A_RULE['reading']][0][keep]
    moves = np.nanmean(est[A_RULE['reading']][1][keep], axis=(1, 2))
    allowed = allowed_candidates(roots, v, A_RULE['top_k'], A_RULE['p_min'])
    gains, switched, jobs = replay_rounds(v, truths, allowed, A_RULE['rounds'], args.draws, rng)
    gate = p_top < A_RULE['p_top']
    own, cumulative, rows = {}, {}, {}
    print(f"\nQ1. early rule (p_top<{A_RULE['p_top']}, top {A_RULE['top_k']}, p_min {A_RULE['p_min']}, worlds "
          f"{'+'.join(map(str, A_RULE['rounds']))}, {A_RULE['reading']}); blinds per game")
    print('ante | decisions kept (gated) | searched per game | per searched decision: blinds, win points | switched | '
          'this ante per game | antes 1..k per game | win points per game, antes 1..k | world moves per game')
    for k in range(1, 9):
        idx = (ante == k) & gate
        upto = (ante <= k) & gate
        if not idx.any():
            continue
        own[k] = per_game(np.where(idx, gains['stage'] * weight, 0.), G)
        cumulative[k] = per_game(np.where(upto, gains['stage'] * weight, 0.), G)
        win = per_game(np.where(upto, 100 * gains['won'] * weight, 0.), G)
        each = (float(gains['stage'][idx].mean()), float(100 * gains['won'][idx].mean()))
        rows[k] = dict(kept=int((ante == k).sum()), gated=int(idx.sum()), searched_per_game=float(weight[idx].sum() / G),
                       per_decision_blinds=each[0], per_decision_win=each[1], switched=float(switched[idx].mean()),
                       own=own[k], cumulative=cumulative[k], cumulative_win=win,
                       moves_per_game=float((jobs[idx] * moves[idx] * weight[idx]).sum() / G))
        print(f"  {k}  | {rows[k]['kept']:4d} ({rows[k]['gated']:4d}) | {rows[k]['searched_per_game']:5.1f} | "
              f"{each[0]:+.3f}, {each[1]:+.2f} | {100 * rows[k]['switched']:4.1f}% | {text(own[k])} | {text(cumulative[k])} | "
              f"{text(win, 2)} | {rows[k]['moves_per_game']:6.0f}")
    reach = reach_of_early_search(own, cumulative)
    print(f'Q1 verdict: the early search covers antes 1..{reach}' if reach else 'Q1 verdict: the early search is NOT supported')
    report['q1'] = dict(rule=A_RULE, antes=rows, reach=reach)

    # Q2: any reading from ante 5, chosen on the even identities and judged on the odd ones.
    late = ante >= 5
    G_even = sum(g['index'] % 2 == 0 for g in games)
    G_odd = G - G_even
    print(f'\nQ2. antes 5-8: {int((late & even).sum())} decisions of the even identities choose, '
          f'{int((late & ~even).sum())} of the odd identities judge')
    grid = {}
    for name in C_READINGS:
        values = est[name][0][keep]
        ok = allowed_candidates(roots, values, A_RULE['top_k'], A_RULE['p_min'])
        cost = np.nanmean(est[name][1][keep], axis=(1, 2))
        for n_worlds in C_WORLDS:
            for z in C_Z:
                g, sw = replay_single(values, truths, ok, n_worlds, z, args.draws, rng)
                for p in C_GATES:
                    sel = late & (p_top < p)
                    grid[(name, n_worlds, z, p)] = dict(
                        choose=per_game(np.where(sel & even, g['stage'] * weight, 0.)[even], G_even),
                        judge=per_game(np.where(sel & ~even, g['stage'] * weight, 0.)[~even], G_odd),
                        judge_win=per_game(np.where(sel & ~even, 100 * g['won'] * weight, 0.)[~even], G_odd),
                        switched=float(sw[sel].mean()) if sel.any() else 0.,
                        moves_per_game=float((ok[sel].sum(1) * n_worlds * cost[sel] * weight[sel]).sum() / G))
    order = sorted(grid, key=lambda key: -grid[key]['choose'][0])
    print('reading | worlds | z | gate | chosen-half blinds per game | (judging half shown for the first line only)')
    for key in order[:12]:
        print(f"  {key[0]:12s} {key[1]:2d}  z{key[2]:.0f}  p_top<{key[3]}: {text(grid[key]['choose'])}  switched "
              f"{100 * grid[key]['switched']:4.1f}%  {grid[key]['moves_per_game']:6.0f} world moves per game")
    best = order[0]
    judged = grid[best]
    passed = bool(judged['judge'][1] > 0.)
    print(f"chosen: {best[0]}, {best[1]} worlds, z {best[2]:.0f}, p_top<{best[3]}; on the judging half: "
          f"blinds per game {text(judged['judge'])}, win points per game {text(judged['judge_win'], 2)}")
    print('Q2 verdict: the late search ' + ('is installed with this setting' if passed else 'is NOT installed'))
    report['q2'] = dict(chosen=dict(reading=best[0], worlds=best[1], z=best[2], p_top=best[3]), passed=passed,
                        judge=judged['judge'], judge_win=judged['judge_win'], choose=judged['choose'],
                        grid={'|'.join(map(str, key)): value for key, value in grid.items()})
    if args.save:
        Path(args.save).write_text(json.dumps(report, indent=1), encoding='utf-8')
    return 0


def safety_pick(clear, value, top_k, worlds, tie='value'):
    """The safety rule's pick per decision: the candidate (among the first ``top_k``) that beats the
    blind in strictly more of ``worlds`` than the policy's move; challengers level with each other are
    separated by the mean value reading (``tie='value'``) or by the policy's order (``tie='order'``)."""
    c = clear[:, :top_k, :][:, :, worlds]
    count = np.where(np.isfinite(c).all(2), np.nan_to_num(c).sum(2), -1.)
    lead = np.nan_to_num(value[:, :top_k, :][:, :, worlds].mean(2), nan=-np.inf)
    pick = np.zeros(len(c), np.int64)
    for i in range(len(c)):
        best = count[i, 1:].max() if top_k > 1 else -1.
        if best <= count[i, 0]:
            continue
        level = [k for k in range(1, top_k) if count[i, k] == best]
        top = max(lead[i, k] for k in level)
        pick[i] = next(k for k in level if lead[i, k] >= top - EPS) if tie == 'value' else level[0]
    return pick


def value_pick(value, top_k, worlds):
    """For comparison: the candidate with the best mean value reading on ``worlds`` (lead above zero)."""
    v = value[:, :top_k, :][:, :, worlds]
    lead = np.nan_to_num((v[:, 1:] - v[:, :1]).mean(2), nan=-np.inf)
    return np.where(lead.max(1) > EPS, lead.argmax(1) + 1, 0)


def round_(args):
    roots, data, games, screened = load(args.out, 'round')
    if not roots:
        raise SystemExit('no round decisions in these folders')
    est = estimators(data)
    keep = np.isfinite(data['final'][:, 0, :, 0]).all(1)
    roots = [r for r, k in zip(roots, keep) if k]
    G = len(games)
    clear, value = est['shop1:clear'][0][keep], est['shop1:value'][0][keep]
    stage, won = est['full:stage'][0][keep], est['full:won'][0][keep]
    n, K, W = stage.shape
    weight = np.array([float(r['eligible']) for r in roots])           # round decisions of the game it stands for
    ante = np.array([r['ante'] for r in roots])
    rows = np.arange(n)
    all_round = sum(r['eligible'] for r in screened)
    risky = sum(r['eligible'] for r in screened if 0 <= r['risk_cleared'] < RISK_WORLDS)
    again = clear[:, 0, :RISK_WORLDS].sum(1)
    same = int((again == np.array([r['risk_cleared'] for r in roots])).sum())
    print(f'=== round: {len(screened)} decisions screened in {G} games, {n} at risk and complete; '
          f'{100 * risky / max(all_round, 1):.1f}% of all round decisions are at risk, {risky / G:.1f} per game ===')
    print(f'the screening worlds repeat in the collection for {same} of {n} decisions')
    fail = 1. - clear[:, 0, :].mean(1)
    print(f"at-risk decisions: the policy's move fails the blind in {100 * fail.mean():.1f}% of worlds (all 24); "
          f"by ante: " + ', '.join(f'{k}: {int((ante == k).sum())}' for k in range(1, 9)))

    def judge(pick, held):
        g = stage[rows, pick][:, held].mean(1) - stage[:, 0, held].mean(1)
        gw = 100 * (won[rows, pick][:, held].mean(1) - won[:, 0, held].mean(1))
        gc = clear[rows, pick][:, held].mean(1) - clear[:, 0, held].mean(1)
        moved = pick != 0
        return dict(per_game=per_game(g * weight, G), per_game_win=per_game(gw * weight, G),
                    per_decision=float(g.mean()), per_decision_win=float(gw.mean()), switched=float(moved.mean()),
                    clear_gain=float(gc.mean()), better=float((gc[moved] > 0).mean()) if moved.any() else 0.,
                    worse=float((gc[moved] < 0).mean()) if moved.any() else 0.)

    report = dict(games=G, screened=len(screened), at_risk=n, share_at_risk=risky / max(all_round, 1),
                  at_risk_per_game=risky / G, screening_repeats=same)
    first = np.arange(RISK_WORLDS)
    q3 = judge(safety_pick(clear, value, K, first, 'value'), np.arange(RISK_WORLDS, W))
    print(f"\nQ3. the safety rule (top {K}, pick on worlds 0..{RISK_WORLDS - 1}, judged on {RISK_WORLDS}..{W - 1}): "
          f"blinds per game {text(q3['per_game'])}, win points per game {text(q3['per_game_win'], 2)}")
    print(f"    per at-risk decision: {q3['per_decision']:+.3f} blinds, {q3['per_decision_win']:+.2f} win points; switched "
          f"{100 * q3['switched']:.1f}%; of the switched, the blind is beaten more often in {100 * q3['better']:.0f}% and "
          f"less often in {100 * q3['worse']:.0f}%; chance to beat the blind {100 * q3['clear_gain']:+.1f} points")
    passed = bool(q3['per_game'][1] > 0.)
    print('Q3 verdict: the safety search ' + ('is installed' if passed else 'is NOT installed'))
    report['q3'] = dict(q3, passed=passed)

    held = np.arange(12, W)
    print(f'\nQ4. fewer candidates and worlds, all judged on worlds 12..{W - 1}; blinds per game')
    print('risk worlds | pick worlds | top k | rule | decisions | blinds per game | per decision | switched | better/worse')
    variants = {}
    for risk in (4, 8):
        at_risk = clear[:, 0, :risk].sum(1) < risk
        for used in (4, 8, 12):
            if used < risk:
                continue
            for top_k in (2, 3, 4, 8):
                if top_k > K:
                    continue
                for rule in ('clear+value', 'clear+order', 'value'):
                    worlds = np.arange(used)
                    pick = value_pick(value, top_k, worlds) if rule == 'value' else \
                        safety_pick(clear, value, top_k, worlds, rule.split('+')[1])
                    pick = np.where(at_risk, pick, 0)
                    r = judge(pick, held)
                    r['decisions'] = int(at_risk.sum())
                    r['jobs_per_game'] = float(((risk + (top_k - 1) * risk + top_k * (used - risk)) * weight)[at_risk].sum() / G)
                    variants[f'{risk}|{used}|{top_k}|{rule}'] = r
                    print(f"  {risk} | {used:2d} | {top_k} | {rule:11s} | {r['decisions']:4d} | {text(r['per_game'])} | "
                          f"{r['per_decision']:+.3f} | {100 * r['switched']:4.1f}% | {100 * r['better']:.0f}/{100 * r['worse']:.0f}")
    report['q4'] = variants
    if args.save:
        Path(args.save).write_text(json.dumps(report, indent=1), encoding='utf-8')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('build', 'round'):
        p = sub.add_parser(name)
        p.add_argument('--out', required=True, nargs='+', help='collected folders')
        p.add_argument('--draws', type=int, default=300, help='random splits of the worlds')
        p.add_argument('--save')
    args = parser.parse_args(argv)
    return build(args) if args.command == 'build' else round_(args)


if __name__ == '__main__':
    sys.exit(main())
