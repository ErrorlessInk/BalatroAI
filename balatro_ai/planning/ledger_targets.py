"""What a searched decision is worth as a *training target* (read from a collected search ledger).

Decision-time search only needs the best candidate. A target for the network needs more: it says
how the probabilities of the searched moves should change, and a wrong target is trained in. This
module replays, on the ledger's shared worlds, three ways of turning a search into a target over the
searched moves S (the policy's move plus its challengers):

- ``hard``: all probability on the search's pick (the chosen-move target of expert iteration);
- ``soft``: prior x exp(clip(advantage / scale, -c, c)), renormalised over S, where the advantage
  of a move is its mean paired lead over the policy's move minus the prior-weighted mean lead (the
  clipped target of Muesli; moves that were not searched keep their probability, as with the
  "completed" values of Gumbel MuZero);
- ``shrunk``: the same with every lead first multiplied by t^2 / (t^2 + se^2), t = the spread of
  true leads (``--true-sd``) and se = the lead's standard error, so that a noisy lead moves little.

Each is judged on the worlds that were NOT used to build it:

- ``sampled``: the full result (furthest blind) of drawing the move from the target minus drawing
  it from the prior over S; this is how much the policy would gain at this decision if it moved
  all the way to the target;
- ``top``: the same for playing the target's most probable move instead of the prior's;
- ``moved``: the total variation distance between target and prior; ``flips``: how often the
  target's most probable move differs from the prior's;
- ``right``: of the hard picks that leave the policy's move, the share whose lead is still positive
  on the other worlds (same estimator), i.e. how often a hard label points the right way.
"""
from __future__ import annotations

import argparse

import numpy as np

from balatro_ai.planning.ledger_analysis import estimators, interval, load


def soft_target(prior, lead, se, scale, clip=1., true_sd=0.):
    """Target over the searched moves. prior [k] (sums to 1), lead [k] and se [k] (0 for the policy's move)."""
    lead = np.asarray(lead, float)
    if true_sd > 0:
        lead = lead * true_sd ** 2 / (true_sd ** 2 + np.asarray(se, float) ** 2)
    advantage = (lead - float((prior * lead).sum())) / scale
    target = prior * np.exp(np.clip(advantage, -clip, clip))
    return target / target.sum()


def replay(values, stage, probs, allowed, worlds, draws, scale, clip, true_sd, rng):
    """Per decision, averaged over random splits: dict of arrays [n] per target kind and measure."""
    n, K, W = values.shape
    kinds = ('hard', 'soft', 'shrunk')
    out = {k: {m: np.zeros(n) for m in ('sampled', 'top', 'moved', 'flips')} for k in kinds}
    right, switched = np.zeros(n), np.zeros(n)
    for _ in range(draws):
        perm = rng.permutation(W)
        a, b = perm[:worlds], perm[worlds:]
        for i in range(n):
            S = [0] + [c for c in range(1, K) if allowed[i, c]]
            if len(S) < 2:
                continue
            prior = probs[i, S] / probs[i, S].sum()
            diff = values[i, S][:, a] - values[i, 0, a]
            lead = diff.mean(1)
            se = diff.std(1, ddof=1) / np.sqrt(worlds) if worlds > 1 else np.zeros(len(S))
            truth = stage[i, S][:, b].mean(1)
            pick = int(lead.argmax()) if lead.max() > 0 else 0
            if pick:
                switched[i] += 1
                held_out = (values[i, S[pick], b] - values[i, 0, b]).mean()
                right[i] += held_out > 0
            targets = {'hard': np.eye(len(S))[pick],
                       'soft': soft_target(prior, lead, se, scale, clip),
                       'shrunk': soft_target(prior, lead, se, scale, clip, true_sd)}
            for k, t in targets.items():
                o = out[k]
                o['sampled'][i] += float(((t - prior) * truth).sum())
                o['top'][i] += truth[int(t.argmax())] - truth[int(prior.argmax())]
                o['moved'][i] += 0.5 * float(np.abs(t - prior).sum())
                o['flips'][i] += int(t.argmax()) != int(prior.argmax())
    for k in kinds:
        for m in out[k]:
            out[k][m] /= draws
    return out, right.sum() / max(switched.sum(), 1.), switched / draws


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, nargs='+', help='collected ledger folders')
    p.add_argument('--estimators', nargs='+', default=['shop1:value', 'depth1:value'])
    p.add_argument('--worlds', nargs='+', type=int, default=[2, 4, 8, 12])
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--p-min', type=float, default=0.02)
    p.add_argument('--p-top', type=float, default=0.9)
    p.add_argument('--max-ante', type=int, default=4)
    p.add_argument('--min-ante', type=int, default=1)
    p.add_argument('--scale', type=float, default=0.06, help='advantage scale of the soft target (value units)')
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--true-sd', type=float, default=0.06, help='spread of true leads, for the shrunk target')
    p.add_argument('--draws', type=int, default=200)
    args = p.parse_args(argv)
    rng = np.random.default_rng(5)
    roots, data, games = load(args.out, 'build')
    est = estimators(data)
    keep = np.isfinite(data['final'][:, 0, :, 0]).all(1)
    p_top = np.array([r['p_top'] for r in roots])
    ante = np.array([r['ante'] for r in roots])
    keep &= (p_top < args.p_top) & (ante <= args.max_ante) & (ante >= args.min_ante)
    roots = [r for r, k in zip(roots, keep) if k]
    stage = est['full:stage'][0][keep]
    n, K, W = stage.shape
    probs = np.zeros((n, K))
    for i, r in enumerate(roots):
        probs[i, :len(r['probs'])] = r['probs']
    ranks = np.arange(K)[None, :]
    print(f'{n} build decisions of {games} games (p_top < {args.p_top}, antes {args.min_ante}-{args.max_ante}); '
          f'top {args.top_k}, p_min {args.p_min}; soft target scale {args.scale}, clip {args.clip}, true sd {args.true_sd}')
    for name in args.estimators:
        values = est[name][0][keep]
        allowed = (ranks < args.top_k) & (ranks > 0) & (probs >= args.p_min) & np.isfinite(values).all(2)
        for worlds in args.worlds:
            out, right, switched = replay(values, stage, probs, allowed, worlds, args.draws, args.scale, args.clip,
                                          args.true_sd, rng)
            print(f'-- {name}, {worlds} worlds: the pick leaves the policy\'s move at {100 * switched.mean():.0f}% of '
                  f'decisions; of those, {100 * right:.0f}% still lead on the other worlds')
            for kind, o in out.items():
                s, t = interval(o['sampled']), interval(o['top'])
                print(f'   {kind:6s} sampled {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}] | top move {t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}] | '
                      f'moved {o["moved"].mean():.2f} | flips {100 * o["flips"].mean():.0f}%')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
