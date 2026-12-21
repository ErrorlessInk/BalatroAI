"""Print what-if arithmetic next to the public shop it describes (manual sanity check)."""
from __future__ import annotations

import sys

import numpy as np

from balatro_ai.env import NativeEnv
from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for

NAMES = ('PlayHand Discard SelectBlind SkipBlind CashOut Reroll NextRound SkipPack BuyCard SellJoker SellConsumable '
         'UseConsumable RedeemVoucher OpenBooster PickPackCard SwapJokersLeft SwapJokersRight SwapHandLeft '
         'SwapHandRight SortHandRank SortHandSuit RerollBoss BuyAndUse').split()


def main(shown=12, n=45, steps=260):
    ids = [(DECKS[i % len(DECKS)], 72000 + i) for i in range(n)]
    env = NativeEnv(num_envs=n, num_threads=4, seed=880301, stakes=[1], decks=list(DECKS), max_steps=1500,
                    candidates=64, preview_budget=16, free_moves=False, exhaustive_preview=True, lookahead_samples=4)
    packet = env.reset_fixed([seed_for('validation', d, 1, i) for d, i in ids], [1] * n, [d for d, _ in ids],
                             public_seeds=[public_seed_for('validation', d, 1, i) for d, i in ids])
    rng = np.random.default_rng(2)
    printed = 0
    deltas = {}
    for step in range(steps):
        cand, mask, meta = packet['candidates'], packet['mask'].astype(bool), packet['meta']
        actions = np.zeros(n, np.int64)
        for i in range(n):
            legal = np.flatnonzero(mask[i])
            kinds = cand[i, legal, 0].astype(int)
            shown_plays = legal[(kinds == 0) & (cand[i, legal, 7] > 0)]
            if len(shown_plays):
                actions[i] = shown_plays[np.argmax(cand[i, shown_plays, 8])]
            else:
                # Shop heuristic for this check only: take the best positive what-if, else move on.
                valid = legal[(cand[i, legal, 40] > 0) & np.isin(kinds, (8, 11, 14, 22))]
                best = valid[np.argmax(cand[i, valid, 41])] if len(valid) else None
                if best is not None and cand[i, best, 41] > 0.02:
                    actions[i] = best
                else:
                    passive = legal[np.isin(kinds, (2, 4, 6, 7))]
                    actions[i] = rng.choice(passive if len(passive) else legal)
            for j in legal[cand[i, legal, 40] > 0]:
                deltas.setdefault(NAMES[int(cand[i, j, 0])], []).append(float(cand[i, j, 41]))
            if printed < shown and int(meta[i, 0]) == 3 and int(meta[i, 3]) >= 2 and step % 7 == 0:
                view = env.inspect(i)
                v = view['view']
                g = packet['global'][i]
                print(f"\n=== ante {v['game']['ante']} ${v['game']['dollars']} deck {v['run']['back']}  jokers: "
                      f"{[j['key'] for j in v['jokers']]}")
                levels = {k: h['level'] for k, h in v['hands'].items() if h['level'] > 1}
                print(f"    hand levels>1: {levels}  most played: {v['game']['most_played_hand']}")
                print(f"    baseline: valid {g[1171]:.0f}  ln(1+score) {12*g[1172]:.2f}  one-hand cover {4*g[1173]:+.2f}  "
                      f"all-hands cover {4*g[1174]:+.2f}  clear share {g[1175]:.2f}")
                for j in legal:
                    c = view['candidates'][j]
                    kind = int(cand[i, j, 0])
                    if kind in (8, 9, 11, 12, 22):
                        zone = {8: v['shop']['jokers'], 9: v['jokers'], 11: v['consumables'],
                                12: v['shop']['vouchers'], 22: v['shop']['jokers']}[kind]
                        item = zone[c['entity_target']]
                        tag = f"{item['key']} (${item.get('cost')})"
                    else:
                        tag = ''
                    if cand[i, j, 40] > 0:
                        print(f"    {NAMES[kind]:14s} {tag:28s} delta ln score {cand[i, j, 41]:+.3f}  "
                              f"one-hand cover {4*cand[i, j, 42]:+.2f}  clear {cand[i, j, 44]:.2f}")
                    else:
                        print(f"    {NAMES[kind]:14s} {tag:28s} (no what-if)")
                printed += 1
        packet = env.step(actions)
    print('\nmean delta by action type:')
    for name, values in sorted(deltas.items()):
        values = np.array(values)
        print(f"  {name:14s} n {len(values):5d}  mean {values.mean():+.3f}  share>0.02 {np.mean(values > .02):.2f}  "
              f"share<-0.02 {np.mean(values < -.02):.2f}  min {values.min():+.2f}  max {values.max():+.2f}")
    stats = packet['stats']
    print('faults in last step:', {k: stats[k] for k in ('refusals', 'rebuild_errors', 'overflows')})


if __name__ == '__main__':
    main(*(int(x) for x in sys.argv[1:]))
