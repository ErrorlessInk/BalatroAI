"""Where and why does a frozen greedy policy lose? Diagnostic over public views only.

Free reorder actions are masked (a paired intervention showed no loss of progress). For
every blind entered it records the requirement, the best previewed first-hand score and
the build; at the loss it records the shortfall and the final build.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for

SKIP_BLIND = 3              # candidate kind of "skip blind"
FREE_REORDERS = (15, 20)    # joker left/right, hand left/right, sort by rank/suit
# The engine's hand types in its own order; a play candidate's column 17 is 12 - that index.
HAND_NAMES = ['Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush', 'Four of a Kind', 'Full House',
              'Flush', 'Straight', 'Three of a Kind', 'Two Pair', 'Pair', 'High Card']


def hand_name(row):
    return HAND_NAMES[12 - int(row[17])]


def allowed(mask, kinds, ante, no_skip_ante=0):
    """The choices the audited policy may take: the legal ones, without free reorders and,
    while the ante is at most no_skip_ante, without skipping a blind. Where that leaves nothing,
    the legal mask stands."""
    keep = mask & ~((kinds >= FREE_REORDERS[0]) & (kinds <= FREE_REORDERS[1]))
    if no_skip_ante:
        keep = keep & ~((kinds == SKIP_BLIND) & (ante <= no_skip_ante).unsqueeze(-1))
    return torch.where(keep.any(-1, keepdim=True), keep, mask)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=24)
    parser.add_argument('--index-start', type=int, default=53000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--options', default='{}', help='JSON native options that replace the trained ones')
    parser.add_argument('--stake', type=int, default=1, help='stake the games are played on (1 white .. 8 gold)')
    parser.add_argument('--decks', nargs='+', choices=DECKS, default=list(DECKS),
                        help='decks to play (the same games as in a full audit for the same indexes)')
    parser.add_argument('--no-skip-ante', type=int, default=0,
                        help='an intervention: the policy may not skip a blind while the ante is at most this')
    parser.add_argument('--plays', action='store_true',
                        help='also record every play: its hand, its previewed score, the best previewed play '
                             'and the best previewed play of another hand')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    ids = [(d, args.index_start + i) for d in args.decks for i in range(args.episodes)]
    n = len(ids)
    env = NativeEnv(num_envs=n, num_threads=args.threads, seed=880301, stakes=[args.stake], decks=list(args.decks),
                    max_steps=1500, candidates=64, preview_budget=16,
                    **dict(native_options(state['config']), **json.loads(args.options)))
    p = env.reset_fixed([seed_for('validation', d, args.stake, i) for d, i in ids], [args.stake] * n, [d for d, _ in ids],
                        public_seeds=[public_seed_for('validation', d, args.stake, i) for d, i in ids])
    finished = np.zeros(n, bool)
    last = [None] * n
    blinds = [[] for _ in range(n)]
    cur = [None] * n
    econ = [[] for _ in range(n)]
    play_log = [[] for _ in range(n)]
    games = []
    for _ in range(1502):
        if finished.all():
            break
        obs = to_tensors(p, args.device)
        with torch.inference_mode():
            logits = model(legacy_inputs(model, obs))[0].float()
            ante = torch.as_tensor(np.array(p['meta'][:, 3]), device=logits.device)
            keep = allowed(obs['mask'], obs['candidates'][:, :, 0], ante, args.no_skip_ante)
            a = logits.masked_fill(~keep, -torch.inf).argmax(-1).cpu().numpy()
        cand, mask, meta = p['candidates'], p['mask'].astype(bool), p['meta']
        for i in np.flatnonzero(~finished):
            phase = int(meta[i, 0])
            if phase == 1:
                v = env.inspect(int(i))['view']
                key = (v['game']['ante'], v['game']['blind_on_deck'], v['game']['round'])
                plays = mask[i] & (cand[i, :, 0] == 0) & (cand[i, :, 7] > 0)
                best = float(np.expm1(cand[i, plays, 8].max())) if plays.any() else 0.
                if cur[i] is None or cur[i]['key'] != key:
                    cur[i] = dict(key=key, ante=v['game']['ante'], slot=v['game']['blind_on_deck'],
                                  blind=v['blind']['key'], need=v['blind']['chips'],
                                  hands=v['current_round']['hands_left'],
                                  discards=v['current_round']['discards_left'], first_best=best,
                                  njokers=len(v['jokers']), money=v['game']['dollars'])
                    blinds[i].append(cur[i])
                cur[i]['chips'] = v['game']['chips']
                cur[i]['last_best'] = best
                last[i] = v
                if args.plays and int(cand[i, a[i], 0]) == 0:
                    mine = hand_name(cand[i, a[i]])
                    shown = np.flatnonzero(plays)
                    score = lambda j: float(np.expm1(cand[i, j, 8]))  # noqa: E731
                    other = [j for j in shown if hand_name(cand[i, j]) != mine]
                    top = max(shown, key=score) if len(shown) else None
                    alt = max(other, key=score) if other else None
                    play_log[i].append(dict(
                        ante=v['game']['ante'], slot=v['game']['blind_on_deck'], need=v['blind']['chips'],
                        chips=v['game']['chips'], hands_left=v['current_round']['hands_left'], hand=mine,
                        score=score(a[i]) if cand[i, a[i], 7] > 0 else None,
                        best=score(top) if top is not None else None,
                        best_hand=hand_name(cand[i, top]) if top is not None else None,
                        best_other=score(alt) if alt is not None else None,
                        best_other_hand=hand_name(cand[i, alt]) if alt is not None else None,
                        jokers=[j['key'] for j in v['jokers']]))
            elif phase == 3 and int(cand[i, a[i], 0]) == 6:
                econ[i].append(float(meta[i, 5]))
        p = env.step(a.tolist())
        for e in p['episodes']:
            i = int(e['env'])
            if finished[i]:
                continue
            finished[i] = True
            v, b = last[i], cur[i]
            levels = {k: h['level'] for k, h in v['hands'].items()} if v else {}
            played = {k: h['played'] for k, h in v['hands'].items()} if v else {}
            top = max(played, key=played.get) if played else None
            games.append(dict(
                deck=ids[i][0], index=ids[i][1], won=bool(e['won']), ante=e['ante'], max_ante=e['max_ante'],
                stage=e['furthest_cleared'], steps=e['steps'],
                death_blind=b['blind'] if b else None, death_slot=b['slot'] if b else None,
                need=b['need'] if b else None, chips_before_last=b.get('chips') if b else None,
                last_best=b.get('last_best') if b else None,
                jokers=[j['key'] for j in v['jokers']] if v else [],
                editions=[j['edition'] for j in v['jokers']] if v else [],
                money=v['game']['dollars'] if v else None,
                max_level=max(levels.values()) if levels else None, top_hand=top,
                top_hand_level=levels.get(top) if top else None,
                top_hand_share=max(played.values()) / max(1, sum(played.values())) if played else None,
                hands={k: dict(played=played[k], level=levels[k]) for k in played},
                deck_cards=len(v['deck']) if v else None, vouchers=v.get('vouchers') if v else None,
                blinds=[{k: x[k] for k in ('ante', 'slot', 'blind', 'need', 'hands', 'first_best', 'money', 'njokers')}
                        for x in blinds[i]],
                shop_exit_money=econ[i], **(dict(plays=play_log[i]) if args.plays else {})))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(games, ensure_ascii=False), encoding='utf-8')
    lost = [d for d in games if not d['won'] and d['need']]
    print('games', len(games), 'wins', sum(d['won'] for d in games), 'mean stage', np.mean([d['stage'] for d in games]))
    where = collections.Counter((d['ante'], d['death_slot']) for d in lost)
    print('loss by (ante, slot):')
    for k in sorted(where):
        print('  ', k, where[k])
    print('loss blind keys:', collections.Counter(d['death_blind'] for d in lost).most_common(16))
    short = np.array([(d['chips_before_last'] + d['last_best']) / d['need'] for d in lost])
    print('at loss, (chips before last decision + best previewed play) / requirement: mean %.2f median %.2f p10 %.2f p90 %.2f'
          % (short.mean(), np.median(short), np.percentile(short, 10), np.percentile(short, 90)))
    print('at loss: jokers %.2f  money mean %.1f median %.1f  max hand level %.2f  top-hand level %.2f  top-hand share %.2f  deck %.1f'
          % (np.mean([len(d['jokers']) for d in lost]), np.mean([d['money'] for d in lost]),
             np.median([d['money'] for d in lost]), np.mean([d['max_level'] for d in lost]),
             np.mean([d['top_hand_level'] for d in lost]), np.mean([d['top_hand_share'] for d in lost]),
             np.mean([d['deck_cards'] for d in lost])))
    print('top hand at loss:', collections.Counter(d['top_hand'] for d in lost).most_common(8))
    print('jokers held at loss:', collections.Counter(j for d in lost for j in d['jokers']).most_common(40))
    print('editions at loss:', collections.Counter(str(x) for d in lost for x in d['editions']).most_common(6))
    print('voucher count at loss:', sorted(collections.Counter(len(d['vouchers'] or []) for d in lost).items()))
    rows = [b for d in games for b in d['blinds']]
    print('per blind entered: ante slot n | median first-best/need | P(first-best*hands >= need) | jokers | median money')
    for ante in range(1, 9):
        for slot in ('Small', 'Big', 'Boss'):
            r = [b for b in rows if b['ante'] == ante and b['slot'] == slot]
            if len(r) < 5:
                continue
            ratio = np.array([b['first_best'] / b['need'] for b in r])
            hands = np.array([max(b['hands'], 1) for b in r])
            print(f"  {ante} {slot:5s} {len(r):4d} | {np.median(ratio):.3f} | {np.mean(ratio * hands >= 1):.2f} | "
                  f"{np.mean([b['njokers'] for b in r]):.2f} | {np.median([b['money'] for b in r]):.0f}")
    money = np.array([m for d in games for m in d['shop_exit_money']])
    print('money when leaving the shop: mean %.1f median %.1f  share>=25 %.2f' % (money.mean(), np.median(money), (money >= 25).mean()))


if __name__ == '__main__':
    main()
