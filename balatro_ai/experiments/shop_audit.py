"""What is a frozen greedy policy offered in the shop, what could it have bought, and what did it buy?

    python -m balatro_ai.experiments.shop_audit --checkpoint <ckpt> --output <audit.json> [--stake 8] [--episodes 20]

Early shop decisions decide how far a run can go, and the result tables only show where it
ended. This follows every shop visit of fixed games through the public view: the money on
entering and leaving, the rerolls, and for each card, pack and voucher on offer whether the
money (and, for a joker, a free slot) was there at some decision of the visit and whether it
was bought. Jokers are grouped by what their text does (the effects table): multipliers,
jokers that grow, money makers, flat chips or mult, and the rest.

"Could buy" is deliberately simple: the price was at most the money held while the card was
on offer, and for a joker a slot was free. It does not know that a negative joker needs no
slot or that a consumable needs room, and it says nothing about whether buying was right.
Free reorder moves are masked as in ``death_audit``.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

GROUPS = ('jokers', 'boosters', 'vouchers')            # shop.jokers holds every card for sale
BUYS = {'BuyCard': 'jokers', 'BuyAndUse': 'jokers', 'OpenBooster': 'boosters', 'RedeemVoucher': 'vouchers'}
STICKERS = ('eternal', 'perishable', 'rental')
CLASSES = ('xmult', 'scaling', 'economy', 'flat', 'other')


def kind_of(group, key):
    if group == 'boosters':
        return 'pack'
    if group == 'vouchers':
        return 'voucher'
    key = key or ''
    return 'joker' if key.startswith('j_') else 'consumable' if key.startswith('c_') else 'card'


def joker_class(key):
    """The first that applies: a multiplier, something that grows, a money maker, flat chips or mult."""
    from balatro_ai.effects_table import JOKERS
    text = JOKERS.get(key)
    if not text:
        return 'other'
    for name, columns in (('xmult', ('xmult', 'g_xmult')), ('scaling', ('g_chips', 'g_mult')),
                          ('economy', ('dollars', 'g_dollars', 'g_value')), ('flat', ('chips', 'mult'))):
        if any(text.get(column) for column in columns):
            return name
    return 'other'


class Visits:
    """One game's shop visits, built from the public view and the chosen engine action at each shop decision."""

    def __init__(self):
        self.rows = []
        self.open = None

    def close(self):
        if self.open is not None:
            self.rows.append(self.open)
            self.open = None

    def finish(self):
        self.close()
        return self.rows

    def observe(self, view, action):
        game, held = view['game'], view['jokers']
        if self.open is None or self.open['round'] != game['round']:
            self.close()
            self.open = dict(round=game['round'], ante=game['ante'], money_in=game['dollars'], money_out=game['dollars'],
                             rerolls=0, sells=0, decisions=0, jokers_in=len(held), slots=game['joker_slots'], items={})
        visit = self.open
        visit['decisions'] += 1
        visit['money_out'] = game['dollars']
        spendable = game['dollars'] - game.get('bankrupt_at', 0)
        room = len(held) < game['joker_slots']
        for group in GROUPS:
            for card in view['shop'].get(group) or []:
                kind = kind_of(group, card['key'])
                item = visit['items'].setdefault(str(card['id']), dict(
                    key=card['key'], kind=kind, cost=card['cost'],
                    stickers=[name for name in STICKERS if (card.get('stickers') or {}).get(name)],
                    affordable=False, could_buy=False, bought=False))
                pays = card['cost'] <= spendable
                item['affordable'] = item['affordable'] or pays
                item['could_buy'] = item['could_buy'] or (pays and (kind != 'joker' or room))
        name = action[0]
        if name in BUYS:
            visit['items'][str(view['shop'][BUYS[name]][action[1]]['id'])]['bought'] = True
        elif name == 'Reroll':
            visit['rerolls'] += 1
        elif name == 'SellCard':
            visit['sells'] += 1
        elif name == 'NextRound':
            self.close()


def summarise(visits):
    def table():
        return collections.defaultdict(lambda: dict(offered=0, could_buy=0, bought=0))

    def count(row, item):
        row['offered'] += 1
        row['could_buy'] += int(item['could_buy'])
        row['bought'] += int(item['bought'])

    by_key, by_class, by_sticker, by_kind = table(), table(), table(), table()
    by_voucher = table()
    antes = collections.defaultdict(list)
    for visit in visits:
        antes[visit['ante']].append(visit)
        for item in visit['items'].values():
            count(by_kind[item['kind']], item)
            if item['kind'] == 'voucher':
                count(by_voucher[item['key']], item)
            if item['kind'] != 'joker':
                continue
            count(by_key[item['key']], item)
            count(by_class[joker_class(item['key'])], item)
            for sticker in item['stickers'] or ['plain']:
                count(by_sticker[sticker], item)
    by_ante = {}
    for ante, rows in sorted(antes.items()):
        jokers = [[i for i in v['items'].values() if i['kind'] == 'joker'] for v in rows]
        n = len(rows)
        by_ante[ante] = dict(
            visits=n, money_in=sum(v['money_in'] for v in rows) / n, money_out=sum(v['money_out'] for v in rows) / n,
            rerolls=sum(v['rerolls'] for v in rows) / n,
            jokers_bought=sum(sum(i['bought'] for i in js) for js in jokers) / n,
            # a joker the money and a slot were there for, still on the shelf when the visit ended
            left_a_joker=sum(any(i['could_buy'] and not i['bought'] for i in js) for js in jokers) / n,
            bought_nothing=sum(not any(i['bought'] for i in v['items'].values()) for v in rows) / n)
    return dict(by_key=dict(by_key), by_class=dict(by_class), by_sticker=dict(by_sticker), by_kind=dict(by_kind),
                by_voucher=dict(by_voucher), by_ante=by_ante)


def compact(visits):
    """One line of shopping: the share of its chances a group of visits took, by kind of card and by
    what a joker does. None where there was no chance at all."""
    summary = summarise(visits)

    def rate(row):
        return row['bought'] / row['could_buy'] if row and row['could_buy'] else None

    n = max(len(visits), 1)
    return dict(visits=len(visits), money_in=sum(v['money_in'] for v in visits) / n,
                money_out=sum(v['money_out'] for v in visits) / n, rerolls=sum(v['rerolls'] for v in visits) / n,
                **{f'buy_{kind}': rate(summary['by_kind'].get(kind)) for kind in ('joker', 'consumable', 'pack', 'voucher')},
                **{f'joker_{name}': rate(summary['by_class'].get(name)) for name in CLASSES})


def report_decks(by_deck):
    """The decks from the one that gets furthest to the one that gets least far."""
    def share(x):
        return '   - ' if x is None else f'{x:5.0%}'

    lines = ['by deck: blinds | money in -> out | rerolls | bought of its chances: jokers, consumables, packs, vouchers | '
             'jokers by class: xmult, scaling, economy, flat']
    for deck, row in sorted(by_deck.items(), key=lambda item: -item[1]['mean_stage']):
        lines.append(f"  {deck[2:]:10s} {row['mean_stage']:5.1f} | {row['money_in']:5.1f} -> {row['money_out']:5.1f} | {row['rerolls']:.2f} | "
                     + ' '.join(share(row[f'buy_{kind}']) for kind in ('joker', 'consumable', 'pack', 'voucher')) + ' | '
                     + ' '.join(share(row[f'joker_{name}']) for name in ('xmult', 'scaling', 'economy', 'flat')))
    return '\n'.join(lines)


def report(summary, top=30):
    def line(name, row):
        rate = row['bought'] / row['could_buy'] if row['could_buy'] else float('nan')
        return f"  {name:22s} offered {row['offered']:5d}  could buy {row['could_buy']:5d}  bought {row['bought']:5d}  = {rate:5.0%} of the chances"

    lines = ['by kind:'] + [line(k, summary['by_kind'][k]) for k in ('joker', 'consumable', 'pack', 'voucher', 'card') if k in summary['by_kind']]
    lines += ['jokers by what they do:'] + [line(k, summary['by_class'][k]) for k in CLASSES if k in summary['by_class']]
    lines += ['jokers by sticker:'] + [line(k, summary['by_sticker'][k]) for k in ('plain',) + STICKERS if k in summary['by_sticker']]
    lines += ['per ante: visits | money in -> out | rerolls | jokers bought | left a joker it could buy | bought nothing']
    for ante, row in summary['by_ante'].items():
        lines.append(f"  {ante}  {row['visits']:5d} | {row['money_in']:5.1f} -> {row['money_out']:5.1f} | {row['rerolls']:.2f} | "
                     f"{row['jokers_bought']:.2f} | {row['left_a_joker']:.0%} | {row['bought_nothing']:.0%}")
    keys = sorted(summary['by_key'].items(), key=lambda kv: -kv[1]['could_buy'])
    lines += [f'jokers with the most chances (class), top {top}:']
    lines += [line(f"{key} ({joker_class(key)})", row) for key, row in keys[:top]]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=20, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=53000)
    parser.add_argument('--stake', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    import numpy as np
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    ids = [(d, args.index_start + i) for d in DECKS for i in range(args.episodes)]
    n = len(ids)
    env = NativeEnv(num_envs=n, num_threads=args.threads, seed=880301, stakes=[args.stake], decks=list(DECKS),
                    max_steps=1500, candidates=64, preview_budget=16, **native_options(state['config']))
    p = env.reset_fixed([seed_for('validation', d, args.stake, i) for d, i in ids], [args.stake] * n, [d for d, _ in ids],
                        public_seeds=[public_seed_for('validation', d, args.stake, i) for d, i in ids])
    finished = np.zeros(n, bool)
    seen = [Visits() for _ in range(n)]
    stages = np.zeros(n, int)
    for _ in range(1502):
        if finished.all():
            break
        obs = to_tensors(p, args.device)
        with torch.inference_mode():
            logits = model(legacy_inputs(model, obs))[0].float()
            kinds = obs['candidates'][:, :, 0]
            keep = obs['mask'] & ~((kinds >= 15) & (kinds <= 20))
            keep = torch.where(keep.any(-1, keepdim=True), keep, obs['mask'])
            a = logits.masked_fill(~keep, -torch.inf).argmax(-1).cpu().numpy()
        for i in np.flatnonzero(~finished & (p['meta'][:, 0] == 3)):
            public = env.inspect(int(i))
            public = json.loads(public) if isinstance(public, str) else public
            seen[i].observe(public['view'], public['candidates'][int(a[i])]['engine_action'])
        p = env.step(a.tolist())
        for episode in p['episodes']:
            i = int(episode['env'])
            if not finished[i]:
                finished[i] = True
                stages[i] = int(episode['furthest_cleared'])
    games = [game.finish() for game in seen]
    visits = [visit for game in games for visit in game]
    summary = summarise(visits)
    by_deck = {}
    for deck in DECKS:
        lanes = [i for i, (d, _) in enumerate(ids) if d == deck]
        by_deck[deck] = dict(compact([visit for i in lanes for visit in games[i]]), games=len(lanes),
                             mean_stage=float(stages[lanes].mean()))
    result = dict(checkpoint=args.checkpoint, stake=args.stake, games=n, mean_stage=float(stages.mean()),
                  visits=len(visits), summary=summary, by_deck=by_deck)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    print(f"{n} games on stake {args.stake}, mean blinds beaten {stages.mean():.2f}, {len(visits)} shop visits")
    print(report(summary))
    print(report_decks(by_deck))
    return result


if __name__ == '__main__':
    main()
