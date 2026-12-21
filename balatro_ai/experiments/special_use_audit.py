"""Does a frozen greedy policy use the jokers that pay for a discard or a lone card? (author 12-03 03:00:
"所以现在弃牌功能是修好了吧，之前好像不会")

    python -m balatro_ai.experiments.special_use_audit --checkpoint <ckpt> --output <audit.json>
        [--games 8] [--stake 8] [--threads 4]

special_play_audit asks whether the action such a joker pays for is among the offered candidates (it was not,
often, until special_witnesses, native-v8g); this asks whether the policy takes it:

  Mail-In Rebate  a discard with the rank shown this round      Castle          a discard with the shown suit
  Hit the Road    a discard with a Jack                          Faceless Joker  three or more face cards in one discard
  Trading Card    a lone card as the first discard of the round  Sixth Sense     a lone 6 as the first hand
  DNA             a lone card as the first hand

For each joker, games that start with it (start_jokers; every deck, --games fixed validation identities per deck
from --index-start), the checkpoint's own native options, greedy over the offered candidates with free reorder
moves masked (as shop_audit). At each hand decision where the joker is held (not debuffed) and its action can be
done (a matching card in hand, a discard left; first of the round where it says so), it reads the public view
and counts: the action offered, a discard chosen, the action done, and for a discard the chance a random discard
of the same size would have held a matching card (Mail-In, Castle, Hit the Road, Faceless), the rate without the
joker's reason. Also per round: the share of rounds where the joker paid at least once. Nothing trains.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

FACES = {'Jack', 'Queen', 'King'}
JOKERS = ('j_mail', 'j_castle', 'j_hit_the_road', 'j_faceless', 'j_trading', 'j_sixth_sense', 'j_dna')


def _visible(card):
    return not card.get('debuff') and not card.get('face_down')


def _matches(key, view):
    """Hand positions of the cards the joker counts, or None when it counts no single card."""
    hand, current = view['hand'], view['current_round']
    if key == 'j_mail':
        rank = (current.get('mail_card') or {}).get('rank')
        return {i for i, c in enumerate(hand) if _visible(c) and c.get('rank') == rank}
    if key == 'j_castle':
        suit = (current.get('castle_card') or {}).get('suit')
        return {i for i, c in enumerate(hand) if _visible(c) and c.get('suit') == suit}
    if key == 'j_hit_the_road':
        return {i for i, c in enumerate(hand) if _visible(c) and c.get('rank') == 'Jack'}
    if key == 'j_faceless':
        return {i for i, c in enumerate(hand) if _visible(c) and c.get('rank') in FACES}
    if key == 'j_sixth_sense':
        return {i for i, c in enumerate(hand) if _visible(c) and c.get('rank') == '6'}
    return None


def _possible(key, view, match):
    current = view['current_round']
    if key in ('j_mail', 'j_castle', 'j_hit_the_road', 'j_faceless', 'j_trading'):
        if current.get('discards_left', 0) <= 0 or not view['hand']:
            return False
        if key == 'j_trading':
            return current.get('discards_used', 0) == 0
        return len(match) >= (3 if key == 'j_faceless' else 1)
    if current.get('hands_left', 0) <= 0 or current.get('hands_played', 0) != 0 or not view['hand']:
        return False
    return key == 'j_dna' or bool(match)


def _does(key, action, match):
    name, cards = action[0], set(action[1] if len(action) > 1 and isinstance(action[1], list) else [])
    if key in ('j_mail', 'j_castle', 'j_hit_the_road'):
        return name == 'Discard' and bool(cards & match)
    if key == 'j_faceless':
        return name == 'Discard' and len(cards & match) >= 3
    if key == 'j_trading':
        return name == 'Discard' and len(cards) == 1
    if key == 'j_sixth_sense':
        return name == 'PlayHand' and len(cards) == 1 and cards <= match
    if key == 'j_dna':
        return name == 'PlayHand' and len(cards) == 1
    raise KeyError(key)


def _chance(key, size, hand, match):
    """The chance a discard of ``size`` cards drawn at random from the hand does what the joker asks."""
    m = len(match)
    if key in ('j_mail', 'j_castle', 'j_hit_the_road'):
        return 1 - comb(hand - m, size) / comb(hand, size)
    if key == 'j_faceless':
        return sum(comb(m, j) * comb(hand - m, size - j) for j in range(3, min(m, size) + 1)) / comb(hand, size)
    return None


def judge(key, view, chosen, offered):
    """None when the joker's action cannot be done at this hand decision; else what the policy chose:
    discard (a discard at all), does (the joker's action), offered (some offered action does it) and, for a
    chosen discard of the rank, suit or face jokers, chance (a random discard of that size would)."""
    match = _matches(key, view)
    if not _possible(key, view, match or set()):
        return None
    discard = chosen[0] == 'Discard'
    size = len(chosen[1]) if discard and len(chosen) > 1 and isinstance(chosen[1], list) else 0
    chance = _chance(key, size, len(view['hand']), match or set()) if discard and size else None
    return dict(discard=discard, does=_does(key, chosen, match or set()),
                offered=any(_does(key, action, match or set()) for action in offered), chance=chance)


class Tally:
    """Counts of judge() results; ``where`` names the round (lane, round) a decision belongs to."""

    def __init__(self):
        self.n = self.offered = self.discards = self.does = self.does_discards = 0
        self.chance = 0.0
        self.chances = 0
        self.rounds = {}

    def add(self, result, where):
        self.n += 1
        self.offered += result['offered']
        self.discards += result['discard']
        self.does += result['does']
        self.does_discards += result['does'] and result['discard']
        if result['chance'] is not None:
            self.chance += result['chance']
            self.chances += 1
        self.rounds[where] = self.rounds.get(where, False) or result['does']

    def row(self):
        def share(a, b):
            return a / b if b else None
        return dict(decisions=self.n, offered=share(self.offered, self.n), discarded=share(self.discards, self.n),
                    does=share(self.does, self.n), does_of_discards=share(self.does_discards, self.discards),
                    chance_of_discards=share(self.chance, self.chances), rounds=len(self.rounds),
                    rounds_paid=share(sum(self.rounds.values()), len(self.rounds)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--games', type=int, default=8, help='identities per deck, for each joker')
    parser.add_argument('--index-start', type=int, default=53000)
    parser.add_argument('--stake', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--jokers', nargs='+', default=list(JOKERS))
    args = parser.parse_args(argv)
    import numpy as np
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    ids = [(d, args.index_start + i) for d in DECKS for i in range(args.games)]
    n = len(ids)
    report = {}
    for key in args.jokers:
        env = NativeEnv(num_envs=n, num_threads=args.threads, seed=880302, stakes=[args.stake], decks=list(DECKS),
                        max_steps=1500, candidates=64, preview_budget=16, start_jokers=[key],
                        **native_options(state['config']))
        p = env.reset_fixed([seed_for('validation', d, args.stake, i) for d, i in ids], [args.stake] * n,
                            [d for d, _ in ids],
                            public_seeds=[public_seed_for('validation', d, args.stake, i) for d, i in ids])
        finished = np.zeros(n, bool)
        stages = np.zeros(n, int)
        tally = Tally()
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
            for i in np.flatnonzero(~finished & (p['meta'][:, 0] == 1)):
                public = env.inspect(int(i))
                public = json.loads(public) if isinstance(public, str) else public
                view = public['view']
                if not any(j.get('key') == key and not j.get('debuff') for j in view.get('jokers') or []):
                    continue
                legal = np.flatnonzero(p['mask'][i])
                offered = [public['candidates'][int(c)]['engine_action'] for c in legal if int(c) < len(public['candidates'])]
                result = judge(key, view, public['candidates'][int(a[i])]['engine_action'], offered)
                if result is not None:
                    tally.add(result, (int(i), view['game']['round']))
            p = env.step(a.tolist())
            for episode in p['episodes']:
                i = int(episode['env'])
                if not finished[i]:
                    finished[i] = True
                    stages[i] = int(episode['furthest_cleared'])
        report[key] = dict(tally.row(), games=n, mean_stage=float(stages.mean()))
        r = report[key]

        def pct(x):
            return '   - ' if x is None else f'{100 * x:5.1f}%'
        print(f"{key:15s} {r['decisions']:5d} decisions in {r['rounds']:4d} rounds | offered {pct(r['offered'])} | "
              f"discarded {pct(r['discarded'])} | did it {pct(r['does'])} | of its discards {pct(r['does_of_discards'])} "
              f"(random discard {pct(r['chance_of_discards'])}) | rounds paid {pct(r['rounds_paid'])} | "
              f"blinds {r['mean_stage']:.2f}", flush=True)
        del env
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(checkpoint=args.checkpoint, stake=args.stake, report=report),
                                            indent=1), encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
