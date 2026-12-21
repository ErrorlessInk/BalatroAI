"""Are the plays and discards that special jokers ask for among the offered candidates?

    python -m balatro_ai.experiments.special_play_audit [--lanes 32] [--steps 300] [--output file.json]

A hand decision offers at most 64 of its several hundred card actions (native candidates.rs:
the best of each hand type and size, a few draw and effect witnesses, the top plays and
discards by score, then by score down the list). Some jokers pay for an action that scores
nothing more, so a score-ordered list need not contain it:

  Sixth Sense     a lone 6 as the first hand of the round  -> a Spectral card
  DNA             a lone card as the first hand            -> a copy of it
  Mail-In Rebate  discarding the shown rank                -> $5 per card
  Castle          discarding the shown suit                -> +3 chips for good
  Hit the Road    discarding Jacks                         -> +0.5x mult for the round
  Trading Card    a single card as the first discard       -> $3, the card destroyed
  Faceless Joker  three or more face cards in one discard  -> $5

For each joker this plays games that start with it (white stake, a simple scripted policy)
and counts, over hand decisions where the action is possible: how often some offered action
does what the joker asks, and how often the complete one is offered (every matching card
in hand, up to five). It reads only the observation and the candidate rows. Nothing trains.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PLAY, DISCARD = 0, 1
FACES = {11, 12, 13}


def joker_ids():
    centers = json.loads((Path(__file__).resolve().parents[1] / 'data' / 'centers.json').read_text(encoding='utf-8'))
    return {c['key']: c['id'] + 1 for c in centers}


def hand_cards(ent):
    """(entity row, rank, suit) of the cards in hand."""
    rows = np.flatnonzero(ent[:, 0] == 1)
    return [(int(i), int(round(ent[i, 3] * 14)), int(round(ent[i, 4] * 4))) for i in rows]


def offered_card_actions(cand, mask):
    """(action type, set of entity rows) of every offered play and discard."""
    out = []
    for row in cand[mask.astype(bool)]:
        kind = int(row[0])
        if kind in (PLAY, DISCARD):
            out.append((kind, {int(x) for x in row[2:7] if x >= 0}))
    return out


def check(key, ent, cand, mask, joker_row):
    """None when the joker's action is impossible here, else (some offered, complete offered)."""
    hand = hand_cards(ent)
    actions = offered_card_actions(cand, mask)
    plays = [rows for kind, rows in actions if kind == PLAY]
    discards = [rows for kind, rows in actions if kind == DISCARD]
    by_row = {i: (rank, suit) for i, rank, suit in hand}
    if key == 'j_sixth_sense':
        sixes = {i for i, rank, _ in hand if rank == 6}
        if not sixes:
            return None
        ok = any(len(p) == 1 and p <= sixes for p in plays)
        return ok, ok
    if key == 'j_dna':
        if not hand:
            return None
        ok = any(len(p) == 1 for p in plays)
        return ok, ok
    if key == 'j_trading':
        if not hand:
            return None
        ok = any(len(d) == 1 for d in discards)
        return ok, ok
    if key in ('j_mail', 'j_castle', 'j_hit_the_road'):
        if key == 'j_hit_the_road':
            match = {i for i, rank, _ in hand if rank == 11}
        elif key == 'j_mail':
            target = int(round(ent[joker_row, 54] * 14))
            match = {i for i, rank, _ in hand if rank == target}
        else:
            target = int(round(ent[joker_row, 55] * 4))
            match = {i for i, _, suit in hand if suit == target}
        if not match:
            return None
        some = any(d & match for d in discards)
        need = min(len(match), 5)
        complete = any(len(d & match) >= need for d in discards)
        return some, complete
    if key == 'j_faceless':
        # A debuffed card is no face card to the game (Card:is_face), so Faceless does not count it.
        faces = {i for i, rank, _ in hand if rank in FACES and not ent[i, 6]}
        if len(faces) < 3:
            return None
        ok = any(len(d & faces) >= 3 for d in discards)
        return ok, ok
    raise KeyError(key)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lanes', type=int, default=32)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--jokers', nargs='+', default=['j_sixth_sense', 'j_dna', 'j_mail', 'j_castle', 'j_hit_the_road',
                                                         'j_trading', 'j_faceless'])
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    from balatro_ai.env import NativeEnv
    from balatro_ai.evaluation_utils import DECKS
    ids = joker_ids()
    recipe = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
                  no_sales_between_rounds=True, money_columns=True)
    report = {}
    for key in args.jokers:
        env = NativeEnv(num_envs=args.lanes, num_threads=8, seed=77, stakes=[1], decks=list(DECKS), max_steps=1500,
                        candidates=64, preview_budget=16, start_jokers=[key], **recipe)
        packet = env.reset()
        rng = np.random.default_rng(1)
        possible = some = complete = 0
        decisions = 0
        for _ in range(args.steps):
            cand, mask, meta, ent = packet['candidates'], packet['mask'], packet['meta'], packet['entities']
            actions = []
            for lane in range(len(mask)):
                legal = np.flatnonzero(mask[lane])
                if int(meta[lane, 0]) == 1:
                    decisions += 1
                    holder = np.flatnonzero((ent[lane, :, 0] == 2) & (np.rint(ent[lane, :, 1]) == ids[key]))
                    if len(holder):
                        result = check(key, ent[lane], cand[lane], mask[lane], int(holder[0]))
                        if result is not None:
                            possible += 1
                            some += result[0]
                            complete += result[1]
                plays = legal[cand[lane, legal, 0] == PLAY]
                if len(plays) and rng.random() < .8:
                    actions.append(int(plays[np.argmax(cand[lane, plays, 8])]))
                else:
                    actions.append(int(rng.choice(legal)))
            packet = env.step(actions)
        report[key] = dict(hand_decisions=decisions, possible=possible,
                           some_offered=some / possible if possible else None,
                           complete_offered=complete / possible if possible else None)
        print(f"{key:16s} possible at {possible:5d} hand decisions; something that does it offered "
              f"{100 * some / max(possible, 1):5.1f}%, the complete one {100 * complete / max(possible, 1):5.1f}%", flush=True)
        del env
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
