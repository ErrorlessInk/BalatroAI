"""Reserved candidates for the plays and discards special jokers ask for (native option
``special_witnesses``; candidates.rs special_witnesses).

With the option on, a hand decision that holds such a joker and the cards for it always
offers the play or discard (counted where the action type is on offer at all: no discard
is offered once the discards are used up). With it off, Sixth Sense's lone 6 is offered far
less often, so the check can fail. Without such jokers the option changes nothing.
"""
import numpy as np
import pytest

from balatro_ai.env import LANE_ARRAYS, NativeEnv
from balatro_ai.evaluation_utils import DECKS
from balatro_ai.experiments.special_play_audit import DISCARD, PLAY, check, joker_ids

RECIPE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
              no_sales_between_rounds=True, money_columns=True)
NEEDS = {'j_sixth_sense': PLAY, 'j_trading': DISCARD, 'j_faceless': DISCARD, 'j_castle': DISCARD,
         'j_mail': DISCARD, 'j_hit_the_road': DISCARD}


def lanes(start_jokers, **options):
    try:
        return NativeEnv(num_envs=16, num_threads=4, seed=91, stakes=[1], decks=list(DECKS), max_steps=1500,
                         candidates=64, preview_budget=16, start_jokers=start_jokers, **RECIPE, **options)
    except TypeError:
        pytest.skip('this native module has no special_witnesses')


def walk(env, steps, visit=None):
    """A scripted rollout: mostly the best previewed play, else a random offered action. Each
    lane draws from its own generator per step, so lanes do not steer each other."""
    packet = env.reset()
    for step in range(steps):
        if visit is not None:
            visit(packet)
        cand, mask = packet['candidates'], packet['mask']
        actions = []
        for lane in range(len(mask)):
            rng = np.random.default_rng((4, lane, step))
            legal = np.flatnonzero(mask[lane])
            plays = legal[cand[lane, legal, 0] == PLAY]
            actions.append(int(plays[np.argmax(cand[lane, plays, 8])]) if len(plays) and rng.random() < .8
                           else int(rng.choice(legal)))
        packet = env.step(actions)
    return packet


def offered_share(key, steps=160, **options):
    ids = joker_ids()
    counts = dict(possible=0, offered=0)

    def visit(packet):
        cand, mask, meta, ent = packet['candidates'], packet['mask'], packet['meta'], packet['entities']
        for lane in range(len(mask)):
            if int(meta[lane, 0]) != 1:
                continue
            kinds = cand[lane, mask[lane].astype(bool), 0]
            if not (kinds == NEEDS[key]).any():
                continue
            holder = np.flatnonzero((ent[lane, :, 0] == 2) & (np.rint(ent[lane, :, 1]) == ids[key]))
            if not len(holder):
                continue
            result = check(key, ent[lane], cand[lane], mask[lane], int(holder[0]))
            if result is not None:
                counts['possible'] += 1
                counts['offered'] += result[1]

    walk(lanes([key], **options), steps, visit)
    assert counts['possible'] >= 30, counts
    return counts['offered'] / counts['possible']


@pytest.mark.parametrize('key', sorted(NEEDS))
def test_with_the_option_the_joker_s_action_is_always_offered(key):
    assert offered_share(key, special_witnesses=True) == 1.


def test_without_the_option_a_lone_six_is_often_missing():
    assert offered_share('j_sixth_sense', special_witnesses=False) < .5


def test_without_those_jokers_the_option_changes_nothing():
    """A lane that never holds one of the six jokers is the same lane with the option on or off
    (the scripted walk may buy one in a shop; such a lane may differ from then on)."""
    jokers = ['j_golden', 'j_todo_list', 'j_business']
    special = {joker_ids()[key] for key in NEEDS}
    seen = {}
    for flag in (False, True):
        frames = []
        walk(lanes(jokers, special_witnesses=flag), 120, lambda p: frames.append({k: p[k].copy() for k in LANE_ARRAYS if k in p}))
        seen[flag] = frames
    tainted = np.zeros(16, bool)
    compared = 0
    for a, b in zip(seen[False], seen[True]):
        for frame in (a, b):
            ent = frame['entities']
            tainted |= ((ent[:, :, 0] == 2) & np.isin(np.rint(ent[:, :, 1]), list(special))).any(1)
        clean = ~tainted
        for key in a:
            np.testing.assert_array_equal(a[key][clean], b[key][clean], err_msg=key)
        compared += int(clean.sum())
    assert compared >= 16 * 60
