"""The switches the from-scratch ablation "no consequence numbers" uses (preprint plan, E1).

The full recipe shows the engine's own score of every offered play (columns 7-10, 13, 19 and
the exhaustive share 45/46), what a play pays (48/49), and the sampled what-ifs of run-level
actions and discards (40-44, 47, the income change 50/51). With

    exhaustive_preview=False, preview_budget=0, lookahead_samples=0, discard_samples=0

every one of these columns must be empty in every state, while the table keeps its width (52
columns with ``money_columns``, so the network is the same as the full arm's). What stays is
listed here too, because the paper has to say it: the hand type and scoring-card count of a
selection (17, 18, 20: what the game shows when cards are selected), a base estimate of a
play that ignores the jokers (14), and the public draw probabilities of a discard (32-39),
which no switch turns off.
"""

import numpy as np
import pytest

from balatro_ai.env import NativeEnv
from balatro_ai.evaluation_utils import DECKS

ENGINE_NUMBERS = [7, 8, 9, 10, 13, 19, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
FULL = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
            no_sales_between_rounds=True, money_columns=True, preview_budget=16)
NONE = dict(FULL, exhaustive_preview=False, lookahead_samples=0, discard_samples=0, preview_budget=0)


def lanes(options):
    try:
        return NativeEnv(num_envs=30, num_threads=4, seed=29, stakes=[1], decks=list(DECKS), max_steps=1500,
                         candidates=64, start_jokers=['j_golden', 'j_todo_list', 'j_business'], **options)
    except TypeError:
        pytest.skip('this native module has no money columns')


def rollout(env, steps=200):
    """Packets of a scripted rollout: at a hand mostly the play with the best column 14 (the
    sorting estimate both settings have), otherwise a random offered action. It wins blinds,
    so it reaches shops, packs and blind choices as well as hands and discards."""
    packet = env.reset()
    rng = np.random.default_rng(5)
    for _ in range(steps):
        yield packet
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        actions = []
        for i in range(len(mask)):
            legal = np.flatnonzero(mask[i])
            plays = legal[cand[i, legal, 0] == 0]
            if len(plays) and rng.random() < .8:
                actions.append(int(plays[np.argmax(cand[i, plays, 14])]))
            else:
                actions.append(int(rng.choice(legal)))
        packet = env.step(actions)


def test_without_consequences_no_engine_number_reaches_the_table():
    env = lanes(NONE)
    assert env.spec()['candidate_dim'] == 52
    kinds = set()
    for packet in rollout(env):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        offered = cand[mask]
        assert np.isfinite(offered).all()
        assert not offered[:, ENGINE_NUMBERS].any(), [c for c in ENGINE_NUMBERS if offered[:, c].any()]
        kinds.update(int(k) for k in np.unique(offered[:, 0]))
    # The rollout went through plays (0), discards (1), blind choices (2) and the shop (8 buys).
    assert {0, 1, 2, 8} <= kinds, kinds


def test_the_full_recipe_fills_those_columns_so_the_check_above_can_fail():
    filled = np.zeros(52, bool)
    for packet in rollout(lanes(FULL)):
        offered = packet['candidates'][packet['mask'].astype(bool)]
        filled |= (offered != 0).any(0)
    missing = [c for c in ENGINE_NUMBERS if not filled[c]]
    # 47 marks a discard what-if and needs discard_samples, which the main line does not use;
    # 19 needs a score both bounds certify, which random play may not meet.
    assert set(missing) <= {19, 47}, missing


def test_what_stays_without_consequences_is_the_listed_public_part():
    stays = np.zeros(52, bool)
    for packet in rollout(lanes(NONE)):
        offered = packet['candidates'][packet['mask'].astype(bool)]
        stays |= (offered != 0).any(0)
    assert stays[[14, 17, 20]].all()
    assert stays[32:40].any()
