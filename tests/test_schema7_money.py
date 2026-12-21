"""The money columns (native option ``money_columns``) seen from Python.

What they hold is tested in the native crate (``native/src/simulation.rs``, ``money_tests``);
here: off they stay empty, on they are filled, and nothing else in the table changes.
"""

import numpy as np
import pytest

from balatro_ai.env import NativeEnv
from balatro_ai.evaluation_utils import DECKS

MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
                no_sales_between_rounds=True)


def lanes(**options):
    return NativeEnv(num_envs=30, num_threads=4, seed=17, stakes=[1], decks=list(DECKS), max_steps=1500,
                     candidates=64, preview_budget=16, start_jokers=['j_golden', 'j_todo_list', 'j_business'],
                     **MAINLINE, **options)


def played(env, steps=150):
    """Packets of a scripted rollout: the best previewed play, else a random offered action."""
    packet = env.reset()
    rng = np.random.default_rng(3)
    for _ in range(steps):
        yield packet
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        actions = []
        for i in range(len(mask)):
            legal = np.flatnonzero(mask[i])
            plays = legal[(cand[i, legal, 0] == 0) & (cand[i, legal, 7] > 0)]
            actions.append(int(plays[np.argmax(cand[i, plays, 8])]) if len(plays) else int(rng.choice(legal)))
        packet = env.step(actions)


def test_the_money_columns_are_filled_only_with_the_option():
    try:
        on = lanes(money_columns=True)
    except TypeError:
        pytest.skip('this native module has no money columns')
    assert on.spec()['candidate_dim'] == 52
    off = lanes()
    paid = income = 0
    for a, b in zip(played(off), played(on)):
        assert not a['candidates'][:, :, 48:].any()
        # The scripted choices read columns 0, 7 and 8 only, so both rollouts play the same games.
        np.testing.assert_array_equal(a['candidates'][:, :, :48], b['candidates'][:, :, :48])
        np.testing.assert_array_equal(a['global'], b['global'])
        money = b['candidates'][:, :, 48:]
        assert np.isfinite(money).all() and (money[:, :, 0] <= money[:, :, 1]).all()
        paid += int((money[:, :, 1] > 0).sum())
        income += int((money[:, :, 3] > 0).sum())
        # The income change is shown with its flag and only on rows that carry a what-if.
        assert not (money[:, :, 2][money[:, :, 3] == 0] != 0).any()
        assert not (b['candidates'][:, :, 40][money[:, :, 3] > 0] == 0).any()
    assert paid > 100 and income > 100, (paid, income)
