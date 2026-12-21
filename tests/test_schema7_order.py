"""The automatic joker order (native option ``auto_order``) seen from Python.

What it does to an order is tested in the native crate (``native/src/order.rs``); here:
switched off nothing changes, switched on whole games still run without a refused action.
"""

import numpy as np
import pytest

from balatro_ai.env import NATIVE_OPTION_KEYS, NativeEnv
from balatro_ai.evaluation_utils import DECKS
from balatro_ai.experiments.native_digest import rollout

pytestmark = pytest.mark.skipif('auto_order' not in NATIVE_OPTION_KEYS, reason='this build has no auto_order')
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4)



def test_switch_off_is_bit_identical_and_on_changes_the_table():
    off = rollout(full=True, **MAINLINE)
    # native-v7r gave 723269aa with these options. Since native-v7z4 (2026-11-26) a face-down hand
    # card under The Mark is taken for a face card, with no switch: of this rollout's 18,000
    # decisions 32 differ, all in rounds of The Mark (traced decision by decision against v7z3).
    assert off['digest'].startswith('db78bb73')
    explicit = rollout(full=True, auto_order=False, **MAINLINE)
    assert explicit['digest'] == off['digest']
    on = rollout(full=True, auto_order=True, **MAINLINE)
    assert on['digest'] != off['digest']


def test_games_finish_cleanly_with_the_helper_on():
    n = 60
    env = NativeEnv(num_envs=n, num_threads=4, seed=11, stakes=[1], decks=list(DECKS), max_steps=1500,
                    candidates=64, preview_budget=16, free_moves=False, exhaustive_preview=True,
                    lookahead_samples=2, auto_order=True)
    packet = env.reset()
    rng = np.random.default_rng(5)
    reasons = []
    for _ in range(400):
        mask = packet['mask'].astype(bool)
        packet = env.step([int(rng.choice(np.flatnonzero(mask[i]))) for i in range(n)])
        reasons += [episode['reason'] for episode in packet['episodes']]
    assert reasons and set(reasons) <= {'win', 'loss'}


def test_option_combinations_that_cannot_work_are_refused():
    """Review of 2026-11-26: feeding choices without the automatic order were silently never
    offered, and the automatic order next to the policy's own joker moves would undo them."""
    base = dict(num_envs=2, num_threads=1, seed=1, stakes=[1], decks=['b_red'], max_steps=1500, candidates=64, preview_budget=16)
    with pytest.raises(ValueError, match='order_choices'):
        NativeEnv(**base, **MAINLINE, order_choices=True)
    with pytest.raises(ValueError, match='free_moves'):
        NativeEnv(**base, exhaustive_preview=True, lookahead_samples=4, free_moves=True, auto_order=True)
    NativeEnv(**base, **MAINLINE, auto_order=True, order_choices=True)
