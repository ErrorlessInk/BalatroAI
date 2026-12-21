"""Practice restarts and the public boundary of the schema-7 arithmetic.

Needs a native module with the practice options (the build after the first schema-7 one).
"""
import inspect

import numpy as np
import pytest

from balatro_ai.env import NativeEnv, encode_public


def _supports_practice():
    try:
        NativeEnv(num_envs=1, num_threads=1, practice_fraction=0.)
        return True
    except TypeError:
        return False


pytestmark = pytest.mark.skipif(not _supports_practice(), reason='native module has no practice options')


def drive(env, packet, steps, rng):
    episodes = []
    faults = 0
    for _ in range(steps):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        actions = np.zeros(len(mask), np.int64)
        for i in range(len(mask)):
            legal = np.flatnonzero(mask[i])
            kinds = cand[i, legal, 0]
            shown = legal[(kinds == 0) & (cand[i, legal, 7] > 0)]
            passive = legal[np.isin(kinds, (2, 4, 6, 7))]
            actions[i] = (shown[np.argmax(cand[i, shown, 8])] if len(shown) else
                          rng.choice(passive if len(passive) else legal))
        packet = env.step(actions)
        episodes.extend(packet['episodes'])
        faults += packet['stats']['refusals'] + packet['stats']['rebuild_errors']
    return packet, episodes, faults


def test_practice_restarts_resume_late_states_and_are_labelled():
    env = NativeEnv(num_envs=48, num_threads=4, seed=7, stakes=[1], decks=['b_red', 'b_blue', 'b_checkered'],
                    max_steps=1500, candidates=64, preview_budget=16, free_moves=False,
                    progress_reward_scale=.5, practice_fraction=.6, practice_min_ante=2)
    packet, episodes, faults = drive(env, env.reset(), 700, np.random.default_rng(1))
    assert faults == 0
    practice = [e for e in episodes if e['practice']]
    full = [e for e in episodes if not e['practice']]
    assert len(practice) > 10 and len(full) > 10
    # A practice episode begins with the bookkeeping of the saved state, at ante 2 or later.
    assert all(e['start_stage'] >= 3 and e['furthest_cleared'] >= e['start_stage'] for e in practice)
    assert all(e['max_ante'] >= 2 and e['rounds'] >= 1 for e in practice)
    assert all(e['start_stage'] == 0 for e in full)
    assert all(e['reason'] in ('win', 'loss') for e in episodes)


def test_practice_is_off_by_default_and_for_fixed_lanes():
    env = NativeEnv(num_envs=16, num_threads=2, seed=7, stakes=[1], decks=['b_red'], max_steps=1500,
                    candidates=64, preview_budget=16, free_moves=False)
    _, episodes, faults = drive(env, env.reset(), 300, np.random.default_rng(2))
    assert faults == 0 and episodes and not any(e['practice'] for e in episodes)


def test_practice_rewards_only_new_progress():
    env = NativeEnv(num_envs=32, num_threads=4, seed=11, stakes=[1], decks=['b_red', 'b_blue'], max_steps=1500,
                    candidates=64, preview_budget=16, free_moves=False, progress_reward_scale=.5,
                    practice_fraction=.9, practice_min_ante=2)
    packet = env.reset()
    rng = np.random.default_rng(3)
    totals = np.zeros(32)
    checked = 0
    for _ in range(900):
        before = packet['global'][:, 1111].copy()
        packet, episodes, _ = drive(env, packet, 1, rng)
        totals += packet['rewards']
        for e in episodes:
            i = e['env']
            if e['practice'] and e['reason'] == 'loss':
                # terminal -1, minus the start potential, plus progress beyond the saved stage only
                gained = (e['furthest_cleared'] - e['start_stage']) / 24
                assert totals[i] <= -1 + .5 * gained + 1e-4
                assert totals[i] >= -1.2 + .5 * gained - 1e-4
                checked += 1
            totals[i] = 0.
    assert checked > 5


def test_discard_lookahead_fills_consequence_columns_only_without_a_clearing_play():
    try:
        env = NativeEnv(num_envs=40, num_threads=4, seed=5, stakes=[1], decks=['b_red', 'b_blue', 'b_abandoned'],
                        max_steps=1500, candidates=64, preview_budget=16, free_moves=False,
                        exhaustive_preview=True, discard_samples=3)
    except TypeError:
        pytest.skip('native module has no discard lookahead')
    packet = env.reset()
    rng = np.random.default_rng(9)
    estimated = 0
    for _ in range(250):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        discards = mask & (cand[:, :, 0] == 1)
        flagged = discards & (cand[:, :, 47] > 0)
        assert not (mask & ~discards & (cand[:, :, 47] > 0)).any()
        assert (cand[:, :, 40][flagged] == 1).all() and np.isfinite(cand[:, :, 41:45]).all()
        assert (flagged.sum(1) <= 8).all()
        plays = mask & (cand[:, :, 0] == 0) & (cand[:, :, 7] > 0)
        clears = (plays & (cand[:, :, 10] >= 1)).any(1)
        assert not flagged[clears].any(), 'a discard was evaluated although a play clears the blind'
        estimated += int(flagged.sum())
        packet, _, faults = drive(env, packet, 1, rng)
        assert faults == 0
    assert estimated > 100


def test_must_use_removes_only_the_two_dominated_consumable_actions():
    def make(**options):
        return NativeEnv(num_envs=64, num_threads=4, seed=21, stakes=[1],
                         decks=['b_magic', 'b_ghost', 'b_zodiac', 'b_nebula', 'b_red'], max_steps=1500,
                         candidates=64, preview_budget=16, free_moves=False, **options)
    try:
        env = make(must_use=True)
    except TypeError:
        pytest.skip('native module has no must_use option')
    packet = env.reset()
    rng = np.random.default_rng(13)
    seen = dict(use=0, buy_use=0, sell=0, buy=0)
    for _ in range(500):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        kinds, target = cand[:, :, 0].astype(int), cand[:, :, 1].astype(int)
        for i in range(len(mask)):
            legal = mask[i]
            usable = set(target[i][legal & (kinds[i] == 11)].tolist())
            sold = set(target[i][legal & (kinds[i] == 10)].tolist())
            buy_use = set(target[i][legal & (kinds[i] == 22)].tolist())
            bought = set(target[i][legal & (kinds[i] == 8)].tolist())
            assert not usable & sold, 'a consumable that can be used now is offered for sale'
            assert not buy_use & bought, 'a shop consumable is offered both as buy and as buy-and-use'
            seen['use'] += len(usable)
            seen['buy_use'] += len(buy_use)
            seen['sell'] += len(sold)
            seen['buy'] += len(bought)
        # Random run-level play so shops, packs and held consumables all occur.
        actions = []
        for i in range(len(mask)):
            legal = np.flatnonzero(mask[i])
            shown = legal[(kinds[i, legal] == 0) & (cand[i, legal, 7] > 0)]
            actions.append(int(shown[np.argmax(cand[i, shown, 8])]) if len(shown) else int(rng.choice(legal)))
        packet = env.step(actions)
        assert packet['stats']['refusals'] == 0 and packet['stats']['rebuild_errors'] == 0
    # The rule bites (usable consumables occur) and ordinary buying and selling survive.
    assert seen['use'] > 20 and seen['buy_use'] > 20 and seen['buy'] > 100 and seen['sell'] > 5


def test_lookahead_inputs_depend_only_on_the_public_view():
    from jackdaw.core import Game
    from jackdaw.engine.actions import SelectBlind

    if 'options' not in inspect.signature(encode_public).parameters:
        pytest.skip('encode_public has no schema-7 options')
    original = Game.new('b_red', 1, 'HIDDENTEST7')
    for hidden_step in (False, True):
        if hidden_step:
            original.step(SelectBlind())
        edited = original.to_dict()
        edited['areas']['deck'].reverse()
        variant = Game.from_dict(edited)
        assert original.state_hash() != variant.state_hash()
        first, second = original.player_view(321), variant.player_view(321)
        assert first == second
        a, b = (encode_public(view, seed='SEPARATE7', offer_free_moves=False, exhaustive_preview=True,
                              lookahead_samples=4, discard_samples=3) for view in (first, second))
        for key in ('global', 'entities', 'candidates', 'mask'):
            np.testing.assert_array_equal(a[key], b[key])
        assert a['candidates'].shape[-1] in (48, 52)
    # The blind-select view carries a build strength; the hand view scores every offered play.
    assert a['candidates'][0, :, 46].sum() > 0
