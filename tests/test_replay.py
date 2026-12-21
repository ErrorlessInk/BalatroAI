"""Lost-seed replay: a share of resets plays a seed the lane lost again, from its first blind.

The native part needs a module with the replay options (native-v8j or later).
"""
import numpy as np
import pytest

from balatro_ai.env import NativeEnv, curriculum_options
from balatro_ai.train import add_episode, empty_summary


def _supports_replay():
    try:
        NativeEnv(num_envs=1, num_threads=1, replay_fraction=0.)
        return True
    except TypeError:
        return False


def drive(env, packet, steps, rng):
    """Greedy on previewed plays, random among passive choices (as in test_schema7_practice)."""
    episodes, faults = [], 0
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


def test_replay_options_reach_the_engine_only_when_switched_on():
    assert curriculum_options(dict(replay_fraction=0., replay_wins=3, practice_fraction=0.)) == dict(practice_fraction=0.)
    assert curriculum_options(dict(lr=1e-4)) == {}
    assert curriculum_options(dict(replay_fraction=.3, replay_wins=3)) == dict(replay_fraction=.3, replay_wins=3)
    assert curriculum_options(dict(replay_fraction=.3)) == dict(replay_fraction=.3)


def test_replayed_games_are_counted_apart_from_full_runs():
    summary = empty_summary()
    base = dict(stake=8, deck='b_red', ante=4, max_ante=4, furthest_cleared=10, practice=False, start_stage=0)
    add_episode(summary, dict(base, won=False, reason='loss', replay=False))
    add_episode(summary, dict(base, won=True, reason='win', replay=True))
    add_episode(summary, dict(base, won=False, reason='loss', replay=True))
    add_episode(summary, dict(base, won=False, reason='step_limit', replay=True))
    assert (summary['episodes'], summary['wins'], summary['attempts']) == (1, 0, 1)
    assert summary['replay'] == dict(episodes=2, wins=1, censored=1)


@pytest.mark.skipif(not _supports_replay(), reason='native module has no replay options')
def test_lanes_replay_lost_seeds_from_the_first_blind():
    env = NativeEnv(num_envs=48, num_threads=4, seed=7, stakes=[8], decks=['b_red', 'b_blue', 'b_checkered'],
                    max_steps=1500, candidates=64, preview_budget=16, free_moves=False,
                    progress_reward_scale=.5, replay_fraction=.6)
    _, episodes, faults = drive(env, env.reset(), 700, np.random.default_rng(1))
    assert faults == 0
    replays = [e for e in episodes if e['replay']]
    full = [e for e in episodes if not e['replay']]
    assert len(replays) > 10 and len(full) > 10
    assert not any(e['practice'] for e in episodes)
    assert all(e['start_stage'] == 0 for e in replays)
    assert all(e['reason'] in ('win', 'loss') for e in episodes)


@pytest.mark.skipif(not _supports_replay(), reason='native module has no replay options')
def test_replay_is_off_by_default():
    env = NativeEnv(num_envs=16, num_threads=2, seed=7, stakes=[8], decks=['b_red'], max_steps=1500,
                    candidates=64, preview_budget=16, free_moves=False)
    _, episodes, faults = drive(env, env.reset(), 300, np.random.default_rng(2))
    assert faults == 0 and episodes and not any(e['replay'] for e in episodes)


@pytest.mark.skipif(not _supports_replay(), reason='native module has no replay options')
def test_the_engine_refuses_a_replay_share_out_of_range():
    for bad in (dict(replay_fraction=1.), dict(replay_fraction=-.1), dict(replay_fraction=.3, replay_wins=0)):
        with pytest.raises(Exception):
            NativeEnv(num_envs=1, num_threads=1, **bad)
