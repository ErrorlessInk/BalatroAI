"""Special-joker starts (12-03): a training-only share of new runs starts with one joker of a pool.

The native part needs a module with the option (native-v8p5 or later).
"""
import json

import pytest

from balatro_ai.env import NativeEnv, curriculum_options, native_options

POOL = ['j_mail', 'j_luchador']


def _supports_special_starts():
    try:
        NativeEnv(num_envs=1, num_threads=1, special_start_fraction=0.)
        return True
    except TypeError:
        return False


def test_special_starts_reach_only_the_training_collector():
    on = dict(special_start_fraction=.1, special_start_pool=POOL, practice_fraction=0.)
    assert curriculum_options(on) == dict(special_start_fraction=.1, special_start_pool=POOL, practice_fraction=0.)
    assert curriculum_options(dict(special_start_fraction=0., special_start_pool=POOL)) == {}
    assert curriculum_options(dict(practice_fraction=0.)) == dict(practice_fraction=0.)
    assert 'special_start_fraction' not in native_options(on) and 'special_start_pool' not in native_options(on)


@pytest.mark.skipif(not _supports_special_starts(), reason='needs native-v8p5 or later')
def test_every_new_run_starts_with_a_pool_joker_at_share_one():
    env = NativeEnv(num_envs=8, num_threads=1, seed=3, stakes=[8], decks=['b_red'], free_moves=False,
                    special_start_fraction=1., special_start_pool=POOL)
    env.reset()
    for lane in range(8):
        view = env.inspect(lane)
        view = json.loads(view) if isinstance(view, str) else view
        assert [j['key'] for j in view['view']['jokers']] in ([k] for k in POOL)


@pytest.mark.skipif(not _supports_special_starts(), reason='needs native-v8p5 or later')
def test_a_pool_that_is_not_jokers_is_refused_at_once():
    with pytest.raises(ValueError, match='must name jokers'):
        NativeEnv(num_envs=1, num_threads=1, special_start_fraction=.1, special_start_pool=['c_fool'])
