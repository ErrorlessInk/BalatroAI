"""Test-time search over imagined worlds (balatro_ai/search_native.py; native-v8o or later)."""
import numpy as np
import pytest
import torch

balatro_native = pytest.importorskip('balatro_native')
if not hasattr(balatro_native.NativeBatch, 'imagine_from'):
    pytest.skip('this native module has no imagined lanes (native-v8o or later)', allow_module_level=True)

from balatro_ai.env import NativeEnv  # noqa: E402
from balatro_ai.model import ActorCritic  # noqa: E402
from balatro_ai.search_native import NativeSearch, SearchSettings  # noqa: E402

OPTIONS = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
               no_sales_between_rounds=True, money_columns=True, special_witnesses=True)
ENV = dict(stakes=[8], decks=['b_red'], max_steps=1500, candidates=64, preview_budget=16, **OPTIONS)
CONFIG = dict(progress_reward_scale=0.5, progress_reward_power=2.0, terminal_reward_scale=1.0)
KEYS = ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta')


def env(n, seed=3):
    return NativeEnv(num_envs=n, num_threads=2, seed=seed, **ENV)


def played(n=2, steps=6):
    """A playing env a few moves into its games (the first legal move each time)."""
    root = env(n)
    packet = root.reset_fixed([f'SRCH{i:04d}' for i in range(n)], [8] * n, ['b_red'] * n)
    for _ in range(steps):
        packet = root.step(np.asarray(packet['mask'], bool).argmax(1).tolist())
    return root, packet


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(5)
    return ActorCritic(env(1).spec(), width=32, layers=1, heads=2).eval()


def test_imagined_lanes_show_their_source_lanes_frames():
    root, packet = played()
    world = env(4, seed=9)
    world.reset()
    jobs = [(0, 0, 1), (0, 1, 2), (1, 2, 1), (1, 3, 5)]
    world.imagine_from(root, jobs)
    seen = world.observe()
    for src, dst, _ in jobs:
        for key in KEYS:
            assert np.array_equal(seen[key][dst], packet[key][src]), (src, dst, key)


def test_imagined_lanes_need_lanes_in_range():
    root, _ = played()
    world = env(2)
    world.reset()
    with pytest.raises(ValueError):
        world.imagine_from(root, [(5, 0, 1)])
    with pytest.raises(ValueError):
        world.imagine_from(root, [(0, 0, 1), (1, 0, 2)])


def test_a_search_leaves_the_playing_games_alone(model):
    root, packet = played()
    search = NativeSearch(model, CONFIG, ENV, roots=2, settings=SearchSettings(top_k=3, worlds=2, depth=3))
    logits = search.forward(packet)[0]
    search.act(root, packet, logits)
    again = root.observe()
    for key in KEYS:
        assert np.array_equal(again[key], packet[key]), key
    assert search.stats.searched == 2 and search.stats.world_steps > 0


def test_a_search_plays_one_of_the_policys_top_moves_and_is_repeatable(model):
    root, packet = played()
    choices = []
    for _ in range(2):
        search = NativeSearch(model, CONFIG, ENV, roots=2, settings=SearchSettings(top_k=3, worlds=2, depth=3, seed=4))
        logits = search.forward(packet)[0]
        actions = search.act(root, packet, logits)
        top = search.candidates(logits.float().numpy(), np.asarray(packet['mask'], bool))
        assert all(actions[i] in top[i] for i in range(2))
        choices.append(actions.tolist())
    assert choices[0] == choices[1], 'the same seed searched differently'


def test_no_search_where_the_policy_is_sure_or_has_no_choice(model):
    root, packet = played()
    search = NativeSearch(model, CONFIG, ENV, roots=2, settings=SearchSettings(top_k=3, worlds=2, depth=2, threshold=0.))
    logits = search.forward(packet)[0]
    actions = search.act(root, packet, logits)
    assert actions.tolist() == logits.argmax(-1).tolist()
    assert search.stats.searched == 0 and search.stats.decisions == 2
    live = np.array([False, False])
    search = NativeSearch(model, CONFIG, ENV, roots=2, settings=SearchSettings(top_k=3, worlds=2, depth=2))
    assert search.act(root, packet, logits, live=live).tolist() == logits.argmax(-1).tolist()
    assert search.stats.searched == 0


def test_an_unreachable_agreement_keeps_the_policys_move(model):
    root, packet = played()
    search = NativeSearch(model, CONFIG, ENV, roots=2, settings=SearchSettings(top_k=3, worlds=2, depth=2, agree=1.01))
    logits = search.forward(packet)[0]
    assert search.act(root, packet, logits).tolist() == logits.argmax(-1).tolist()
    assert search.stats.searched == 2 and search.stats.changed == 0


def test_win_leaves_score_between_zero_and_one(model):
    root, packet = played()
    search = NativeSearch(model, CONFIG, ENV, roots=2, settings=SearchSettings(top_k=2, worlds=2, depth=2, leaf='win'))
    p = search.world.observe()
    used = np.zeros(search.world.num_envs, bool)
    used[:4] = True
    search.world.imagine_from(root, [(0, j, j + 1) for j in range(4)])
    p = search.world.observe()
    scores = search._roll(p, np.asarray(p['mask'], bool).argmax(1), used)
    assert np.all((scores[:4] >= 0) & (scores[:4] <= 1))
    assert np.all(scores[4:] == 0)
