import importlib
import importlib.util

import pytest
import torch

from balatro_ai.ppo import gae


def batch(rewards, phases, *, values=None, next_values=None, terminated=None,
          truncated=None, valid=None, choices=None):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim == 1:
        r = r[:, None]
    shape = r.shape
    as_shape = lambda data, dtype: torch.as_tensor(data, dtype=dtype).reshape(shape)
    v = torch.zeros_like(r) if values is None else as_shape(values, torch.float32)
    nv = torch.cat((v[1:], torch.zeros_like(v[:1]))) if next_values is None else as_shape(next_values, torch.float32)
    meta = torch.zeros(r.numel(), 8)
    meta[:, 0] = torch.as_tensor(phases).reshape(-1)
    mask = torch.ones(r.numel(), 2, dtype=torch.bool)
    if choices is not None:
        mask[:, 1] = torch.as_tensor(choices).reshape(-1) > 1
    return dict(rewards=r, values=v, next_values=nv,
                terminated=torch.zeros(shape, dtype=torch.bool) if terminated is None else as_shape(terminated, torch.bool),
                truncated=torch.zeros(shape, dtype=torch.bool) if truncated is None else as_shape(truncated, torch.bool),
                valid=torch.ones(shape, dtype=torch.bool) if valid is None else as_shape(valid, torch.bool),
                obs={'meta':meta, 'mask':mask})


def compute(data, **cfg):
    assert importlib.util.find_spec('balatro_ai.credit') is not None, 'credit estimator is not implemented'
    return importlib.import_module('balatro_ai.credit').compute_advantages(
        data, dict(credit_assignment='macro', gamma=1., gae_lambda=.5, **cfg))


def test_macro_receives_all_tactical_rewards_and_mid_hand_tail_value():
    data = batch([0, 1, 2], [3, 1, 1], next_values=[0, 0, 5])
    advantage, target = compute(data)
    assert advantage[0, 0] == 8 and target[0, 0] == 8
    torch.testing.assert_close(advantage[1:, 0], torch.tensor([4.5, 7.]))
    # Inserting primitive zero-reward steps cannot add macro lambda decay.
    extended = batch([0, 0, 0, 1, 2], [3, 1, 1, 1, 1], next_values=[0, 0, 0, 0, 5])
    assert compute(extended)[0][0, 0] == 8


def test_rewards_between_macro_decisions_are_counted_once():
    data = batch([1, 2, 3, 4], [3, 1, 0, 1], values=[10, 20, 30, 40],
                 next_values=[20, 30, 40, 999], terminated=[0, 0, 0, 1])
    advantage, target = compute(data)
    torch.testing.assert_close(advantage[[0, 2], 0], torch.tensor([11.5, -23.]))
    torch.testing.assert_close(target[[0, 2], 0], torch.tensor([21.5, 7.]))


def test_macro_natural_terminal_never_bootstraps_from_the_autoreset_run():
    data = batch([0, -1, 0, 1], [3, 1, 3, 1],
                 next_values=[0, 1234, 0, 777], terminated=[0, 1, 0, 1])
    advantage, _ = compute(data)
    torch.testing.assert_close(advantage[[0, 2], 0], torch.tensor([-1., 1.]))


def test_macro_timeout_uses_final_observation_and_stops_its_trace():
    data = batch([.25, 100], [0, 0], next_values=[7, 999], truncated=[1, 0], terminated=[0, 1])
    advantage, _ = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([7.25, 100.]))


def test_censored_transition_splits_macro_chain_without_its_unknown_reward():
    data = batch([1, 1000, 2, 3], [3, 3, 3, 1], values=[10, 20, 30, 40],
                 next_values=[20, 30, 40, 5], valid=[1, 0, 1, 1])
    advantage, target = compute(data)
    torch.testing.assert_close(advantage[[0, 1, 2], 0], torch.tensor([11., 0., -20.]))
    assert target[1, 0] == data['values'][1, 0]


def test_multiple_lanes_keep_separate_terminals_and_bootstraps():
    data = batch([[0, 0], [1, 2], [7, 3]], [[3, 3], [1, 1], [3, 1]],
                 next_values=[[0, 0], [99, 0], [0, 5]],
                 terminated=[[0, 0], [1, 0], [1, 0]])
    advantage, _ = compute(data)
    torch.testing.assert_close(advantage[0], torch.tensor([1., 10.]))
    assert advantage[2, 0] == 7


@pytest.mark.parametrize('phase', [0, 1])
def test_uniform_phase_matches_ordinary_gae(phase):
    data = batch([1, 3, 2, 4], [phase]*4, values=[.5, .8, .2, .7],
                 next_values=[.8, .2, .7, .4], terminated=[0, 1, 0, 0])
    expected = gae(data['rewards'], data['values'], data['next_values'],
                   data['terminated'], data['truncated'], 1., .5, data['valid'])
    for actual, reference in zip(compute(data), expected):
        torch.testing.assert_close(actual, reference)


def test_forced_macro_screen_does_not_add_lambda_decay():
    data = batch([0, 0, 1], [3, 2, 3], choices=[2, 1, 2], terminated=[0, 0, 1])
    advantage, _ = compute(data)
    assert advantage[0, 0] == .5 and advantage[2, 0] == 1


def test_primitive_mode_is_unchanged_and_macro_requires_gamma_one():
    assert importlib.util.find_spec('balatro_ai.credit') is not None, 'credit estimator is not implemented'
    function = importlib.import_module('balatro_ai.credit').compute_advantages
    data = batch([0, 1], [3, 1], terminated=[0, 1])
    cfg = dict(credit_assignment='primitive', gamma=.9, gae_lambda=.7)
    expected = gae(data['rewards'], data['values'], data['next_values'],
                   data['terminated'], data['truncated'], .9, .7, data['valid'])
    for actual, reference in zip(function(data, cfg), expected):
        torch.testing.assert_close(actual, reference)
    with pytest.raises(ValueError, match='gamma'):
        function(data, {**cfg, 'credit_assignment':'macro'})
    with pytest.raises(ValueError, match='credit_assignment'):
        function(data, {**cfg, 'credit_assignment':'unknown'})


def test_macro_requires_phase_metadata_instead_of_guessing_the_head():
    data = batch([0, 1], [3, 1])
    del data['obs']['meta']
    with pytest.raises(ValueError, match='meta'):
        compute(data)
