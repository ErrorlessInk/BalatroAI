"""Hand-derived traces for the public free-reorder credit intervention."""
import pytest
import torch

from balatro_ai.credit import compute_advantages


def batch(rewards, types, flags, *, values=None, next_values=None, terminated=None,
          truncated=None, valid=None, choices=None):
    """Use the collector's time-major flattened candidate/action tapes."""
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.ndim == 1:
        rewards = rewards[:, None]
    shape = rewards.shape
    count = rewards.numel()
    shaped = lambda data, dtype: torch.as_tensor(data, dtype=dtype).reshape(shape)
    values = torch.zeros_like(rewards) if values is None else shaped(values, torch.float32)
    next_values = (torch.cat((values[1:], torch.zeros_like(values[:1])))
                   if next_values is None else shaped(next_values, torch.float32))
    actions = 1 + torch.arange(count) % 2
    candidates = torch.zeros(count, 3, 40)
    # An unselected reorder must not exempt the selected ordinary decision.
    candidates[:, 0, 0] = 15
    candidates[:, 0, 15] = 1
    candidates[torch.arange(count), actions, 0] = torch.as_tensor(types).float().reshape(-1)
    candidates[torch.arange(count), actions, 15] = torch.as_tensor(flags).float().reshape(-1)
    mask = torch.ones(count, 3, dtype=torch.bool)
    if choices is not None:
        forced = torch.as_tensor(choices).reshape(-1) == 1
        mask[forced] = False
        mask[torch.arange(count), actions] = True
    return dict(rewards=rewards, values=values, next_values=next_values,
                terminated=torch.zeros(shape, dtype=torch.bool) if terminated is None else shaped(terminated, torch.bool),
                truncated=torch.zeros(shape, dtype=torch.bool) if truncated is None else shaped(truncated, torch.bool),
                valid=torch.ones(shape, dtype=torch.bool) if valid is None else shaped(valid, torch.bool),
                actions=actions, obs={'candidates': candidates, 'mask': mask})


def compute(data, **config):
    return compute_advantages(data, dict(credit_assignment='free_reorder', gamma=1.,
                                         gae_lambda=.5, **config))


def test_free_sequence_cancels_interior_values_without_changing_actor_samples():
    data = batch([0, 0, 0, 8], [0, 15, 20, 0], [0, 1, 1, 0],
                 values=[2, 5, 7, 11], next_values=[5, 7, 11, 1234],
                 terminated=[0, 0, 0, 1])
    original = {key: value.clone() for key, value in data['obs'].items()}
    advantage, returns = compute(data)
    # Deltas are [3, 2, 4, -3]; only the two reorder links use lambda=1.
    torch.testing.assert_close(advantage[:, 0], torch.tensor([4.5, 3., 1., -3.]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([6.5, 8., 8., 8.]))
    assert advantage.shape == data['rewards'].shape
    for key, value in original.items():
        torch.testing.assert_close(data['obs'][key], value, rtol=0, atol=0)


@pytest.mark.parametrize(('kind', 'flag', 'initial'), [
    (15, 1, 4), (16, 1, 4), (17, 1, 4), (18, 1, 4), (19, 1, 4), (20, 1, 4),
    (14, 1, 2), (21, 1, 2), (15.5, 1, 2), (15, 0, 2), (15, -1, 2), (0, 1, 2),
])
def test_exemption_requires_exact_selected_reorder_type_and_positive_free_flag(kind, flag, initial):
    data = batch([0, 0, 4], [kind, 15, 0], [flag, 1, 0], terminated=[0, 0, 1])
    advantage, returns = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([float(initial), 4., 4.]))
    torch.testing.assert_close(returns, advantage)


def test_ordinary_zero_reward_and_forced_screens_keep_lambda_decay():
    data = batch([0, 0, 1], [0, 2, 0], [0, 0, 0], choices=[3, 1, 3],
                 terminated=[0, 0, 1])
    advantage, _ = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([.25, .5, 1.]))


def test_free_classification_does_not_depend_on_observed_reward():
    data = batch([2, 3], [15, 0], [1, 0], terminated=[0, 1])
    advantage, _ = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([5., 3.]))


def test_natural_terminal_cannot_carry_autoreset_values_or_next_run_rewards():
    data = batch([0, -1, 0, 1], [15, 0, 20, 0], [1, 0, 1, 0],
                 values=[2, 4, 8, 16], next_values=[4, 1234, 16, 777],
                 terminated=[0, 1, 0, 1])
    advantage, returns = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([-3., -5., -7., -15.]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([-1., -1., 1., 1.]))


def test_timeout_bootstraps_final_state_and_stops_the_free_trace():
    data = batch([.25, 100], [15, 0], [1, 0], values=[1, 2], next_values=[7, 999],
                 truncated=[1, 0], terminated=[0, 1])
    advantage, returns = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([6.25, 98.]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([7.25, 100.]))


def test_invalid_free_transition_splits_trace_and_excludes_its_unknown_reward():
    data = batch([1, 1000, 2, 3], [15, 15, 20, 15], [1, 1, 1, 1],
                 values=[10, 20, 30, 40], next_values=[20, 30, 40, 5], valid=[1, 0, 1, 1])
    advantage, returns = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([11., 0., -20., -32.]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([21., 20., 10., 8.]))


def test_all_free_rollout_tail_uses_only_actual_final_public_value():
    data = batch([0, 0, 0], [15, 18, 20], [1, 1, 1],
                 values=[1, 4, -2], next_values=[4, -2, 7])
    advantage, returns = compute(data)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([6., 3., 9.]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([7., 7., 7.]))


def test_flattened_collector_tapes_keep_lanes_and_boundaries_separate():
    data = batch([[0, 0], [1, 2], [7, 3]], [[15, 0], [0, 15], [20, 0]],
                 [[1, 0], [0, 1], [1, 0]], next_values=[[0, 0], [99, 0], [0, 5]],
                 terminated=[[0, 0], [1, 0], [1, 0]])
    advantage, returns = compute(data)
    expected = torch.tensor([[1., 5.], [1., 10.], [7., 8.]])
    torch.testing.assert_close(advantage, expected)
    torch.testing.assert_close(returns, expected)


def test_no_free_reorders_matches_primitive_exactly_at_every_boundary():
    data = batch([[1, 2], [3, 4], [5, 6], [7, 8]], [[0, 1], [2, 3], [4, 5], [6, 7]],
                 [[0, 0]] * 4, values=[[.5, .8], [1.5, -.3], [2.2, 5.1], [4.7, -1.]],
                 next_values=[[1.5, -.3], [999, 5.1], [4.7, -1.], [2.1, 8.]],
                 terminated=[[0, 0], [1, 0], [0, 0], [0, 1]],
                 truncated=[[0, 0], [0, 0], [1, 0], [0, 0]],
                 valid=[[1, 1], [1, 0], [1, 1], [1, 1]])
    expected = compute_advantages(data, dict(credit_assignment='primitive', gamma=1., gae_lambda=.5))
    for actual, reference in zip(compute(data), expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_free_reorder_requires_gamma_one():
    data = batch([0, 1], [15, 0], [1, 0], terminated=[0, 1])
    with pytest.raises(ValueError, match='gamma'):
        compute_advantages(data, dict(credit_assignment='free_reorder', gamma=.9, gae_lambda=.5))
