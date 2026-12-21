"""Display win heads (author 12-04, scheme A): win probability now, and after each move before the luck lands.

Both read detached features and are clipped on their own, so they never change play: the policy, value and
win outputs, and every other trained weight, are the same with or without them (ESPER / Dichotomy of Control:
a step's change = what the choice did + what the draw did; the heads measure both, the policy is not touched)."""
import warnings

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import display_targets, optimize, running_at_end
from tests.test_learner_rows import SPEC, rollout

NAN = float('nan')


def model_pair(seed=0):
    torch.manual_seed(seed)
    shown = ActorCritic(SPEC, width=32, layers=2, heads=4, display_heads=True)
    plain = ActorCritic(SPEC, width=32, layers=2, heads=4)
    plain.load_state_dict({k: v for k, v in shown.state_dict().items() if not k.startswith('display_')})
    return shown, plain


def test_the_heads_leave_every_play_output_unchanged():
    obs, _ = rollout()
    shown, plain = model_pair()
    for a, b in zip(shown(obs), plain(obs)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    out = shown(obs, display=True)
    assert len(out) == 5
    for a, b in zip(out[:3], plain(obs)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    state, action = out[3:]
    assert state.shape == (len(obs['mask']),) and action.shape == obs['mask'].shape
    assert torch.isinf(action[~obs['mask']]).all() and torch.isfinite(action[obs['mask']]).all()
    torch.testing.assert_close(shown.display_state_logits(obs), state)


def test_asking_a_model_without_heads_is_refused():
    obs, _ = rollout()
    with pytest.raises(ValueError):
        ActorCritic(SPEC, width=32, layers=1, heads=4)(obs, display=True)


def test_no_gradient_of_the_heads_reaches_a_shared_weight():
    obs, _ = rollout()
    shown, _ = model_pair()
    state, action = shown(obs, display=True)[3:]
    (state.sum() + action.masked_fill(~obs['mask'], 0).sum()).backward()
    for name, p in shown.named_parameters():
        if name.startswith('display_'):
            assert p.grad is not None and p.grad.abs().sum() > 0, name
        else:
            assert p.grad is None or not p.grad.any(), name


def test_runs_still_going_at_the_rollouts_end_are_found():
    ended = torch.tensor([[False, False], [False, True], [True, False], [False, False]])
    assert running_at_end(ended).tolist() == [[False, False], [False, False], [False, True], [True, True]]


def test_labels_are_outcomes_then_the_bootstrap_and_step_limit_runs_stay_unknown():
    outcomes = torch.tensor([[1., NAN, 0.], [1., NAN, 0.], [NAN, NAN, NAN], [NAN, NAN, NAN]])
    ended = torch.tensor([[False, False, False], [True, True, True], [False, False, False], [False, False, False]])
    # lane 0 won at t=1, lane 1 was cut by the step limit at t=1 (no label), lane 2 lost at t=1;
    # all three are still going at the end, where the state head says 0.3, 0.6, 0.9.
    got = display_targets(outcomes, ended, torch.tensor([.3, .6, .9]))
    want = torch.tensor([[1., NAN, 0.], [1., NAN, 0.], [.3, .6, .9], [.3, .6, .9]])
    torch.testing.assert_close(got, want, equal_nan=True)
    no_bootstrap = display_targets(outcomes, ended, None)
    assert no_bootstrap[2:].isnan().all()


def train(display_coef, seed=3):
    obs, keep = rollout()
    shown, _ = model_pair(seed)
    n = len(keep)
    gen = torch.Generator().manual_seed(9)
    actions = torch.randint(0, 4, (n,), generator=gen)
    adv, ret = torch.randn(n, generator=gen), torch.randn(n, generator=gen)
    labels = torch.rand(n, generator=gen).round()
    labels[::5] = NAN
    with torch.no_grad():
        old = policy_forward(shown, obs)[0].log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    cfg = dict(epochs=2, minibatch=16, target_kl=100., rollout_device='cpu', precision='fp32',
               display_coef=display_coef)
    torch.manual_seed(4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        metrics = optimize(shown, make_optimizer(shown, cfg), obs, actions, old, adv, ret,
                           torch.full((n,), NAN), cfg, display=labels)
    return shown, metrics, int(labels.isfinite().sum())


def test_training_the_heads_leaves_every_other_weight_equal_bit_for_bit():
    quiet, _, _ = train(0.)
    loud, metrics, known = train(1000.)
    trained_heads = False
    for (name, a), (_, b) in zip(quiet.state_dict().items(), loud.state_dict().items()):
        if name.startswith('display_'):
            trained_heads |= not torch.equal(a, b)
        else:
            assert torch.equal(a, b), name
    assert trained_heads
    assert metrics['display_samples'] == 2 * known          # two epochs over the known labels
    assert np.isfinite(metrics['display_state_loss']) and np.isfinite(metrics['display_action_loss'])


def test_display_targets_without_heads_are_refused():
    obs, keep = rollout()
    model = ActorCritic(SPEC, width=32, layers=1, heads=4)
    n = len(keep)
    cfg = dict(epochs=1, minibatch=16, rollout_device='cpu', precision='fp32')
    with pytest.raises(ValueError):
        optimize(model, make_optimizer(model, cfg), obs, torch.zeros(n, dtype=torch.long), torch.zeros(n),
                 torch.zeros(n), torch.zeros(n), torch.full((n,), NAN), cfg, display=torch.zeros(n))


def test_learn_labels_every_decision_from_the_rollout_and_its_final_frame():
    """A 4-step, 3-lane rollout through train.learn: the batch's run outcomes and the rollout's final
    frame become the heads' labels (the policy is trained exactly as without them)."""
    from balatro_ai.train import learn
    obs, _ = rollout()
    obs = {k: v[:12] for k, v in obs.items()}
    shown, plain = model_pair(5)
    outcome_labels = torch.tensor([[1., NAN, 0.], [1., NAN, 0.], [NAN, NAN, NAN], [NAN, NAN, NAN]])
    ended = torch.tensor([[False, False, False], [True, True, True], [False, False, False], [False, False, False]])
    final = {k: v[-3:].numpy().copy() for k, v in obs.items()}
    final['mask'] = final['mask'].astype(np.uint8)
    batch = dict(obs=obs, actions=torch.zeros(12, dtype=torch.long), old_logp=torch.full((12,), -1.),
                 rewards=torch.zeros(4, 3), values=torch.zeros(4, 3), next_values=torch.zeros(4, 3),
                 terminated=ended & outcome_labels.isfinite(), truncated=ended & outcome_labels.isnan(),
                 valid=torch.ones(4, 3, dtype=torch.bool), outcomes=torch.full((4, 3), NAN),
                 outcome_labels=outcome_labels, final_frame=final)
    cfg = dict(epochs=1, minibatch=12, rollout_device='cpu', precision='fp32', display_coef=1.)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        metrics = learn(shown, make_optimizer(shown, cfg), batch, cfg)
    assert metrics['display_samples'] == 4 + 6              # lanes 0 and 2: 2 outcomes each; all 3 lanes: 2 bootstraps
