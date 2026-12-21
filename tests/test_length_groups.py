"""The learner's forward pass in length classes (config ``length_groups``).

12-04, the author: "我们训练速度是不是有点慢了". A decision has about 10 entity rows, but a random minibatch of
2,048 decisions is padded to its longest row (about 27), so the 12x512 student's blocks did about 2.6 times
the work they had to. With ``length_groups`` N each minibatch's rows are split by entity count into at most N
classes, every class is padded to its own longest row only, and the outputs go back into the minibatch's
order. The minibatch, the loss and the gradient are the same ones; only rounding differs. Off (1) by default."""
import itertools

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import forward_by_length, length_classes, make_optimizer, policy_forward
from balatro_ai.ppo import optimize

SPEC = dict(global_dim=8, entity_count=9, entity_dim=6, candidate_dim=12, candidates=5, schema_version=1, action_version=2)


def rollout(n=64, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 9, 6), np.float32)
    for i, k in enumerate(rng.integers(1, 10, n)):               # 1 to 9 entities: several length classes
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 5, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, :, 7:] = rng.normal(size=(n, 5, 5))
    cand[:, 4] = 0
    mask = np.ones((n, 5), np.uint8)
    mask[:, 4] = 0
    meta = np.zeros((n, 8), np.float32)
    meta[::2, 0] = 1
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=mask,
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def lengths_of(obs):
    present = obs['entities'][:, :, 0] != 0
    return (present * torch.arange(1, present.shape[1] + 1)).amax(1).clamp_min(1)


def padded(classes):
    return sum(len(rows) * bound for rows, bound in classes)


def test_classes_hold_every_row_once_under_its_own_longest_row():
    lengths = torch.tensor([3, 9, 4, 4, 12, 7, 1, 30, 5, 5])
    classes = length_classes(lengths, 3)
    assert 1 <= len(classes) <= 3
    assert sorted(torch.cat([rows for rows, _ in classes]).tolist()) == list(range(10))
    bounds = [bound for _, bound in classes]
    assert bounds == sorted(bounds) and bounds[-1] == 30
    for rows, bound in classes:
        assert int(lengths[rows].max()) == bound
        assert rows.tolist() == sorted(rows.tolist())            # the minibatch's order is kept inside a class


def test_one_group_or_equal_lengths_make_one_class():
    lengths = torch.tensor([3, 9, 4, 4, 12])
    (rows, bound), = length_classes(lengths, 1)
    assert rows.tolist() == [0, 1, 2, 3, 4] and bound == 12
    (rows, bound), = length_classes(torch.full((6,), 7), 4)
    assert rows.tolist() == list(range(6)) and bound == 7


@pytest.mark.parametrize('seed', range(8))
def test_the_split_pads_as_few_rows_as_any_split_can(seed):
    lengths = torch.from_numpy(np.random.default_rng(seed).integers(1, 14, 40))
    values = sorted(set(lengths.tolist()))
    best = min(sum(int(((lengths > low) & (lengths <= high)).sum()) * high
                   for low, high in zip((0,) + cuts, cuts + (values[-1],)))
               for k in range(3) for cuts in itertools.combinations(values[:-1], k))
    assert padded(length_classes(lengths, 3)) == best
    assert padded(length_classes(lengths, 3)) < padded(length_classes(lengths, 1))


def test_the_forward_in_classes_gives_the_whole_minibatchs_outputs():
    obs = rollout()
    torch.manual_seed(3)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4)
    classes = length_classes(lengths_of(obs), 3)
    assert len(classes) == 3
    with torch.no_grad():
        whole = policy_forward(model, obs)
        parts = forward_by_length(model, obs, 'fp32', classes)
    assert len(whole) == len(parts)
    for a, b in zip(whole, parts):
        finite = a.isfinite()
        assert a.shape == b.shape and torch.equal(finite, b.isfinite())      # illegal moves stay -inf
        assert torch.allclose(a[finite], b[finite], atol=1e-5)
    one = forward_by_length(model, obs, 'fp32', length_classes(lengths_of(obs), 1))
    assert all(torch.equal(a, b) for a, b in zip(whole, one))                # one class: the plain forward


def _train(groups, teacher=None, seed=3):
    obs = rollout()
    torch.manual_seed(seed)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4)
    opt = make_optimizer(model, dict(lr=1e-3))
    cfg = dict(minibatch=16, epochs=2, target_kl=1e9, distill_coef_now=1.0 if teacher is not None else 0.0)
    if groups is not None:
        cfg['length_groups'] = groups
    g = torch.Generator().manual_seed(9)
    n = len(obs['mask'])
    actions, old_logp = torch.randint(0, 4, (n,), generator=g), torch.full((n,), -1.3)
    adv, ret, out = torch.randn(n, generator=g), torch.randn(n, generator=g), torch.full((n,), float('nan'))
    torch.manual_seed(5)
    return model, optimize(model, opt, obs, actions, old_logp, adv, ret, out, cfg, teacher=teacher)


def test_training_in_length_classes_gives_the_same_weights_up_to_rounding():
    plain, m0 = _train(1)
    grouped, m1 = _train(3)
    assert m0['length_groups'] == 1 and m1['length_groups'] == 3
    moved = 0.
    for name, a in plain.state_dict().items():
        b = grouped.state_dict()[name]
        assert torch.allclose(a, b, atol=2e-5), name
        moved = max(moved, float((a - b).abs().max()))
    for key in ('policy_loss', 'value_loss', 'entropy', 'kl', 'clip_fraction', 'grad_norm'):
        assert m1[key] == pytest.approx(m0[key], abs=1e-5), key
    assert m1['updates'] == m0['updates'] and m1['trained_samples'] == m0['trained_samples']


def test_training_in_length_classes_with_a_teacher_matches_too():
    torch.manual_seed(11)
    teacher = ActorCritic(SPEC, width=32, layers=2, heads=4).eval()
    plain, m0 = _train(1, teacher)
    grouped, m1 = _train(3, teacher)
    for name, a in plain.state_dict().items():
        assert torch.allclose(a, grouped.state_dict()[name], atol=2e-5), name
    for key in ('distill_kl', 'distill_value', 'distill_win'):
        assert m0[key] > 0 and m1[key] == pytest.approx(m0[key], abs=1e-5), key


def test_without_the_setting_the_update_is_the_old_one_bit_for_bit():
    default, m0 = _train(None)
    one, m1 = _train(1)
    assert m0['length_groups'] == 1
    for a, b in zip(default.state_dict().values(), one.state_dict().values()):
        assert torch.equal(a, b)
