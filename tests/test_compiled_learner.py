"""The compiled learner (``compile_learner``, torch.compile of the learner's forward): the same
update as the plain one, up to float rounding. Needs CUDA and Triton (triton-windows on Windows)."""
import copy
import warnings

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import learner_module, optimize


def _triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _triton(), reason='needs CUDA and Triton')

SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12,
            candidates=4, schema_version=1, action_version=2)


def observations(n=32, seed=0):
    """Varied states: entity counts differ between rows, so minibatches trim to other lengths."""
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 6, 6), np.float32)
    present = rng.integers(2, 7, n)
    for i, k in enumerate(present):
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 4, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, :, 2] = rng.integers(0, 2, (n, 4))
    cand[:, :, 7:] = rng.normal(size=(n, 4, 5))
    meta = np.zeros((n, 8), np.float32)
    meta[: n // 2, 0] = 1
    mask = np.ones((n, 4), np.uint8)
    mask[::3, 2:] = 0
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=mask,
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def rollout(model, obs):
    with torch.no_grad():
        logits, values, _ = policy_forward(model, {k: v.cuda() for k, v in obs.items()})
        actions = torch.arange(len(values), device=values.device) % 2
        logp = logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    advantages = torch.linspace(-2., 2., len(values), device=values.device)
    outcomes = (advantages > 0).float()
    return tuple(x.cpu() for x in (actions, logp, advantages, values + advantages, outcomes))


def test_the_learner_module_is_the_model_unless_asked():
    model = ActorCritic(SPEC, width=16, layers=1, heads=2).cuda()
    keys = list(model.state_dict())
    assert learner_module(model, {}) is model
    compiled = learner_module(model, dict(compile_learner=True))
    assert compiled is not model and compiled is learner_module(model, dict(compile_learner=True))
    # The same parameters, not a copy: the optimizer of the model steps what it runs.
    assert {id(p) for p in compiled.parameters()} == {id(p) for p in model.parameters()}
    # Nothing is added to what a checkpoint saves, and a copy of the model is still a plain model.
    assert list(model.state_dict()) == keys and list(copy.deepcopy(model).state_dict()) == keys
    assert learner_module(copy.deepcopy(model), {}) is not compiled


@pytest.mark.parametrize('precision, tolerance, share', [('fp32', 1e-4, .02), ('bf16', 2e-2, .3)])
@pytest.mark.parametrize('rows, updates', [(32, 8), (36, 10)])   # 36: the last minibatch is short (plain)
def test_a_compiled_update_equals_the_plain_one_up_to_rounding(precision, tolerance, share, rows, updates):
    torch.manual_seed(21)
    base = ActorCritic(SPEC, width=32, layers=2, heads=4).cuda()
    obs = observations(rows)
    data = rollout(base, obs)
    models, results = [copy.deepcopy(base), copy.deepcopy(base)], []
    for model, compiled in zip(models, (False, True)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.manual_seed(77)
            results.append(optimize(model, make_optimizer(model, {}), obs, *data,
                                    dict(epochs=2, minibatch=8, target_kl=100., rollout_device='cuda',
                                         precision=precision, compile_learner=compiled)))
    plain, fast = results
    assert plain['updates'] == fast['updates'] == updates
    assert fast['compiled_learner'] == 1 and plain['compiled_learner'] == 0
    for key in ('policy_loss', 'value_loss', 'outcome_loss', 'entropy', 'kl', 'grad_norm'):
        assert fast[key] == pytest.approx(plain[key], rel=tolerance, abs=tolerance), key
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(b, a, atol=tolerance, rtol=tolerance)
    # The update moved the weights much more than the two paths differ.
    moved = sum((a - b).abs().sum() for a, b in zip(models[0].parameters(), base.parameters()))
    apart = sum((a - b).abs().sum() for a, b in zip(models[0].parameters(), models[1].parameters()))
    assert apart < share * moved, (float(apart), float(moved))


@pytest.mark.parametrize('groups, multiple', [(2, 8), (4, 2)])
def test_a_compiled_update_in_equal_length_groups_equals_the_plain_one_up_to_rounding(groups, multiple):
    """12-04: the compiled learner with length_groups runs equal parts of the minibatch (fixed shapes)."""
    torch.manual_seed(21)
    base = ActorCritic(SPEC, width=32, layers=2, heads=4).cuda()
    obs = observations(32)
    data = rollout(base, obs)
    models, results = [copy.deepcopy(base), copy.deepcopy(base)], []
    for model, compiled in zip(models, (False, True)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.manual_seed(77)
            results.append(optimize(model, make_optimizer(model, {}), obs, *data,
                                    dict(epochs=2, minibatch=8, target_kl=100., rollout_device='cuda', precision='fp32',
                                         compile_learner=compiled, length_groups=groups, length_multiple=multiple)))
    plain, fast = results
    assert fast['compiled_learner'] == 1 and fast['length_groups'] == groups
    for key in ('policy_loss', 'value_loss', 'outcome_loss', 'entropy', 'kl', 'grad_norm'):
        assert fast[key] == pytest.approx(plain[key], rel=1e-4, abs=1e-4), key
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(b, a, atol=1e-4, rtol=1e-4)


INV_SPEC = dict(SPEC, inventory_count=128, inventory_dim=8, schema_version=7, action_version=3)


def with_inventory(obs, width=21, seed=1):
    """Inventory rows (the deck's card groups) of ``width`` rows: not a multiple of 16, so the
    compiled path pads them; the last rows of some states are empty."""
    rng = np.random.default_rng(seed)
    n = len(obs['mask'])
    inv = np.zeros((n, width, 8), np.float32)
    inv[:, :, 0] = rng.integers(1, 50, (n, width))
    inv[:, :, 1] = rng.random((n, width))
    inv[:, :, 6] = rng.integers(1, 4, (n, width))
    inv[:, :, 7] = rng.integers(0, 3, (n, width))
    inv[::2, width - 5:, :] = 0
    return dict(obs, inventory=torch.from_numpy(inv))


def test_rows_are_padded_with_empty_rows_to_a_multiple():
    from balatro_ai.ppo import pad_rows
    x = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    y = pad_rows(x, 4)
    assert y.shape == (2, 8, 3) and torch.equal(y[:, :5], x) and torch.all(y[:, 5:] == 0)
    assert pad_rows(y, 4) is y


@pytest.mark.parametrize('precision, tolerance, share', [('fp32', 1e-4, .02), ('bf16', 2e-2, .3)])
def test_a_compiled_update_with_padded_inventory_equals_the_plain_one_up_to_rounding(precision, tolerance, share):
    torch.manual_seed(23)
    base = ActorCritic(INV_SPEC, width=32, layers=2, heads=4).cuda()
    obs = with_inventory(observations(32))
    data = rollout(base, obs)
    models, results = [copy.deepcopy(base), copy.deepcopy(base)], []
    for model, compiled in zip(models, (False, True)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.manual_seed(77)
            results.append(optimize(model, make_optimizer(model, {}), obs, *data,
                                    dict(epochs=2, minibatch=8, target_kl=100., rollout_device='cuda',
                                         precision=precision, compile_learner=compiled)))
    plain, fast = results
    assert fast['compiled_learner'] == 1
    for key in ('policy_loss', 'value_loss', 'entropy', 'kl'):
        assert fast[key] == pytest.approx(plain[key], rel=tolerance, abs=tolerance), key
    moved = sum((a - b).abs().sum() for a, b in zip(models[0].parameters(), base.parameters()))
    apart = sum((a - b).abs().sum() for a, b in zip(models[0].parameters(), models[1].parameters()))
    assert apart < share * moved, (float(apart), float(moved))
