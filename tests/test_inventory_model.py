"""Public card-group information reaches the policy without hidden order or marginals aliasing.

These fixtures deliberately use no native extension: their complete card tuples,
multiplicities and padding are hand-built at the Python packet boundary.
"""
import copy

import numpy as np
import pytest
import torch

from balatro_ai.checkpoint import load_checkpoint, load_model_checkpoint, save_checkpoint
from balatro_ai.env import _decode
from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import compact_observations, stage_rollout


SPEC = dict(schema_version=4, action_version=3, global_dim=1112, entity_count=96,
            entity_dim=57, candidates=64, candidate_dim=40, center_count=300,
            tactical_phase=1, inventory_count=128, inventory_dim=8)
LEGACY = {k:v for k,v in dict(SPEC, schema_version=3, global_dim=1092,
                            entity_dim=56, candidate_dim=32).items()
          if not k.startswith('inventory_')}


def packet(spec=SPEC, n=2):
    entities = np.zeros((n, spec['entity_count'], spec['entity_dim']), np.float32)
    entities[:, :2, 0] = 1
    entities[:, 0, 1:5] = [7, 0, 1, .25]
    entities[:, 1, 1:5] = [9, 1, 1, .5]
    candidates = np.zeros((n, spec['candidates'], spec['candidate_dim']), np.float32)
    candidates[:, :, 1:7] = -1
    candidates[:, 0, 2] = 0
    candidates[:, 1, 2] = 1
    meta = np.zeros((n, 8), np.float32)
    meta[:, :3] = [1, 1, 1]
    mask = np.zeros((n, spec['candidates']), np.uint8)
    mask[:, :2] = 1
    result = dict(entities=entities, candidates=candidates, mask=mask, meta=meta,
                  **{'global':np.zeros((n, spec['global_dim']), np.float32)})
    if 'inventory_count' in spec:
        result['inventory'] = np.zeros((n, 128, 8), np.float32)
        # Glass Spade Ace and ordinary Heart Ace; each has two total, one remaining.
        result['inventory'][:, :2] = [[7, 1, .25, 0, 0, 0, 2/16, 1/16],
                                     [9, 1, .5, 0, 0, 0, 2/16, 1/16]]
    return result


def tensor_packet(spec=SPEC, n=2):
    return {k:torch.as_tensor(v, dtype=torch.bool if k == 'mask' else torch.float32)
            for k,v in packet(spec, n).items()}


def model(spec=SPEC):
    torch.manual_seed(791)
    return ActorCritic(spec, width=32, layers=1, heads=4).eval()


def outputs(policy, obs):
    with torch.no_grad():
        logits, value, win = policy(obs)
    return torch.cat((logits[obs['mask']], value, win))


def raw_packet(spec=SPEC):
    arrays = packet(spec)
    raw = {k:v.tobytes() for k,v in arrays.items()}
    raw.update(final_observations={1:{k:v[1].tobytes() for k,v in arrays.items()}},
               terminated=np.array([False, False]).tobytes(),
               truncated=np.array([False, True]).tobytes(),
               rewards=np.array([0., 0.], np.float32).tobytes())
    return raw


def test_native_byte_decode_retains_inventory_and_unbatched_terminal_inventory():
    decoded = _decode(raw_packet(), SPEC, 2)
    assert isinstance(decoded['inventory'], np.ndarray)
    assert decoded['inventory'].shape == (2, 128, 8)
    np.testing.assert_array_equal(decoded['inventory'], packet()['inventory'])
    assert not decoded['inventory'].flags.writeable
    final = decoded['final_observations'][1]['inventory']
    assert final.shape == (128, 8)
    np.testing.assert_array_equal(final, packet()['inventory'][1])


def test_legacy_decode_and_tensor_conversion_do_not_require_inventory():
    decoded = _decode(raw_packet(LEGACY), LEGACY, 2)
    assert 'inventory' not in decoded
    assert 'inventory' not in to_tensors(decoded)
    assert torch.isfinite(outputs(model(LEGACY), to_tensors(decoded))).all()


@pytest.mark.parametrize('change', [dict(inventory_count=64), dict(inventory_dim=7),
                                   dict(inventory_count=None), dict(inventory_dim=None)])
def test_decode_rejects_unsupported_or_incomplete_inventory_schema(change):
    with pytest.raises(ValueError, match='inventory'):
        _decode(raw_packet(), {**SPEC, **change}, 2)


@pytest.mark.parametrize('kind', ['numpy', 'torch'])
def test_tensor_conversion_compacts_only_zero_count_suffix_and_preserves_input(kind):
    arrays = packet()
    inv = arrays['inventory']
    inv[:, 2:, :6] = 100  # Attribute garbage does not make a padded group present.
    inv[1, 7] = [0, 0, 0, 0, 0, 0, 1/16, 0]  # Count, not center ID, defines presence.
    original = inv.copy()
    if kind == 'torch':
        arrays = {k:torch.as_tensor(v) for k,v in arrays.items()}
    else:
        inv.flags.writeable = False
    compact = to_tensors(arrays)
    assert 'inventory' in compact
    assert compact['inventory'].shape == (2, 8, 8)
    torch.testing.assert_close(compact['inventory'], torch.from_numpy(original[:, :8]))
    assert to_tensors(arrays, compact=False)['inventory'].shape == (2, 128, 8)
    np.testing.assert_array_equal(inv, original)


@pytest.mark.parametrize('kind', ['numpy', 'torch'])
def test_rollout_compaction_uses_batch_wide_inventory_bound_without_reindexing(kind):
    obs = packet()
    obs['inventory'][:, 2:, :6] = 100
    obs['inventory'][1, 7] = [9, .5, .25, 0, 0, 0, 1/16, 1/16]
    if kind == 'torch':
        obs = {k:torch.as_tensor(v) for k,v in obs.items()}
    original = copy.deepcopy(obs)
    compact = compact_observations(obs)
    assert compact['inventory'].shape == (2, 8, 8)
    assert compact['entities'].shape == (2, 2, 57)
    for key in obs:
        torch.testing.assert_close(torch.as_tensor(obs[key]), torch.as_tensor(original[key]))
    torch.testing.assert_close(torch.as_tensor(compact['inventory']),
                               torch.as_tensor(original['inventory'][:, :8]))


def test_empty_inventory_has_one_padding_row_and_finite_outputs():
    obs = tensor_packet()
    obs['inventory'].zero_()
    policy = model()
    expected = outputs(policy, obs)
    compact = compact_observations(obs)
    assert compact['inventory'].shape == (2, 1, 8)
    assert to_tensors(obs)['inventory'].shape == (2, 1, 8)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(outputs(policy, compact), expected)
    # Missing groups have no meaning, even if their unused fields contain NaNs.
    obs['inventory'][:, :, :6] = torch.nan
    obs['inventory'][:, :, 7] = torch.nan
    torch.testing.assert_close(outputs(policy, obs), expected)


def test_inventory_row_permutation_preserves_policy_and_never_grows_attention():
    obs = tensor_packet()
    obs['inventory'][:, 2:5] = torch.tensor([
        [3, .5, .75, .25, .5, 1.2, 4/16, 3/16],
        [7, .25, 1, .5, .75, -.7, 1/16, 0],
        [9, .75, .25, .75, 1, .3, 3/16, 2/16]])
    policy = model()
    lengths = []
    hook = policy.blocks[0].register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
    expected = outputs(policy, obs)
    permuted = {**obs, 'inventory':obs['inventory'][:, torch.randperm(128)]}
    actual = outputs(policy, permuted)
    hook.remove()
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    assert lengths == [97, 97]  # Only the global token and physical entity slots attend.


def test_joint_center_suit_swap_survives_equal_linear_marginals():
    obs = tensor_packet()
    swapped = {**obs, 'inventory':obs['inventory'].clone()}
    swapped['inventory'][:, :2, 0] = torch.tensor([9., 7.])
    torch.testing.assert_close(obs['inventory'].sum(1), swapped['inventory'].sum(1))
    policy = model()
    assert not torch.allclose(outputs(policy, obs), outputs(policy, swapped), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('column', [6, 7])
def test_total_and_remaining_multiplicity_are_not_normalized_away(column):
    obs = tensor_packet()
    doubled = {**obs, 'inventory':obs['inventory'].clone()}
    doubled['inventory'][:, :, column] *= 2
    policy = model()
    assert not torch.allclose(outputs(policy, obs), outputs(policy, doubled), atol=1e-6, rtol=1e-6)


def test_permanent_bonus_is_observable_and_inventory_path_trains():
    obs = tensor_packet()
    changed = {**obs, 'inventory':obs['inventory'].clone()}
    changed['inventory'][:, 0, 5] = np.log1p(5.)
    policy = model()
    assert not torch.allclose(outputs(policy, obs), outputs(policy, changed), atol=1e-6, rtol=1e-6)
    logits, value, win = policy(changed)
    (logits[changed['mask']].square().sum() + value.square().sum() + win.square().sum()).backward()
    grads = [p.grad for name,p in policy.named_parameters() if name.startswith('inventory')]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0


def test_inventory_model_requires_declared_data_but_legacy_model_has_no_new_parameters():
    obs = tensor_packet()
    del obs['inventory']
    with pytest.raises(ValueError, match='inventory'):
        model()(obs)
    assert not any(name.startswith('inventory') for name,_ in model(LEGACY).named_parameters())


@pytest.mark.parametrize('change', [dict(inventory_count=64), dict(inventory_dim=7),
                                   dict(inventory_count=None), dict(inventory_dim=None)])
def test_model_rejects_unsupported_or_incomplete_inventory_schema(change):
    with pytest.raises(ValueError, match='inventory'):
        model({**SPEC, **change})


def test_rollout_staging_retains_compacted_inventory_and_behavior():
    obs = tensor_packet()
    policy = model()
    expected = outputs(policy, obs)
    staged, targets = stage_rollout(obs, (torch.tensor([1., 2.]),), 'cpu')
    assert staged['inventory'].shape == (2, 2, 8)
    torch.testing.assert_close(outputs(policy, staged), expected)
    torch.testing.assert_close(targets[0], torch.tensor([1., 2.]))


@pytest.mark.parametrize('changed', [dict(inventory_count=64), dict(inventory_dim=9)])
def test_resume_schema_fingerprint_rejects_inventory_dimension_changes(tmp_path, changed):
    policy = model()
    opt = torch.optim.AdamW(policy.parameters())
    path = save_checkpoint(tmp_path, policy, opt, SPEC,
                           dict(width=32, layers=1, heads=4), {})
    with pytest.raises(ValueError, match='schema'):
        load_checkpoint(path, policy, opt, {**SPEC, **changed})


@pytest.mark.parametrize('spec', [LEGACY, SPEC])
def test_matching_legacy_and_inventory_checkpoints_load_for_evaluation(tmp_path, spec):
    policy = model(spec)
    opt = torch.optim.AdamW(policy.parameters())
    path = save_checkpoint(tmp_path, policy, opt, spec,
                           dict(width=32, layers=1, heads=4), {})
    loaded, state = load_model_checkpoint(path)
    assert state['schema'] == spec
    obs = tensor_packet(spec)
    torch.testing.assert_close(outputs(loaded, obs), outputs(policy, obs), atol=0, rtol=0)
