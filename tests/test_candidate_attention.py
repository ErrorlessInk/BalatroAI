"""Candidate-conditioned policy behavior on public v4 and v5 observations."""

import pytest
import torch

from balatro_ai.checkpoint import load_model_checkpoint, model_from_config, save_checkpoint


CONFIG = dict(architecture='candidate_attention_v2', layers=2, width=32, heads=4)


def schema(version=5):
    return dict(schema_version=version, global_dim=1170 if version == 5 else 1112,
                action_version=3, entity_count=96, entity_dim=57, candidate_dim=40,
                candidates=64, center_count=324, tactical_phase=1, inventory_count=128,
                inventory_dim=8)


def observations(spec):
    # Compact rows retain their public indices. Use different phases in the same batch.
    entities = torch.zeros(2, 4, 57)
    entities[:, :2, 0] = 1
    entities[:, :2, 1:5] = torch.tensor([[7, 1, 1, .25], [8, 2, .5, .5]])
    candidates = torch.zeros(2, 5, 40)
    candidates[:, :, 1:7] = -1
    candidates[:, :3, 0] = torch.tensor([1, 3, 5])
    candidates[:, 0, 2] = 0
    candidates[:, 1, 2] = 1
    inventory = torch.zeros(2, 128, 8)
    inventory[:, [0, 127]] = torch.tensor([[7, 1, .25, 0, 0, 0, 3/16, 2/16],
                                            [8, .5, .5, 0, 0, 0, 2/16, 1/16]])
    return dict(entities=entities, candidates=candidates, inventory=inventory,
                mask=torch.tensor([[True, True, False, True, False], [True, True, True, False, False]]),
                meta=torch.tensor([[1, 1, 1], [3, 1, 1]]), **{'global':torch.zeros(2, spec['global_dim'])})


def policy(spec):
    torch.manual_seed(1234)
    return model_from_config(spec, CONFIG)


@pytest.mark.parametrize('version', [4, 5])
def test_row_and_candidate_permutations_preserve_public_decisions(version):
    spec = schema(version)
    obs = observations(spec)
    model = policy(spec)
    logits, value, win = model(obs)
    rows = torch.randperm(128)
    choices = torch.tensor([2, 4, 0, 3, 1])
    obs.update(inventory=obs['inventory'][:, rows], candidates=obs['candidates'][:, choices],
               mask=obs['mask'][:, choices])
    permuted = model(obs)
    assert torch.equal(torch.isneginf(permuted[0]), ~obs['mask'])
    for actual, expected in zip(permuted, (logits[:, choices], value, win)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_padding_is_neutral_in_batched_forward_and_backward(dtype):
    spec = schema()
    obs = observations(spec)
    obs['entities'][1] = 0
    obs['inventory'][1] = 0
    model = policy(spec)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        clean = model(obs)
        junk = {k:v.clone() for k,v in obs.items()}
        padding = junk['inventory'][:, :, 6] == 0
        junk['inventory'][:, :, :6][padding] = torch.nan
        junk['inventory'][:, :, 7][padding] = torch.inf
        junk['entities'][:, :, 1:][junk['entities'][:, :, 0] == 0] = torch.nan
        junk['candidates'][~junk['mask']] = torch.inf
        logits, value, win = model(junk)
        loss = logits[junk['mask']].sum() + value.sum() + win.sum()
    for actual, expected in zip((logits, value, win), clean):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.isneginf(logits), ~junk['mask'])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize('count_column', [6, 7])
def test_last_groups_multiplicity_changes_candidate_preferences_through_direct_attention(count_column):
    spec = schema()
    model = policy(spec)
    # Disable pooled inventory. Only direct attention can carry this signal now.
    with torch.no_grad():
        model.inventory_pool.weight.zero_()
    obs = observations(spec)
    preferences, gradients = [], []
    for delta in [0., 1/16]:
        inv = obs['inventory'].clone()
        inv[:, 127, count_column] += delta
        logits, _, _ = model({**obs, 'inventory':inv.requires_grad_()})
        difference = logits[:, 0] - logits[:, 1]
        preferences.append(difference)
        grad, = torch.autograd.grad(difference.sum(), inv)
        gradients.append(grad[:, 127, count_column])
    assert (preferences[0] - preferences[1]).abs().max() > 1e-7
    assert gradients[0].abs().min() > 1e-7
    assert (gradients[0] - gradients[1]).abs().max() > 1e-7


def test_unreferenced_entity_can_change_candidate_preferences_without_changing_critic():
    spec = schema()
    model = policy(spec)
    with torch.no_grad():
        for block in model.blocks:
            block.out.weight.zero_()  # Keep the global token independent of entities.
    obs = observations(spec)
    before, value, win = model(obs)
    obs['entities'][:, 3, 0:3] = torch.tensor([4, 17, 3])  # No candidate references this entity.
    after, next_value, next_win = model(obs)
    assert not torch.allclose(before[:, 0] - before[:, 1], after[:, 0] - after[:, 1])
    torch.testing.assert_close(value, next_value)
    torch.testing.assert_close(win, next_win)


def test_configured_architecture_round_trips_its_checkpoint(tmp_path):
    spec = schema()
    model = policy(spec)
    obs = observations(spec)
    path = save_checkpoint(tmp_path, model, torch.optim.Adam(model.parameters()), spec, CONFIG, {})
    loaded, _ = load_model_checkpoint(path)
    for actual, expected in zip(loaded(obs), model(obs)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_factory_rejects_unrecognized_architectures():
    with pytest.raises(ValueError, match='unsupported architecture'):
        model_from_config(schema(), {**CONFIG, 'architecture':'unknown'})
