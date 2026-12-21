"""Completed-run targets retain the same public inventory and uncertainty as the actor."""
import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.ppo import OutcomeReservoir, completed_loss, optimize


SPEC = dict(schema_version=4, action_version=3, global_dim=1112, entity_count=96,
            entity_dim=57, candidates=64, candidate_dim=40, center_count=300,
            tactical_phase=1, inventory_count=128, inventory_dim=8)
LEGACY = {k:v for k,v in dict(SPEC, schema_version=3, global_dim=1092,
                            entity_dim=56, candidate_dim=32).items()
          if not k.startswith('inventory_')}


def frame(spec=SPEC):
    public = np.zeros((3, spec['global_dim']), np.float32)
    public[:, :3] = [[.2, .3, .7], [.4, .5, .8], [.6, .7, .9]]
    entities = np.zeros((3, 96, spec['entity_dim']), np.float32)
    for i, n in enumerate([2, 4, 1]):
        entities[i, :n, :5] = [1, 7, 1, 1, .25]
    candidates = np.zeros((3, 64, spec['candidate_dim']), np.float32)
    candidates[:, :, 1:7] = -1
    candidates[:, 0, 2] = 0
    candidates[:, 1, 2] = 1
    mask = np.zeros((3, 64), np.uint8)
    mask[:, :2] = 1
    meta = np.zeros((3, 8), np.float32)
    meta[:, :3] = [[1, 1, 0], [3, 1, 4], [1, 1, 8]]
    result = dict(entities=entities, candidates=candidates, mask=mask, meta=meta,
                  **{'global':public})
    if 'inventory_count' in spec:
        public[:, 1092:1104] = np.arange(12)/16
        # Includes exact/ambiguous pool flags, unresolved discards, free moves and progress.
        public[:, 1104:] = [[3.97, 3.50, 3.50, 0, 0, 1, 0, .25],
                           [3.97, 3.50, 3.30, 1.1, 1.1, 0, .5, .5],
                           [0, 0, 0, 0, 0, 1, 1, .75]]
        entities[0, 0, 56] = 1
        result['inventory'] = np.zeros((3, 128, 8), np.float32)
        result['inventory'][0, 0] = [7, 1, .25, 0, 0, .5, 2/16, 1/16]
        result['inventory'][1, :3] = [[9, .5, .5, .25, .5, -.5, 4/16, 2/16],
                                      [7, 1, .25, .5, .75, 1.2, 3/16, 1/16],
                                      [0, 0, 0, 0, 0, 0, 1/16, 0]]
        result['inventory'][:, 3:, :6] = 99  # Padding is determined by total count.
    return result


def completed(public):
    reservoir = OutcomeReservoir(3, per_episode=1, seed=17)
    reservoir.observe(public, np.ones(3, bool), np.array([1., 0., 1.]))
    return reservoir.drain()


def model(spec=SPEC):
    torch.manual_seed(681)
    return ActorCritic(spec, width=32, layers=1, heads=4)


def test_reservoir_keeps_owned_public_inventory_and_all_uncertainty_fields():
    public = frame()
    original = copy.deepcopy(public)
    samples = completed(public)
    assert all('inventory' in row for row,_ in samples)
    assert [row['inventory'].shape for row,_ in samples] == [(1, 8), (3, 8), (1, 8)]
    assert [row['entities'].shape for row,_ in samples] == [(2, 57), (4, 57), (1, 57)]
    for values in public.values():
        values[...] = 0  # Later native frames must not mutate completed samples.
    for i, (row, label) in enumerate(samples):
        np.testing.assert_array_equal(row['global'], original['global'][i])
        np.testing.assert_array_equal(row['meta'], original['meta'][i])
        np.testing.assert_array_equal(row['entities'], original['entities'][i, :len(row['entities'])])
        np.testing.assert_array_equal(row['inventory'], original['inventory'][i, :len(row['inventory'])])
        assert label == [1., 0., 1.][i]


@pytest.mark.parametrize('spec', [SPEC, LEGACY])
def test_completed_loss_matches_individual_predictions_and_trains_with_variable_padding(spec):
    samples = completed(frame(spec))
    policy = model(spec)
    # Individual inference is an independent reference for batched entity/inventory padding.
    with torch.no_grad():
        single_logits = torch.cat([
            policy.outcome_logits({k:torch.as_tensor(v[None]) for k,v in row.items()})
            for row,_ in samples])
        expected = F.binary_cross_entropy_with_logits(single_logits, torch.tensor([1., 0., 1.]))
    loss = completed_loss(policy, samples, 'cpu')
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=1e-5)
    loss.backward()
    assert policy.global_token.weight.grad is not None
    assert torch.isfinite(policy.global_token.weight.grad).all()
    assert policy.global_token.weight.grad.abs().sum() > 0
    if 'inventory_count' in spec:
        assert policy.global_token.weight.grad[:, 1092:].abs().sum() > 0
        gradients = [p.grad for name,p in policy.named_parameters() if name.startswith('inventory')]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum().item() for g in gradients) > 0
    else:
        assert all('inventory' not in row for row,_ in samples)


def test_completed_loss_pads_inventory_independently_from_entities():
    public = frame()
    # Bypass reservoir compaction to exercise completed_loss's own variable-length boundary.
    samples = []
    for i, (entity_n, inventory_n) in enumerate([(2, 1), (4, 3), (1, 1)]):
        row = dict(entities=public['entities'][i, :entity_n].copy(),
                   inventory=public['inventory'][i, :inventory_n].copy(),
                   meta=public['meta'][i].copy(), **{'global':public['global'][i].copy()})
        samples.append((row, float(i % 2)))
    loss = completed_loss(model(), samples, 'cpu')
    assert torch.isfinite(loss) and loss.item() > 0


@pytest.mark.parametrize('missing_index', [0, 1])
def test_completed_loss_rejects_mixed_inventory_presence_instead_of_dropping_state(missing_index):
    public = frame()
    samples = [(dict(entities=public['entities'][i, :2].copy(),
                     inventory=public['inventory'][i, :3].copy(),
                     meta=public['meta'][i].copy(), **{'global':public['global'][i].copy()}), float(i))
               for i in range(2)]
    del samples[missing_index][0]['inventory']
    with pytest.raises(ValueError, match='inconsistent.*schema'):
        completed_loss(model(), samples, 'cpu')


def test_ppo_consumes_completed_schema4_samples_and_updates_inventory_weights():
    public = frame()
    samples = completed(public)
    obs = to_tensors(public)
    policy = model()
    with torch.no_grad():
        logits, values, _ = policy(obs)
        actions = torch.tensor([0, 1, 0])
        old_logp = logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    previous = policy.inventory_pool.weight.detach().clone()
    metrics = optimize(policy, torch.optim.AdamW(policy.parameters(), lr=.001), obs,
                       actions, old_logp, torch.tensor([1., -1., .5]), values+1,
                       torch.full_like(values, torch.nan),
                       dict(epochs=1, minibatch=2, target_kl=100.), completed=samples)
    assert metrics['outcome_samples'] == 3 and metrics['outcome_loss'] > 0
    assert all(np.isfinite(value) for value in metrics.values())
    assert not torch.equal(previous, policy.inventory_pool.weight)
