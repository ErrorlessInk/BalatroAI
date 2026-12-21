"""PPO on chosen rows of a rollout without copying them (``optimize(..., rows=...)``).

The trainer leaves censored decisions out of an update. It used to copy every kept row of the
rollout first (12-01: 3.9 GB of a 2,048-lane rollout on the laptop, enough to keep overlapped
collection from fitting); with ``rows`` the rollout is read in place. The minibatches hold the
same rows in the same order and the same shapes, so the trained weights are equal bit for bit."""
import copy
import warnings

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import optimize
from balatro_ai.sparse_rows import SparseRows

SPEC = dict(global_dim=8, entity_count=9, entity_dim=6, candidate_dim=12, candidates=5, schema_version=1, action_version=2)


def rollout(n=60, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 9, 6), np.float32)
    for i, k in enumerate(rng.integers(2, 6, n)):
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 5, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, :, 7:] = rng.normal(size=(n, 5, 5))
    cand[:, 4] = 0                                   # an empty candidate slot
    mask = np.ones((n, 5), np.uint8)
    mask[:, 4] = 0
    meta = np.zeros((n, 8), np.float32)
    meta[::2, 0] = 1
    keep = np.ones(n, bool)
    keep[[3, 17, 18, 40]] = False                    # censored, and holding more entities than any kept row
    ent[~keep, :9, 0] = 1
    ent[~keep, :9, 1] = 7
    obs = to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=mask,
                          **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)
    return obs, torch.from_numpy(keep)


def packed(obs):
    out = dict(obs)
    for k in ('entities', 'candidates'):
        out[k] = SparseRows.from_blocks([obs[k].numpy()])
    return out


def train(obs, keep, use_rows, seed=3):
    torch.manual_seed(seed)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4)
    n = len(keep)
    rng = torch.Generator().manual_seed(9)
    actions = torch.randint(0, 4, (n,), generator=rng)
    adv, ret = torch.randn(n, generator=rng), torch.randn(n, generator=rng)
    dense = {k: (v[torch.arange(n)] if isinstance(v, SparseRows) else v) for k, v in obs.items()}
    with torch.no_grad():
        old = policy_forward(model, dense)[0].log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    cfg = dict(epochs=2, minibatch=16, target_kl=100., rollout_device='cpu', precision='fp32')
    rows = keep.nonzero().squeeze(1)
    if use_rows:
        args = (obs, actions[keep], old[keep], adv[keep], ret[keep], torch.full((len(rows),), float('nan')))
        kwargs = dict(rows=rows)
    else:
        selected = {k: v[keep] for k, v in obs.items()}
        args = (selected, actions[keep], old[keep], adv[keep], ret[keep], torch.full((len(rows),), float('nan')))
        kwargs = {}
    torch.manual_seed(4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        metrics = optimize(model, make_optimizer(model, cfg), *args, cfg, **kwargs)
    return model, metrics


@pytest.mark.parametrize('pack', [False, True])
def test_training_on_rows_in_place_equals_training_on_their_copy(pack):
    obs, keep = rollout()
    if pack:
        obs = packed(obs)
    copied, m1 = train(obs, keep, use_rows=False)
    in_place, m2 = train(obs, keep, use_rows=True)
    for (name, a), b in zip(copied.named_parameters(), in_place.parameters()):
        assert torch.equal(a, b), name
    for key in ('policy_loss', 'value_loss', 'actor_samples', 'value_hand_count'):
        assert m1[key] == m2[key], key


def test_rows_must_match_the_targets():
    obs, keep = rollout()
    model = ActorCritic(SPEC, width=32, layers=1, heads=4)
    n = int(keep.sum())
    cfg = dict(epochs=1, minibatch=16, target_kl=100., rollout_device='cpu', precision='fp32')
    with pytest.raises(ValueError):
        optimize(model, make_optimizer(model, cfg), obs, torch.zeros(n, dtype=torch.long), torch.zeros(n),
                 torch.zeros(n), torch.zeros(n), torch.full((n,), float('nan')), cfg,
                 rows=keep.nonzero().squeeze(1)[:-1])
