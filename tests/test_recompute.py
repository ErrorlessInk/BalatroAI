"""Recomputed activations in the learner (config ``recompute_activations``): the attention blocks keep
no intermediate results for the backward pass and run their forward again there. Same operations,
so the same gradients and the same trained weights; only the memory differs (12-01: the laptop's
learner holds 10.4 GB on the GPU, which Windows counts against system memory, and overlapped
collection does not fit next to it)."""
import copy
import warnings

import numpy as np
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import optimize

SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12, candidates=4, schema_version=1, action_version=2)


def observations(n=32, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 6, 6), np.float32)
    for i, k in enumerate(rng.integers(2, 7, n)):
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 4, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, :, 7:] = rng.normal(size=(n, 4, 5))
    meta = np.zeros((n, 8), np.float32)
    meta[: n // 2, 0] = 1
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=np.ones((n, 4), np.uint8),
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def gradients(model, obs):
    model.zero_grad()
    logits, value, win = model(obs)
    (logits.log_softmax(-1)[:, 0].sum() + value.square().sum() + win.sum()).backward()
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def saved_bytes(model, obs):
    """Bytes the forward pass keeps for the backward pass."""
    total = []

    def pack(t):
        total.append(t.numel() * t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        logits, value, win = model(obs)
    return sum(total)


def test_recomputation_keeps_less_for_the_backward_pass():
    torch.manual_seed(5)
    model = ActorCritic(SPEC, width=64, layers=4, heads=4).train()
    obs = observations(64)
    plain = saved_bytes(model, obs)
    model.recompute = True
    assert saved_bytes(model, obs) < 0.6 * plain


def test_recomputed_blocks_give_the_same_gradients():
    torch.manual_seed(1)
    plain = ActorCritic(SPEC, width=32, layers=3, heads=4).train()
    twin = copy.deepcopy(plain)
    twin.recompute = True
    obs = observations()
    a, b = gradients(plain, obs), gradients(twin, obs)
    assert a.keys() == b.keys() and any(k.startswith('blocks.') for k in a)
    for name in a:
        assert torch.equal(a[name], b[name]), name


def test_recomputing_outputs_nothing_different_and_needs_gradients():
    torch.manual_seed(2)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4).eval()
    obs = observations()
    with torch.no_grad():
        before = model(obs)
        model.recompute = True
        after = model(obs)                      # no gradient: the blocks run as usual
    for x, y in zip(before, after):
        assert torch.equal(x, y)


def test_ppo_trains_the_same_weights_with_recomputation():
    torch.manual_seed(3)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4)
    twin = copy.deepcopy(model)
    obs = observations(48)
    n = 48
    actions = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        old = policy_forward(model, obs)[0].log_softmax(-1)[:, 0]
    adv, ret = torch.linspace(-1, 1, n), torch.linspace(1, -1, n)
    results = []
    for m, recompute in ((model, False), (twin, True)):
        cfg = dict(epochs=1, minibatch=16, target_kl=100., rollout_device='cpu', precision='fp32',
                   recompute_activations=recompute)
        torch.manual_seed(4)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            results.append(optimize(m, make_optimizer(m, cfg), obs, actions, old, adv, ret,
                                    torch.full((n,), float('nan')), cfg))
    for (name, a), b in zip(model.named_parameters(), twin.parameters()):
        assert torch.equal(a, b), name
    assert not getattr(twin, 'recompute', False), 'the switch is left on after learning'
