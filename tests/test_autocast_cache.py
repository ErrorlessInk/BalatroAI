"""bf16 autocast without its weight-copy cache (performance.autocast_scope, 12-01): the same outputs
and gradients as with it, because a forward of these models casts each weight once. The cache's
lock deadlocked overlapped collection against the compiling learner. Needs CUDA; attention runs on
the deterministic math kernel so two passes can be compared bit for bit."""
import copy

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import policy_forward

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA (bf16 autocast)')

SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12, candidates=4, schema_version=1, action_version=2)


def observations(n=24, seed=0):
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
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), device='cuda', compact=False)


def run(model, obs, cache, recompute=False):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    model.zero_grad()
    model.recompute = recompute
    with sdpa_kernel(SDPBackend.MATH):
        if cache is None:
            outputs = policy_forward(model, obs, 'bf16')
        else:
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, cache_enabled=cache):
                outputs = tuple(x.float() for x in model(obs))
        (outputs[0].log_softmax(-1)[:, 0].sum() + outputs[1].square().sum() + outputs[2].sum()).backward()
    return [x.detach().clone() for x in outputs], {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize('recompute', [False, True])
def test_without_the_cache_outputs_and_gradients_are_the_same(recompute):
    torch.manual_seed(31)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4).cuda().train()
    obs = observations()
    out_a, grad_a = run(model, obs, cache=True, recompute=recompute)
    out_b, grad_b = run(model, obs, cache=True, recompute=recompute)
    for x, y in zip(out_a, out_b):
        assert torch.equal(x, y), 'the reference does not repeat; the comparison would mean nothing'
    out_c, grad_c = run(model, obs, cache=None, recompute=recompute)   # the project's scope: no cache
    for x, y in zip(out_a, out_c):
        assert torch.equal(x, y)
    assert grad_a.keys() == grad_c.keys()
    for name in grad_a:
        assert torch.equal(grad_a[name], grad_c[name]), name
