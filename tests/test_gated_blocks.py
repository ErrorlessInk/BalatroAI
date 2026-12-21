"""GTrXL-style GRU gates in place of the residual sums (author 12-04, scheme A).

Parisotto et al., "Stabilizing Transformers for Reinforcement Learning" (ICML 2020), Eqs. 6 and 8: each
sub-layer's output y = ReLU(sublayer(LayerNorm(x))) is merged into the stream x by
    r = σ(W_r y + U_r x),  z = σ(W_z y + U_z x − b_g),  ĥ = tanh(W_g y + U_g (r ⊙ x)),
    x ← (1 − z) ⊙ x + z ⊙ ĥ,
with b_g = 2 at the start, so a block first passes its input almost unchanged."""
import warnings

import pytest
import torch
from torch.nn import functional as F

from balatro_ai.checkpoint import model_from_config
from balatro_ai.model import ActorCritic, AttentionBlock, GRUGate
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import optimize
from balatro_ai.reward_schedule import validate_resume_config
from tests.test_learner_rows import SPEC, rollout


def test_gate_follows_the_papers_equations():
    torch.manual_seed(0)
    gate = GRUGate(16, bias=2.)
    with torch.no_grad():
        for p in gate.parameters():
            p.normal_(0, .3)
    x, y = torch.randn(3, 5, 16), torch.randn(3, 5, 16)
    wr, wz, wg = gate.wy.weight.split(16)
    br, bz, bg = gate.wy.bias.split(16)
    ur, uz = gate.ux.weight.split(16)
    r = torch.sigmoid(y @ wr.T + br + x @ ur.T)
    z = torch.sigmoid(y @ wz.T + bz + x @ uz.T)
    h = torch.tanh(y @ wg.T + bg + (r * x) @ gate.ug.weight.T)
    torch.testing.assert_close(gate(x, y), (1 - z) * x + z * h)


def test_gate_starts_almost_as_the_identity():
    gate = GRUGate(16, bias=2.)
    r_bias, z_bias, g_bias = gate.wy.bias.detach().split(16)
    assert torch.equal(z_bias, torch.full((16,), -2.))
    assert not r_bias.any() and not g_bias.any()
    assert gate.ux.bias is None and gate.ug.bias is None


def test_a_gated_block_puts_relu_of_each_sublayer_through_its_gate():
    torch.manual_seed(1)
    block = AttentionBlock(16, 4, gate='gru', gate_bias=2.)
    x = torch.randn(2, 5, 16)
    allowed = torch.ones(2, 5, dtype=torch.bool)
    q, k, v = block.qkv(block.norm1(x)).reshape(2, 5, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    attended = block.out(F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None, None, :])
                         .transpose(1, 2).reshape(2, 5, 16))
    y = block.gate1(x, F.relu(attended))
    torch.testing.assert_close(block(x, allowed), block.gate2(y, F.relu(block.ff(block.norm2(y)))))


def test_the_default_block_is_unchanged():
    torch.manual_seed(2)
    block = AttentionBlock(16, 4)
    assert sorted(n for n, _ in block.named_parameters()) == sorted(
        ['norm1.weight', 'norm1.bias', 'qkv.weight', 'qkv.bias', 'out.weight', 'out.bias', 'norm2.weight',
         'norm2.bias', 'ff.0.weight', 'ff.0.bias', 'ff.2.weight', 'ff.2.bias'])
    x = torch.randn(2, 5, 16)
    allowed = torch.ones(2, 5, dtype=torch.bool)
    q, k, v = block.qkv(block.norm1(x)).reshape(2, 5, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    y = x + block.out(F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None, None, :])
                      .transpose(1, 2).reshape(2, 5, 16))
    torch.testing.assert_close(block(x, allowed), y + block.ff(block.norm2(y)))


def test_the_config_builds_gated_blocks_and_the_default_does_not():
    gated = model_from_config(SPEC, dict(width=32, layers=2, heads=4, block_gate='gru', gate_bias=2.))
    plain = model_from_config(SPEC, dict(width=32, layers=2, heads=4))
    assert all(isinstance(b.gate1, GRUGate) and isinstance(b.gate2, GRUGate) for b in gated.blocks)
    assert all(b.gate1 is None and b.gate2 is None for b in plain.blocks)
    extra = sum(p.numel() for p in gated.parameters()) - sum(p.numel() for p in plain.parameters())
    assert extra == 2 * 2 * (32 * 96 + 96 + 32 * 64 + 32 * 32)     # two blocks, two gates each


def test_an_unknown_gate_is_refused():
    with pytest.raises(ValueError):
        AttentionBlock(16, 4, gate='highway')


def test_a_resume_may_not_change_the_gate():
    with pytest.raises(ValueError, match='block_gate'):
        validate_resume_config(dict(block_gate='gru'), dict())
    validate_resume_config(dict(block_gate='gru'), dict(block_gate='gru'))
    validate_resume_config(dict(), dict(block_gate='residual'))


def test_a_gated_model_trains_and_recompute_gives_the_same_gradients():
    obs, keep = rollout()
    torch.manual_seed(3)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4, block_gate='gru')
    n = len(keep)
    actions = torch.randint(0, 4, (n,), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        old = policy_forward(model, obs)[0].log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    cfg = dict(epochs=1, minibatch=16, target_kl=100., rollout_device='cpu', precision='fp32')
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        metrics = optimize(model, make_optimizer(model, cfg), obs, actions, old, torch.randn(n), torch.randn(n),
                           torch.full((n,), float('nan')), cfg)
    assert all(torch.isfinite(torch.tensor(v)) for v in (metrics['policy_loss'], metrics['value_loss']))
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items() if '.gate' in k)

    grads = []
    for recompute in (False, True):
        model.zero_grad()
        model.recompute = recompute
        logits, value, _ = model(obs)
        (logits.masked_fill(~obs['mask'], 0).sum() + value.sum()).backward()
        grads.append([p.grad.clone() for p in model.parameters() if p.grad is not None])
    model.recompute = False
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)
