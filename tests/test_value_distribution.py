"""The categorical value head (HL-Gauss, AlphaDefect's critic): balatro_ai/value_dist.py, the model's
``value_bins`` heads, their loss in PPO, and the surgery that adds them to a trained checkpoint."""
import copy
import warnings

import numpy as np
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import optimize
from balatro_ai.value_dist import expectation, hl_gauss_targets, support

SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12, candidates=4, schema_version=1, action_version=2)
RANGE = (-1.5, 1.75)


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
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def test_hl_gauss_targets_are_distributions_centred_on_the_return():
    s = support(*RANGE, 65)
    assert s.shape == (65,) and s[0] > RANGE[0] and s[-1] < RANGE[1]
    y = torch.tensor([-1.2, -0.37, 0., 0.81, 1.5])
    t = hl_gauss_targets(y, *RANGE, 65)
    assert t.shape == (5, 65) and torch.all(t >= 0)
    torch.testing.assert_close(t.sum(1), torch.ones(5))
    width = (RANGE[1] - RANGE[0]) / 65
    assert torch.all((t @ s - y).abs() < width / 4)
    # A return outside the range counts as its edge.
    edge = hl_gauss_targets(torch.tensor([-9., 9.]), *RANGE, 65) @ s
    assert edge[0] < RANGE[0] + width and edge[1] > RANGE[1] - width


def test_expectation_of_a_target_distribution():
    s = support(*RANGE, 65)
    y = torch.linspace(-1.4, 1.6, 9)
    logits = hl_gauss_targets(y, *RANGE, 65).clamp_min(1e-12).log()
    torch.testing.assert_close(expectation(logits, s), y, atol=0.02, rtol=0)


def test_a_new_distribution_head_changes_no_output():
    torch.manual_seed(3)
    plain = ActorCritic(SPEC, width=32, layers=2, heads=4).eval()
    dist = ActorCritic(SPEC, width=32, layers=2, heads=4, value_bins=65, value_range=RANGE).eval()
    missing, unexpected = dist.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('value_dist_') for k in missing) and missing
    obs = observations()
    with torch.no_grad():
        a = plain(obs)
        b = dist(obs, value_dist=True)
    for x, y in zip(a, b[:3]):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert torch.all(b[3] == 0)


def test_value_from_the_distribution_is_its_expectation():
    torch.manual_seed(4)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4, value_bins=33, value_range=RANGE, value_from='categorical').eval()
    for head in (model.value_dist_hand, model.value_dist_macro):
        torch.nn.init.normal_(head.weight, std=0.3)
    obs = observations()
    with torch.no_grad():
        _, value, _, logits = model(obs, value_dist=True)
    torch.testing.assert_close(value, expectation(logits, support(*RANGE, 33)))


def test_ppo_trains_the_distribution_toward_the_returns():
    torch.manual_seed(5)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4, value_bins=33, value_range=RANGE)
    obs = observations(32)
    n = 32
    actions = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        logits = policy_forward(model, obs)[0]
    old = logits.log_softmax(-1)[:, 0]
    returns = torch.where(torch.arange(n) % 2 == 0, torch.tensor(1.2), torch.tensor(-0.8))
    cfg = dict(epochs=1, minibatch=8, target_kl=100., rollout_device='cpu', precision='fp32', value_dist_coef=1.0, lr=3e-3)
    opt = make_optimizer(model, cfg)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        first = optimize(model, opt, obs, actions, old, torch.zeros(n), returns, torch.full((n,), float('nan')), cfg)
        for _ in range(40):
            last = optimize(model, opt, obs, actions, old, torch.zeros(n), returns, torch.full((n,), float('nan')), cfg)
    assert 'value_dist_loss' in first and last['value_dist_loss'] < 0.6 * first['value_dist_loss']
    with torch.no_grad():
        dist = model(obs, value_dist=True)[3]
    mean = expectation(dist, support(*RANGE, 33))
    assert (mean[0::2].mean() - mean[1::2].mean()) > 1.0


def test_a_model_without_the_head_trains_as_before():
    torch.manual_seed(6)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4)
    twin = copy.deepcopy(model)
    obs = observations(16)
    n = 16
    actions = torch.zeros(n, dtype=torch.long)
    old = policy_forward(model, obs)[0].log_softmax(-1)[:, 0].detach()
    cfg = dict(epochs=1, minibatch=8, target_kl=100., rollout_device='cpu', precision='fp32')
    results = []
    for m in (model, twin):
        torch.manual_seed(7)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            results.append(optimize(m, make_optimizer(m, cfg), obs, actions, old, torch.linspace(-1, 1, n),
                                    torch.linspace(-1, 1, n), torch.full((n,), float('nan')), cfg))
    assert 'value_dist_loss' not in results[0]
    for a, b in zip(model.parameters(), twin.parameters()):
        assert torch.equal(a, b)


def test_surgery_adds_the_head_and_keeps_every_output(tmp_path):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.experiments.surgery import add_value_distribution
    torch.manual_seed(8)
    config = dict(width=32, layers=2, heads=4)
    model = ActorCritic(SPEC, **config)
    source = tmp_path / 'source.pt'
    torch.save(dict(format_version=1, schema=SPEC, config=config, progress=dict(update=10, steps=100),
                    model=model.state_dict(), optimizer=torch.optim.Adam(model.parameters()).state_dict()), source)
    state = add_value_distribution(source, tmp_path / 'target.pt', bins=65, lo=RANGE[0], hi=RANGE[1])
    assert state['config']['value_bins'] == 65 and state['config']['value_from'] == 'scalar'
    grown, _ = load_model_checkpoint(tmp_path / 'target.pt')
    obs = observations()
    with torch.no_grad():
        for x, y in zip(model.eval()(obs), grown.eval()(obs)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
