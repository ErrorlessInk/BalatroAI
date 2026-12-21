"""Semantic guards for alternative execution paths, independent of throughput claims."""
import copy
import warnings

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import (behavior_replay, compact_observations, execution_settings, make_optimizer,
                                    measure_transport, policy_forward, precision_comparison)
from balatro_ai.ppo import normalize_actor_advantages, optimize


SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12,
            candidates=4, schema_version=1, action_version=2)


def observations(n=8):
    ent = np.zeros((n, 6, 6), np.float32)
    ent[:, :2, 0] = 1
    ent[:, 0, 1] = 7
    ent[:, 1, 1] = 31
    ent[:, 1, 2] = 1
    cand = np.zeros((n, 4, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, 0, 2] = 0
    cand[:, 1, 2] = 1
    meta = np.zeros((n, 8), np.float32)
    meta[:n//2, 0] = 1
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta,
                          mask=np.tile([1, 1, 0, 0], (n, 1)),
                          **{'global':np.zeros((n, 8), np.float32)}), compact=False)


def rollout(model, obs):
    with torch.no_grad():
        logits, values, _ = policy_forward(model, {k:v.to(next(model.parameters()).device)
                                                   for k,v in obs.items()})
        actions = torch.arange(len(values), device=values.device) % 2
        actions[obs['mask'].sum(-1).to(values.device) == 1] = 0
        logp = logits.log_softmax(-1).gather(1, actions[:,None]).squeeze(1)
    advantages = torch.arange(len(values), device=values.device).float() - 2
    return tuple(x.cpu() for x in (actions, logp, advantages, values + advantages,
                                  torch.full_like(values, torch.nan)))


def test_phase_normalization_ignores_forced_states_and_separates_scales():
    adv = torch.tensor([1., 3., 9999., 100., 200., -9999.])
    actor = torch.tensor([True, True, False, True, True, False])
    hand = torch.tensor([True, True, True, False, False, False])
    actual = normalize_actor_advantages(adv, actor, hand, per_phase=True)
    torch.testing.assert_close(actual, torch.tensor([-1., 1., 0., -1., 1., 0.]))
    pooled = normalize_actor_advantages(adv, actor, hand, per_phase=False)
    torch.testing.assert_close(pooled[actor].mean(), torch.tensor(0.), atol=1e-7, rtol=0)
    torch.testing.assert_close(pooled[actor].std(unbiased=False), torch.tensor(1.))
    assert not pooled[~actor].any()
    assert torch.isfinite(normalize_actor_advantages(adv, ~actor & False, hand, True)).all()


def test_trim_preserves_semantics_and_input_without_fixed_native_dimensions():
    torch.manual_seed(8)
    obs = observations()
    obs['entities'][:, 2:, 1:] = 100  # A padded row stays semantically empty.
    original = {k:v.clone() for k,v in obs.items()}
    trimmed = compact_observations(obs)
    assert trimmed['entities'].shape == (8, 2, 6)
    model = ActorCritic(SPEC, width=16, layers=1, heads=2).eval()
    with torch.no_grad():
        for a,b in zip(model(obs), model(trimmed)):
            torch.testing.assert_close(a,b)
    for k in obs:
        torch.testing.assert_close(obs[k], original[k])


def test_cpu_fallback_is_explicit_and_probability_outputs_stay_fp32():
    model = ActorCritic(SPEC, width=16, layers=1, heads=2)
    cfg = dict(rollout_device='cuda', precision='bf16', fused_optimizer=True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        settings = execution_settings('cpu', cfg)
        opt = make_optimizer(model, cfg)
        outputs = policy_forward(model, observations(), precision='bf16')
    assert settings['rollout_device'] == 'cpu' and settings['precision'] == 'fp32'
    assert not settings['fused_optimizer']
    assert not opt.defaults.get('fused', False)
    assert len(seen) >= 1
    assert all(x.dtype == torch.float32 for x in outputs)


def test_optimizer_keeps_training_hyperparameters():
    model = ActorCritic(SPEC, width=16, layers=1, heads=2)
    opt = make_optimizer(model, dict(lr=.0007, weight_decay=.002))
    assert opt.defaults['lr'] == .0007
    assert opt.defaults['weight_decay'] == .002
    assert opt.defaults['eps'] == 1e-5


def test_forced_decisions_only_train_critics_and_report_phase_counts():
    torch.manual_seed(9)
    model = ActorCritic(SPEC, width=16, layers=1, heads=2)
    obs = observations()
    obs['mask'][:, 1:] = False
    data = rollout(model, obs)
    metrics = optimize(model, torch.optim.Adam(model.parameters(), lr=.001), obs, *data,
                       dict(epochs=1, minibatch=8, phase_advantage_norm=True), completed=[])
    assert metrics['actor_samples'] == 0 and metrics['forced_count'] == 8
    assert metrics['policy_hand_count'] == metrics['policy_macro_count'] == 0
    assert metrics['value_hand_count'] == metrics['value_macro_count'] == 4
    assert metrics['policy_loss'] == metrics['entropy'] == metrics['kl'] == 0
    assert model.policy_hand.weight.grad.abs().sum() == 0
    assert model.policy_macro.weight.grad.abs().sum() == 0
    assert model.value_hand.weight.grad.abs().sum() > 0
    assert all(np.isfinite(v) for v in metrics.values())


def test_nonfinite_gradient_is_rejected_before_optimizer_mutation():
    model = ActorCritic(SPEC, width=16, layers=1, heads=2)
    obs = observations()
    data = list(rollout(model, obs))
    data[3][0] = torch.inf
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match='non-finite'):
        optimize(model, make_optimizer(model, {}), obs, *data, dict(epochs=1, minibatch=8))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_compression_measurement_is_lossless_and_labels_the_bandwidth_bound():
    report = measure_transport(observations(), repeats=2)
    assert report['roundtrip_verified']
    assert report['raw_array_bytes'] > report['trimmed_array_bytes'] > report['compressed_bytes']
    assert report['encode_seconds_median'] >= 0
    assert report['decisions'] == 8
    assert report['required_mbps_at_20000_dps'] == pytest.approx(
        report['compressed_bytes_per_decision'] * 20000 * 8 / 1e6)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires actual CUDA for resident equivalence'))])
def test_same_data_same_order_resident_update_is_equivalent(device):
    torch.manual_seed(18)
    base = ActorCritic(SPEC, width=16, layers=1, heads=2).to(device)
    obs = observations()
    obs['entities'][0, 4, :3] = torch.tensor([1., 7., 4.])
    data = rollout(base, obs)
    models = [copy.deepcopy(base), copy.deepcopy(base)]
    results = []
    for staging, model in zip(['cpu', 'cuda'], models):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.manual_seed(55)
            results.append(optimize(model, make_optimizer(model, {}), obs, *data,
                                   dict(epochs=2, minibatch=4, target_kl=100.,
                                        rollout_device=staging, phase_advantage_norm=True)))
    for a,b in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(a,b, atol=1e-6, rtol=1e-5)
    assert results[0]['updates'] == results[1]['updates'] == 4
    assert results[0]['policy_hand_count'] == results[0]['policy_macro_count'] == 4
    assert results[1]['rollout_cuda'] == int(device == 'cuda')


def test_precision_comparison_uses_only_legal_support_and_recorded_actions():
    model = ActorCritic(SPEC, width=16, layers=1, heads=2)
    obs = observations()
    actions, *_ = rollout(model, obs)
    row = precision_comparison(model, obs, actions, precision='fp32', minibatch=3)
    assert row['greedy_agreement'] == 1.0
    assert row['mean_kl'] == row['sampled_ratio_error_p99'] == 0.0
    assert row['finite'] and row['passes_guard']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires actual CUDA BF16 kernels')
def test_cuda_bf16_forward_and_ppo_loss_boundaries_are_fp32():
    if not torch.cuda.is_bf16_supported():
        pytest.skip('CUDA device does not support BF16')
    torch.manual_seed(19)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4).cuda()
    obs = observations()
    outputs = policy_forward(model, {k:v.cuda() for k,v in obs.items()}, 'bf16')
    assert all(x.dtype == torch.float32 for x in outputs)
    data = rollout(model, obs)
    comparison = precision_comparison(model, obs, data[0], 'bf16')
    assert comparison['finite'] and comparison['passes_guard']
    metrics = optimize(model, make_optimizer(model, dict(fused_optimizer=True)), obs, *data,
                       dict(epochs=1, minibatch=8, rollout_device='cuda', precision='bf16'), completed=[])
    assert metrics['bf16'] == metrics['rollout_cuda'] == metrics['fused_optimizer'] == 1
    assert all(np.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize(('device', 'precision'), [
    ('cpu', 'fp32'), pytest.param('cuda', 'bf16', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='requires actual CUDA actor-to-learner BF16 replay'))])
def test_actual_collection_replays_behavior_probabilities_across_batch_shapes(device, precision):
    from balatro_ai.train import collect
    if device == 'cuda' and not torch.cuda.is_bf16_supported():
        pytest.skip('CUDA device does not support BF16')

    class ChangingPaddingEnv:
        tick = 0

        def packet(self):
            obs = observations(4)
            last = 2 if self.tick % 2 else 4
            obs['entities'][:, last, :3] = torch.tensor([1., 31., float(last)])
            return {k:v.numpy().copy() for k,v in obs.items()}

        def step(self, actions):
            self.tick += 1
            return dict(self.packet(), rewards=np.zeros(4, np.float32), terminated=np.zeros(4, bool),
                        truncated=np.zeros(4, bool), episodes=[], final_observations={},
                        stats=dict(decisions=4, meaningful_decisions=4))

    torch.manual_seed(42)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4).to(device)
    env = ChangingPaddingEnv()
    _, batch, _, _, _ = collect(env, env.packet(), model, 5, device, precision=precision)
    row = behavior_replay(model, batch['obs'], batch['actions'], batch['old_logp'], precision,
                          minibatch=3, old_values=batch['values'].flatten())
    assert row['passes_guard'] and row['finite'] and row['decisions'] == 20
    if device == 'cpu':
        assert row['sampled_log_ratio_abs_max'] < 1e-5
    # A deliberately mismatched behavior snapshot must be rejected, even with legal actions.
    bad = behavior_replay(model, batch['obs'], batch['actions'], batch['old_logp']+.2,
                          precision, minibatch=3)
    assert not bad['passes_guard']


def test_online_benchmark_cannot_qualify_timeout_reset_throughput():
    pytest.importorskip('balatro_native')
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.experiments.performance import _env, _online
    cfg = dict(num_envs=4, num_threads=1, horizon=2, minibatch=8, width=16,
               layers=1, heads=2, max_steps=1, candidates=24, preview_budget=2,
               stakes=[1], epochs=1, precision='fp32', credit_assignment='primitive')
    env = _env(cfg, 1)
    schema = env.spec()
    model = model_from_config(schema, cfg)
    row = _online(schema, model.state_dict(), cfg, 'cpu', 1, updates=1, warmup_updates=0)
    assert not row['passes_guard']
    assert row['censored_transitions'] == 0  # Correct timeout bootstrap is usable for PPO.
    assert row['censored_episodes'] > 0
    assert row['warmup']['censored_episodes'] > 0
