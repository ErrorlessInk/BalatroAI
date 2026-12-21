"""The architecture sub-study must preserve workload and paired trial identities."""
import json
from types import SimpleNamespace

import torch

from balatro_ai.experiments import architecture


def test_architecture_protocol_pairs_seeds_and_keeps_the_workload(monkeypatch, tmp_path):
    cfg = dict(num_envs=16, horizon=8, minibatch=32, candidates=64, preview_budget=16,
               num_threads=2, torch_threads=1, max_steps=1500, heads=4, score_prior=.7,
               precision='fp32', rollout_device='cpu', fused_optimizer=False, stakes=[1])
    path = tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    spec = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12,
                candidates=64, schema_version=3, action_version=2, center_count=300)
    monkeypatch.setattr(architecture, '_env', lambda *_:SimpleNamespace(spec=lambda:spec))
    calls = []

    def online(schema, initial, actual, device, seed, updates, warmup):
        calls.append((dict(actual), seed, updates, warmup))
        assert schema == spec
        return dict(config=actual, seed=seed, passes_guard=True,
                    applied_dps=1000/actual['width'], meaningful_dps=500/actual['width'],
                    cuda_peak_allocated_mib=actual['width'], generated=128, accepted=128,
                    stats=dict(decisions=128, meaningful_decisions=64))

    monkeypatch.setattr(architecture, '_online_record', online)
    result = architecture.benchmark(SimpleNamespace(config=str(path), performance_report=None,
                                    output=str(tmp_path/'result.json'), device='cpu', checkpoint=None,
                                    seed=123, repeats=3, updates=3, warmup_updates=1))
    assert len(calls) == 9
    expected = {(2,96), (3,128), (4,192)}
    for start in (0,3,6):
        group = calls[start:start+3]
        assert {(row[0]['layers'], row[0]['width']) for row in group} == expected
        assert len({row[1] for row in group}) == 1
    assert len({row[1] for row in calls}) == 3
    for actual, seed, updates, warmup in calls:
        assert updates == 3 and warmup == 1
        for key in ('num_envs', 'horizon', 'minibatch', 'candidates', 'preview_budget',
                    'heads', 'precision', 'rollout_device', 'fused_optimizer', 'score_prior'):
            assert actual[key] == cfg[key]
    assert [r['parameters'] for r in result['architectures']] == sorted(r['parameters'] for r in result['architectures'])
    assert result['learning_quality_measured'] is False
    assert result['architecture_recommendation'] is None
    assert result['fastest_observed']['architecture'] == '2x96'
    assert json.loads((tmp_path/'result.json').read_text())['status'] == 'complete'


def test_recommendation_loader_requires_completed_qualifying_performance(tmp_path):
    report = tmp_path/'performance.json'
    report.write_text(json.dumps(dict(status='running', recommendation=None)))
    import pytest
    with pytest.raises(ValueError, match='completed'):
        architecture.load_configuration(None, report)
    expected = dict(num_envs=512, horizon=32, minibatch=2048)
    report.write_text(json.dumps(dict(status='complete', recommendation=dict(config=expected))))
    assert architecture.load_configuration(None, report) == expected


def test_checkpoint_initializes_only_its_matching_architecture():
    spec = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=12,
                candidates=64, schema_version=3, action_version=2, center_count=300)
    cfg = dict(width=16, layers=1, heads=4, score_prior=.7)
    model = architecture.model_from_config(spec, cfg)
    saved = {k:torch.full_like(v,.25) for k,v in model.state_dict().items()}
    checkpoint = dict(config=cfg, schema=spec, model=saved)
    actual, _, source = architecture._initial_state(spec, cfg, 1, checkpoint)
    assert source == 'matching_checkpoint'
    for key in saved:
        torch.testing.assert_close(actual[key], saved[key])
    other, _, source = architecture._initial_state(spec, {**cfg, 'width':32}, 1, checkpoint)
    assert source == 'fresh' and other['center.weight'].shape[-1] == 32
