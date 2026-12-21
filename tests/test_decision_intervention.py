"""Fixed-weight policy interventions preserve tapes and paired trial identities."""
from argparse import Namespace
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json

import numpy as np
import pytest
import torch


def module():
    name = 'balatro_ai.experiments.decision_intervention'
    assert importlib.util.find_spec(name) is not None, 'decision intervention is not implemented'
    return importlib.import_module(name)


def offered_actions():
    candidates = np.zeros((3, 3, 40), dtype=np.float32)
    candidates[0, 0, [0, 15]] = [19, 1]
    candidates[0, 1, [0, 7, 10]] = [0, 1, .5]
    candidates[0, 2] = np.nan
    candidates[1, :, 0] = [15, 16, 20]
    candidates[1, :, 15] = 1
    candidates[2, :, 0] = [15, 15.5, 0]
    candidates[2, 1, 15] = 1
    mask = np.array([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=bool)
    logits = np.array([[5., 3., -np.inf], [2., 1., 0.], [5., 4., -np.inf]], np.float32)
    return logits, candidates, mask


def test_prior_subtraction_changes_only_the_existing_preview_prior():
    logits, candidates, mask = offered_actions()
    changed, effective, fallback = module().intervene_logits(logits, candidates, mask, 'prior_off', 4.)
    np.testing.assert_array_equal(changed, [[5., 1., -np.inf], [2., 1., 0.], [5., 4., -np.inf]])
    np.testing.assert_array_equal(effective, mask)
    assert not fallback.any()


def test_no_free_masks_exact_free_types_and_falls_back_if_every_choice_is_free():
    logits, candidates, mask = offered_actions()
    changed, effective, fallback = module().intervene_logits(logits, candidates, mask, 'no_free', 4.)
    np.testing.assert_array_equal(effective, [[0, 1, 0], [1, 1, 1], [1, 1, 0]])
    np.testing.assert_array_equal(fallback, [False, True, False])
    np.testing.assert_array_equal(changed, [[-np.inf, 3., -np.inf], [2., 1., 0.], [5., 4., -np.inf]])


def test_combined_intervention_is_compositional_and_never_mutates_inputs():
    data = offered_actions()
    before = deepcopy(data)
    changed, effective, fallback = module().intervene_logits(*data, 'both', 4.)
    assert changed[0, 1] == 1 and np.isneginf(changed[0, 0])
    assert effective[0].tolist() == [False, True, False] and fallback[1]
    for actual, original in zip(data, before):
        np.testing.assert_array_equal(actual, original)
    with pytest.raises(ValueError, match='mode'):
        module().intervene_logits(*data, 'invented', 4.)
    with pytest.raises(ValueError, match='legal'):
        module().intervene_logits(data[0], data[1], np.zeros_like(data[2]), 'baseline', 4.)


def test_trial_plan_keeps_public_randomness_separate_and_uses_requested_indices():
    from balatro_ai.evaluation_utils import public_seed_for, seed_for
    trials = module().trial_plan(episodes=2, index_start=40000, decks=['b_red', 'b_green'])
    assert [(r['deck'], r['index']) for r in trials] == [
        ('b_red', 40000), ('b_red', 40001), ('b_green', 40000), ('b_green', 40001)]
    for row in trials:
        assert row['seed'] == seed_for('validation', row['deck'], 1, row['index'])
        assert int(row['public_sampler_seed']) == public_seed_for('validation', row['deck'], 1, row['index'])


def frozen_model(max_steps=500):
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.env import NativeEnv
    cfg = dict(width=8, layers=1, heads=2, candidates=23, preview_budget=2,
               max_steps=max_steps, score_prior=4.)
    schema = NativeEnv(num_envs=1, num_threads=1, candidates=23, preview_budget=2).spec()
    model = model_from_config(schema, cfg).eval().requires_grad_(False)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return model, schema, cfg


def test_four_native_cpu_games_are_paired_frozen_and_count_only_active_lanes():
    pytest.importorskip('balatro_native')
    torch.set_num_threads(1)
    m = module()
    model, schema, cfg = frozen_model()
    before = {key:value.clone() for key, value in model.state_dict().items()}
    trials = m.trial_plan(episodes=1, index_start=40000, decks=['b_red'])
    results = {mode:m.evaluate_mode(model, schema, cfg, trials, mode, device='cpu',
                                    num_envs=1, threads=1) for mode in m.MODES}
    for mode, result in results.items():
        assert result['metrics']['episodes'] == 1 and result['metrics']['quality_valid']
        row = result['episodes'][0]
        assert row['index'] == 40000 and row['public_sampler_seed'] == trials[0]['public_sampler_seed']
        assert result['behavior']['raw_decisions'] == row['steps']
        assert row['decision_diagnostics']['raw_decisions'] == row['steps']
        assert result['behavior']['meaningful_decisions'] <= row['steps']
        if mode in ('no_free', 'both'):
            assert result['behavior']['free_reorders'] == 0
        if mode != 'baseline':
            assert not result['same_state'] and not result['arithmetic']
    baseline = results['baseline']
    assert set(baseline['same_state']) == set(m.MODES) - {'baseline'}
    for comparison in baseline['same_state'].values():
        assert comparison['states'] == baseline['behavior']['raw_decisions']
    assert baseline['arithmetic']['states'] == baseline['behavior']['raw_decisions']
    paired = m.paired_outcomes({key:value['episodes'] for key,value in results.items()}, trials)
    assert set(paired) == set(m.MODES) - {'baseline'}
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_censored_native_trial_saves_failure_evidence_and_provenance(tmp_path):
    pytest.importorskip('balatro_native')
    m = module()
    model, schema, cfg = frozen_model(max_steps=1)
    checkpoint = tmp_path/'frozen.pt'
    torch.save(dict(format_version=1, schema=schema, config=cfg, model=model.state_dict(),
                    progress=dict(update=0, steps=0)), checkpoint)
    contents = checkpoint.read_bytes()
    output = tmp_path/'probe.json'
    args = Namespace(checkpoint=str(checkpoint), output=str(output), device='cpu',
                     episodes=1, index_start=40000, decks=['b_red'], modes=['baseline'],
                     num_envs=1, threads=1, torch_threads=1)
    with pytest.raises(ValueError, match='quality'):
        m.run(args)
    report = json.loads(output.read_text())
    assert report['status'] == 'failed' and report['quality_valid'] is False
    assert report['checkpoint_sha256'] == hashlib.sha256(contents).hexdigest()
    assert report['error']['evidence']['episodes'][0]['reason'] == 'step_limit'
    assert report['config_sha256']
    assert 'balatro_ai/experiments/decision_intervention.py' in report['source']['files']
    assert checkpoint.read_bytes() == contents
    with pytest.raises(ValueError, match='exists'):
        m.run(args)
