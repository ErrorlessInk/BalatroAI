"""Frozen input interventions must preserve worlds, trial identities and denominators."""
from copy import deepcopy
import importlib
import importlib.util
import hashlib
import json
import math
from argparse import Namespace

import numpy as np
import pytest
import torch


def intervention():
    name = 'balatro_ai.experiments.information_intervention'
    assert importlib.util.find_spec(name) is not None, 'information intervention is not implemented'
    return importlib.import_module(name)


def packet():
    return {
        'global': np.arange(1, 2225, dtype=np.float32).reshape(2, 1112),
        'entities': np.ones((2, 3, 57), np.float32),
        'inventory': np.ones((2, 128, 8), np.float32),
        'candidates': np.arange(1, 321, dtype=np.float32).reshape(2, 4, 40),
        'mask': np.ones((2, 4), np.uint8),
        'meta': np.ones((2, 8), np.float32),
    }


def test_deck_mask_removes_old_and_new_channels_without_changing_actions_or_source():
    original = packet()
    before = deepcopy(original)
    masked = intervention().mask_observation(original, 'mask_deck')
    for start, stop in [(230, 232), (256, 984), (1104, 1110)]:
        assert not masked['global'][:, start:stop].any()
    # Both Red-Seal Steel rank blocks are part of the old inventory, too.
    assert not masked['global'][:, 606:620].any()
    assert not masked['global'][:, 970:984].any()
    assert not masked['inventory'].any()
    assert not masked['candidates'][:, :, 32:40].any()
    np.testing.assert_array_equal(masked['candidates'][:, :, :32], original['candidates'][:, :, :32])
    for key in ('entities', 'mask', 'meta'):
        np.testing.assert_array_equal(masked[key], original[key])
    for column in (229, 232, 255, 984, 1092, 1103, 1110, 1111):
        np.testing.assert_array_equal(masked['global'][:, column], original['global'][:, column])
    for key, value in before.items():
        np.testing.assert_array_equal(original[key], value)


def test_history_mask_isolates_new_counters_and_preserves_whole_run_history():
    original = packet()
    masked = intervention().mask_observation(original, 'mask_history')
    assert not masked['global'][:, 1092:1104].any()
    assert not masked['entities'][:, :, 56].any()
    np.testing.assert_array_equal(masked['global'][:, :1092], original['global'][:, :1092])
    np.testing.assert_array_equal(masked['global'][:, 1104:], original['global'][:, 1104:])
    np.testing.assert_array_equal(masked['entities'][:, :, :56], original['entities'][:, :, :56])
    for key in ('inventory', 'candidates', 'mask', 'meta'):
        np.testing.assert_array_equal(masked[key], original[key])
    assert original['global'][:, 1092:1104].all() and original['entities'][:, :, 56].all()
    with pytest.raises(ValueError, match='mode'):
        intervention().mask_observation(original, 'mask_everything')


def test_trial_plan_uses_reserved_validation_indices_and_independent_public_stream():
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    rows = intervention().trial_plan()
    assert len(rows) == 480
    assert {(r['deck'], r['index']) for r in rows} == {
        (d, i) for d in DECKS for i in range(10000, 10032)}
    assert len({r['seed'] for r in rows}) == 480
    for row in rows:
        assert row['split'] == 'validation' and row['stake'] == 1
        assert row['seed'] == seed_for('validation', row['deck'], 1, row['index'])
        assert int(row['public_sampler_seed']) == public_seed_for('validation', row['deck'], 1, row['index'])
        assert row['seed'] != seed_for('test', row['deck'], 1, row['index'])
    ordinary = {seed_for('validation', d, 1, i) for d in DECKS for i in range(32)}
    assert not ordinary.intersection(r['seed'] for r in rows)


def test_same_state_kl_uses_legal_actions_and_counts_only_active_states():
    full = np.array([[math.log(.75), math.log(.25), float('nan')], [0., 0., 1e9]])
    masked = np.array([[math.log(.25), math.log(.75), 1e9], [1., 0., float('nan')]])
    legal = np.array([[1, 1, 0], [1, 1, 0]], dtype=bool)
    metrics = intervention().policy_comparison(full, masked, legal, np.array([True, False]))
    assert metrics['states'] == metrics['action_disagreements'] == 1
    assert metrics['kl_sum'] == pytest.approx(.5*math.log(3))
    assert metrics['max_kl'] == pytest.approx(.5*math.log(3))
    same = intervention().policy_comparison(full, full, legal, np.ones(2, bool))
    assert same['action_disagreements'] == 0 and same['kl_sum'] == pytest.approx(0)
    bad = full.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        intervention().policy_comparison(bad, masked, legal, np.ones(2, bool))


def test_behavior_rates_condition_clear_probability_on_real_tactical_opportunities():
    c = np.zeros((4, 3, 40), np.float32)
    c[:, 0, 0] = 19  # Hand rearrangement.
    c[:, 0, 15] = 1
    c[:, 1, 0] = 0  # Play hand.
    c[:, 1, 7] = 1
    c[:, 1, 10] = [1.1, .99, 10., 10.]
    c[:, 2, 7] = 1
    c[:, 2, 10] = 100.  # Padded illegal candidate must not create an opportunity.
    p = {'candidates':c, 'mask':np.tile([1, 1, 0], (4, 1)),
         'meta':np.zeros((4, 8), np.float32)}
    p['meta'][:, 0] = [1, 1, 3, 1]
    logits = np.array([[math.log(.6), math.log(.4), 1000.],
                       [math.log(.25), math.log(.75), 1000.], [0., 1., 1000.], [0., 1., 1000.]])
    counts = intervention().behavior_counts(p, logits, np.array([True, True, True, False]))
    summary = intervention().summarize_behavior(counts)
    assert summary['decisions'] == 3 and summary['tactical_decisions'] == 2
    assert summary['tactical_free_reorders'] == 1
    assert summary['tactical_free_reorder_share'] == .5
    assert summary['preview_low_clear_opportunities'] == 1
    assert summary['preview_low_clear_chosen'] == 0
    assert summary['preview_low_clear_availability_rate'] == .5
    assert summary['preview_low_clear_chosen_rate'] == 0
    assert summary['preview_low_clear_probability_mean'] == pytest.approx(.4)


def outcome(trial, *, ante=1, max_ante=1, rounds=0, won=False):
    return dict(trial, ante=ante, max_ante=max_ante, rounds=rounds, won=won,
                furthest_cleared=24 if won else 0, steps=10,
                reason='win' if won else 'loss', truncated=False)


def test_paired_outcomes_use_historical_reach_and_reject_missing_censored_or_wrong_seeds():
    m = intervention()
    trials = m.trial_plan()[:2]
    full = [outcome(trials[0], ante=3, max_ante=4, rounds=8),
            outcome(trials[1], ante=9, max_ante=9, rounds=24, won=True)]
    masked = [outcome(t) for t in trials]
    metrics = m.outcome_metrics(full, trials)
    assert metrics['episodes'] == 2 and metrics['wins'] == 1
    assert metrics['reach_ante4'] == 1 and metrics['mean_max_ante'] == 6.5
    assert metrics['mean_rounds'] == 16
    paired = m.paired_outcomes({'full':full, 'mask_deck':list(reversed(masked)),
                              'mask_history':masked}, trials)
    assert len(paired['episodes']) == 2
    assert paired['comparisons']['mask_deck']['full_minus_mask_mean_rounds'] == 16
    assert paired['comparisons']['mask_deck']['full_wins_mask_loses'] == 1
    for changed in [full[:1], [full[0], full[0]],
                    [dict(full[0], reason='step_limit', truncated=True), full[1]],
                    [dict(full[0], seed='different'), full[1]],
                    [dict(full[0], max_ante=2), full[1]]]:
        with pytest.raises(ValueError):
            m.outcome_metrics(changed, trials)


def test_real_cpu_rollout_keeps_frozen_weights_and_separate_same_state_diagnostics():
    pytest.importorskip('balatro_native')
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.env import NativeEnv
    m = intervention()
    torch.set_num_threads(1)
    cfg = dict(width=8, layers=1, heads=2, candidates=23, preview_budget=2,
               max_steps=500, score_prior=4.)
    schema = NativeEnv(num_envs=1, num_threads=1, candidates=23, preview_budget=2).spec()
    model = model_from_config(schema, cfg).eval().requires_grad_(False)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    before = {k:v.clone() for k,v in model.state_dict().items()}
    trials = m.trial_plan()[:1]
    result = m.evaluate_mode(model, schema, cfg, trials, 'full',
                             device='cpu', num_envs=1, threads=1)
    assert result['metrics']['episodes'] == 1 and result['metrics']['quality_valid']
    assert result['episodes'][0]['index'] == 10000
    assert result['behavior']['decisions'] == result['episodes'][0]['steps']
    assert set(result['same_state']) == {'mask_deck', 'mask_history'}
    for row in result['same_state'].values():
        assert row['states'] == result['behavior']['decisions']
        assert row['action_disagreements'] == 0 and row['kl_mean'] == pytest.approx(0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())


def test_failed_real_trial_retains_frozen_sources_checkpoint_and_censoring_evidence(tmp_path):
    pytest.importorskip('balatro_native')
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.env import NativeEnv
    m = intervention()
    cfg = dict(width=8, layers=1, heads=2, candidates=23, preview_budget=0,
               max_steps=1, score_prior=4.)
    schema = NativeEnv(num_envs=1, num_threads=1, candidates=23, preview_budget=0).spec()
    model = model_from_config(schema, cfg)
    checkpoint = tmp_path/'policy.pt'
    torch.save(dict(format_version=1, schema=schema, config=cfg, model=model.state_dict(),
                    progress=dict(update=0, steps=0)), checkpoint)
    original = checkpoint.read_bytes()
    output = tmp_path/'intervention.json'
    args = Namespace(checkpoint=str(checkpoint), output=str(output), device='cpu',
                     num_envs=1, threads=1, torch_threads=1)
    with pytest.raises(ValueError, match='quality'):
        m.run(args)
    report = json.loads(output.read_text())
    assert report['status'] == 'failed' and report['quality_valid'] is False
    assert report['checkpoint_sha256'] == hashlib.sha256(original).hexdigest()
    assert report['error']['evidence']['episodes'][0]['reason'] == 'step_limit'
    artifact = output.parent/report['artifacts_directory']
    assert (artifact/'checkpoint.pt').read_bytes() == original
    source_name = 'balatro_ai/experiments/information_intervention.py'
    copied = artifact/'sources'/source_name
    assert copied.read_bytes() == open(m.__file__, 'rb').read()
    assert report['source']['files'][source_name]['sha256'] == hashlib.sha256(copied.read_bytes()).hexdigest()
    assert checkpoint.read_bytes() == original
    saved_report = output.read_bytes()
    with pytest.raises(ValueError, match='exists'):
        m.run(args)
    assert output.read_bytes() == saved_report


def test_schema5_history_mask_covers_observed_actions_and_preserves_deck():
    original = packet()
    original['global'] = np.ones((2, 1171), dtype=np.float32)
    masked = intervention().mask_observation(original, 'mask_history')
    np.testing.assert_array_equal(masked['global'][:, 1112:], 0)
    np.testing.assert_array_equal(masked['global'][:, 1104:1112], 1)
    np.testing.assert_array_equal(original['global'][:, 1112:], 1)
