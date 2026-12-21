import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch


def calibration():
    assert importlib.util.find_spec('balatro_ai.experiments.calibration') is not None, 'calibration audit is not implemented'
    return importlib.import_module('balatro_ai.experiments.calibration')


def test_metrics_match_hand_calculated_scores_and_equal_width_bins():
    report = calibration().calibration_metrics([.1, .2, .4, .6, .8, .9], [0, 0, 1, 0, 1, 1])
    assert report['episodes'] == 6 and report['wins'] == 3
    assert report['brier'] == pytest.approx(.82/6)
    assert report['log_loss'] == pytest.approx(-2*(math.log(.9)+math.log(.8)+math.log(.4))/6)
    assert report['ece'] == pytest.approx(.3)
    assert [row['count'] for row in report['bins']] == [1, 1, 1, 1, 2]
    assert report['bins'][-1]['mean_probability'] == pytest.approx(.85)
    assert report['bins'][-1]['win_rate'] == 1.
    assert report['baselines']['always_loss']['brier'] == .5
    assert report['baselines']['empirical_prevalence']['brier'] == .25
    assert report['brier_skill_vs_prevalence'] == pytest.approx(1-(.82/6)/.25)


def test_all_loss_labels_cannot_create_a_skill_claim_from_low_brier():
    report = calibration().calibration_metrics([.01, .03, .05], [0, 0, 0])
    assert report['brier'] == pytest.approx(.0035/3)
    assert report['label_support'] == 'all_losses'
    assert report['baselines']['always_loss']['brier'] == 0.
    assert report['baselines']['empirical_prevalence']['brier'] == 0.
    assert report['brier_skill_vs_prevalence'] is None
    assert report['bins'][1]['count'] == 0
    assert report['bins'][1]['mean_probability'] is None


def test_probability_endpoints_are_included_and_log_loss_is_explicitly_clipped():
    report = calibration().calibration_metrics([0., 1.], [1, 0])
    assert report['brier'] == 1.
    assert report['bins'][0]['count'] == report['bins'][-1]['count'] == 1
    assert report['log_loss'] == pytest.approx(-math.log(report['log_loss_epsilon']))
    assert math.isfinite(report['baselines']['always_loss']['log_loss'])


@pytest.mark.parametrize(('probabilities', 'labels'), [
    ([], []), ([.2], [0, 1]), ([float('nan')], [0]), ([1.01], [1]), ([-.01], [0]), ([.2], [.5]),
])
def test_invalid_predictions_or_labels_are_rejected(probabilities, labels):
    with pytest.raises(ValueError):
        calibration().calibration_metrics(probabilities, labels)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


@pytest.fixture
def artifact(tmp_path):
    pytest.importorskip('balatro_native')
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.env import NativeEnv
    from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, summarize_cell
    from balatro_ai.experiments.learning import PROTOCOL, source_identity

    cfg = dict(width=16, layers=1, heads=2, architecture='entity_transformer_v1',
               candidates=24, preview_budget=2, max_steps=1500, score_prior=.7,
               seed=104729, credit_assignment='macro', decks=list(DECKS), stakes=[1])
    env = NativeEnv(num_envs=1, num_threads=1, candidates=24, preview_budget=2)
    schema = env.spec()
    model = model_from_config(schema, cfg)
    with torch.no_grad():
        model.win.weight.zero_()
        model.win.bias.fill_(math.log(1/3))  # Every initial-state prediction is exactly 0.25.
    runs = tmp_path/'runs'
    directory = runs/'calibration-fixture'
    checkpoint = directory/'checkpoints/latest.pt'
    checkpoint.parent.mkdir(parents=True)
    torch.save(dict(format_version=1, model=model.state_dict(), config=cfg, schema=schema,
                    progress=dict(update=2, steps=64)), checkpoint)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rows = [dict(deck=d, stake=1, index=i, seed=seed_for('validation', d, 1, i),
                 split='validation', reason='win' if d == 'b_red' and i == 1 else 'loss',
                 won=d == 'b_red' and i == 1, ante=9 if d == 'b_red' and i == 1 else 1,
                 rounds=24 if d == 'b_red' and i == 1 else 0)
            for d in DECKS for i in range(2)]
    evaluation = dict(eval_id='validation-calibration-fixture', split='validation', stake=1,
                      search_budget=0, search_simulations=0, seed_schema=SEED_SCHEMA,
                      checkpoint_update=2, checkpoint_sha256=checkpoint_hash,
                      episodes=30, attempts=30, censored=0, wins=1, quality_valid=True,
                      cells=[summarize_cell(d, 1, [r for r in rows if r['deck'] == d]) for d in DECKS])
    save_json(directory/'evaluation.json', evaluation)
    (directory/'evaluations.jsonl').write_text(json.dumps(evaluation)+'\n', encoding='utf-8')
    episode_path = directory/f'{evaluation["eval_id"]}-episodes.jsonl'
    episode_path.write_text(''.join(json.dumps(row)+'\n' for row in reversed(rows)), encoding='utf-8')
    job = dict(run=directory.name, seed=104729, credit='macro', prior=.7, config=cfg,
               updates=2, decisions=64, status='completed', checkpoint_sha256=checkpoint_hash,
               eval_id=evaluation['eval_id'], metrics={'quality_valid':True})
    manifest = dict(protocol=PROTOCOL, fingerprint='fixture-fingerprint', seed_schema=SEED_SCHEMA,
                    validation_split='validation', validation_episodes_per_deck=2,
                    source=source_identity(cfg), jobs=[job, dict(run='pending', status='training')])
    manifest_path = tmp_path/'manifest.json'
    save_json(manifest_path, manifest)
    return dict(manifest_path=manifest_path, manifest=manifest, runs=runs, directory=directory,
                checkpoint=checkpoint, evaluation=evaluation, episode_path=episode_path, rows=rows)


def test_manifest_audit_uses_one_initial_state_per_episode_and_preserves_inputs(artifact, monkeypatch):
    module = calibration()
    from balatro_ai.env import NativeEnv
    from balatro_ai.evaluation_utils import public_seed_for
    before = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact['runs'].rglob('*') if p.is_file()}
    observed = []

    class InitialOnlyEnv(NativeEnv):
        def reset_fixed(self, seeds, stakes, decks, public_seeds=None):
            observed.extend(zip(seeds, stakes, decks, public_seeds))
            return super().reset_fixed(seeds, stakes, decks, public_seeds=public_seeds)

        def step(self, actions):
            raise AssertionError('calibration must not replay a game')

    monkeypatch.setattr(module, 'NativeEnv', InitialOnlyEnv)
    result = module.calibrate_manifest(artifact['manifest_path'], artifact['runs'], batch_size=7)
    assert result['completed_jobs'] == 1 and result['skipped_jobs'] == 1
    assert not result['manifest_complete']
    job = result['jobs'][0]
    assert job['metrics']['episodes'] == len(job['predictions']) == len(observed) == 30
    assert job['metrics']['wins'] == 1 and job['metrics']['brier'] == pytest.approx(2.375/30)
    assert {r['initial_phase'] for r in job['predictions']} == {0}
    assert all(r['win_probability'] == pytest.approx(.25) for r in job['predictions'])
    assert len(job['by_deck']) == 15
    assert result['arms'][0]['metrics']['episodes'] == 30
    expected = {(r['seed'], r['stake'], r['deck'], public_seed_for('validation', r['deck'], 1, r['index']))
                for r in artifact['rows']}
    assert set(observed) == expected
    assert before == {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
    # Batch/lane changes cannot change trial identity or the initial public frame.
    second = module.calibrate_manifest(artifact['manifest_path'], artifact['runs'], batch_size=11)
    assert job['predictions'] == second['jobs'][0]['predictions']


@pytest.mark.parametrize('change', ['checkpoint', 'split', 'censor', 'public_seed_identity', 'manifest_eval_id', 'engine'])
def test_manifest_binding_rejects_mismatched_or_censored_evidence(artifact, change):
    module = calibration()
    if change == 'checkpoint':
        with artifact['checkpoint'].open('ab') as stream:
            stream.write(b'changed-checkpoint')
    elif change == 'engine':
        artifact['manifest']['source']['native_sha256'] = {'wrong':'binary'}
        save_json(artifact['manifest_path'], artifact['manifest'])
    elif change == 'manifest_eval_id':
        artifact['manifest']['jobs'][0]['eval_id'] = 'other-evaluation'
        save_json(artifact['manifest_path'], artifact['manifest'])
    elif change == 'public_seed_identity':
        artifact['rows'][0]['index'] = 100
        artifact['episode_path'].write_text(''.join(json.dumps(r)+'\n' for r in artifact['rows']), encoding='utf-8')
    else:
        evaluation = artifact['evaluation']
        evaluation.update(split='test') if change == 'split' else evaluation.update(censored=1, quality_valid=False)
        save_json(artifact['directory']/'evaluation.json', evaluation)
        (artifact['directory']/'evaluations.jsonl').write_text(json.dumps(evaluation)+'\n', encoding='utf-8')
    with pytest.raises(ValueError, match='calibration|validation|checkpoint|native'):
        module.calibrate_manifest(artifact['manifest_path'], artifact['runs'])


def test_bound_evaluation_survives_a_newer_unrelated_evaluation_file(artifact):
    module = calibration()
    save_json(artifact['directory']/'evaluation.json', {'eval_id':'another-evaluation', 'split':'test'})
    result = module.calibrate_manifest(artifact['manifest_path'], artifact['runs'])
    assert result['jobs'][0]['eval_id'] == artifact['evaluation']['eval_id']
    assert result['jobs'][0]['metrics']['episodes'] == 30


def test_nonfinite_head_logits_are_not_hidden_by_sigmoid_clipping(artifact):
    module = calibration()
    state = torch.load(artifact['checkpoint'], weights_only=False)
    state['model']['win.bias'].fill_(float('inf'))
    torch.save(state, artifact['checkpoint'])
    digest = hashlib.sha256(artifact['checkpoint'].read_bytes()).hexdigest()
    artifact['manifest']['jobs'][0]['checkpoint_sha256'] = digest
    artifact['evaluation']['checkpoint_sha256'] = digest
    save_json(artifact['manifest_path'], artifact['manifest'])
    save_json(artifact['directory']/'evaluation.json', artifact['evaluation'])
    with pytest.raises(ValueError, match='nonfinite'):
        module.calibrate_manifest(artifact['manifest_path'], artifact['runs'])


def test_cli_saves_complete_audit_without_overwriting_manifest(artifact, tmp_path, capsys):
    module = calibration()
    output = tmp_path/'calibration-report.json'
    arguments = ['--manifest', str(artifact['manifest_path']), '--runs', str(artifact['runs'])]
    module.main([*arguments, '--output', str(output)])
    result = json.loads(output.read_text())
    assert result['device'] == 'cpu' and result['torch_threads'] == 1
    assert result['target_policy'] == 'frozen_greedy_validation_policy'
    assert len(result['jobs'][0]['metrics']['bins']) == 5
    assert result['limitations'] and json.loads(capsys.readouterr().out)['completed_jobs'] == 1
    with pytest.raises(ValueError, match='overwrite|input'):
        module.main([*arguments, '--output', str(artifact['manifest_path'])])
