"""Artifact and pairing guards for the schema-4 public-memory learning experiment."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import platform

import pytest
import torch

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, summarize_cell


SPEC = dict(schema_version=4, action_version=3, global_dim=1112, entity_count=96,
            entity_dim=57, candidate_dim=40, candidates=64, inventory_count=128, inventory_dim=8)
BASE = dict(num_envs=512, horizon=32, width=128, layers=3, heads=4,
            candidates=64, preview_budget=16, device='cpu')
SEEDS = [104729, 130363, 155921]


@pytest.fixture
def pm():
    return importlib.import_module('balatro_ai.experiments.public_memory')


def checkpoint(path, job, update=None, **changes):
    update = job['updates'] if update is None else update
    steps = update * job['config']['num_envs'] * job['config']['horizon']
    progress = dict(update=update, steps=steps, restarts=0,
                    stats=dict(decisions=steps, engine_steps=steps, refusals=0, rebuild_errors=0, overflows=0),
                    train=dict(attempts=1, episodes=1, wins=0, censored_episodes=0, censored_by_reason={}))
    progress.update(changes)
    saved = dict(format_version=1, config=copy.deepcopy(job['config']), schema=SPEC,
                 progress=progress, model={'weight': torch.tensor([float(update)])},
                 python=platform.python_version(), torch_version=str(torch.__version__))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, path)
    return saved


def evaluation(directory, update, sha, per_deck=2):
    rows = [dict(deck=d, stake=1, index=i, seed=seed_for('validation', d, 1, i),
                 split='validation', reason='loss', won=False, truncated=False,
                 ante=1, max_ante=4, furthest_cleared=9, rounds=5)
            for d in DECKS for i in range(per_deck)]
    result = dict(eval_id='validation-fixed', checkpoint_update=update, checkpoint_sha256=sha,
                  split='validation', stake=1, seed_schema=SEED_SCHEMA, search_budget=0,
                  search_simulations=0, search_refusals=0, search_observer_refusals=0,
                  quality_valid=True, censored=0, attempts=len(rows), episodes=len(rows), wins=0,
                  cells=[summarize_cell(d, 1, [r for r in rows if r['deck'] == d]) for d in DECKS])
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'evaluation.json').write_text(json.dumps(result))
    (directory/'validation-fixed-episodes.jsonl').write_text('\n'.join(map(json.dumps, rows))+'\n')
    return result, rows


def completed_rows(pm):
    rows = pm.build_plan(BASE, SEEDS, 1048576, 'paired')
    for row in rows:
        row.update(status='completed', metrics=dict(quality_valid=True, wins=0, episodes=480,
                   decisions=row['decisions'], faults=dict(refusals=0, rebuild_errors=0, overflows=0),
                   win_rate=0., reach_ante4=.1, mean_rounds=4., mean_max_ante=2.,
                   reach_ante8=0., mean_ante=1., reach_uses_legacy_terminal_ante=False))
    return rows


def test_frozen_six_job_pairing_budget_and_prespecified_order(pm):
    original = copy.deepcopy(BASE)
    plan = pm.build_plan(BASE, SEEDS, 1048576, 'paired')
    assert BASE == original and plan == pm.build_plan(BASE, SEEDS, 1048576, 'paired')
    assert len(plan) == 6
    assert [(j['seed'], j['progress_reward_scale']) for j in plan] != [
        (s, scale) for s in SEEDS for scale in (0., .5)]
    for seed in SEEDS:
        paired = sorted([j for j in plan if j['seed'] == seed], key=lambda j: j['progress_reward_scale'])
        assert [j['progress_reward_scale'] for j in paired] == [0., .5]
        assert {k: v for k, v in paired[0]['config'].items() if k != 'progress_reward_scale'} == {
            k: v for k, v in paired[1]['config'].items() if k != 'progress_reward_scale'}
        for j in paired:
            cfg = j['config']
            assert j['updates'] == 64 and j['decisions'] == 1048576 and j['midpoint_update'] == 32
            assert cfg['save_every'] == 32 and cfg['eval_every'] == 0
            assert cfg['decks'] == list(DECKS) and cfg['stakes'] == [1]
            assert cfg['universal_decks'] is True and cfg['curriculum'] is False
            assert cfg['credit_assignment'] == 'primitive' and cfg['score_prior'] == 4.
            assert cfg['gamma'] == 1. and cfg['seed'] == seed
    command = pm.training_command(Path('/run'), plan[0])
    assert command[-2:] == ['--updates', '64'] and '--resume' not in command


@pytest.mark.parametrize('seeds,budget,prefix', [([], 1048576, 'ok'), ([1, 1], 1048576, 'ok'),
    ([1], 0, 'ok'), ([1], 1048577, 'ok'), ([1], 1048576, '../foreign'), ([-1], 1048576, 'ok')])
def test_invalid_plan_rejected(pm, seeds, budget, prefix):
    with pytest.raises(ValueError):
        pm.build_plan(BASE, seeds, budget, prefix)


def test_smoke_budget_even_midpoint_and_odd_no_midpoint(pm):
    base = {**BASE, 'num_envs': 4, 'horizon': 4}
    even = pm.build_plan(base, [11], 32, 'smoke')
    odd = pm.build_plan(base, [11], 48, 'smoke')
    assert all(j['updates'] == 2 and j['midpoint_update'] == 1 and j['config']['save_every'] == 1 for j in even)
    assert all(j['updates'] == 3 and j['midpoint_update'] is None and j['config']['save_every'] == 3 for j in odd)


def test_summary_historical_progress_paired_differences_and_final_only(pm):
    rows = completed_rows(pm)
    for j in rows:
        if j['progress_reward_scale'] == .5:
            j['metrics'].update(reach_ante4=.3, mean_ante=.5, mean_rounds=3.)
        j['midpoint'] = {'diagnostics_only': True, 'metrics': {'win_rate': 1.}}
    summary = pm.summarize_experiment(rows, SEEDS)
    assert summary['selected']['progress_reward_scale'] == .5
    assert summary['selection_basis'] == 'progress_only_no_win_evidence'
    assert summary['paired_differences']['reach_ante4']['values'] == pytest.approx([.2]*3)
    assert summary['paired_differences']['mean_rounds']['mean'] == -1.
    assert summary['primary_checkpoint'] == 'final' and summary['midpoint_diagnostics_only'] is True
    assert summary['paired_difference_direction'] == 'progress_0.5_minus_sparse_0'
    # One actual win outranks a larger historical reach rate.
    sparse = next(j for j in rows if j['progress_reward_scale'] == 0.)
    sparse['metrics'].update(wins=1, win_rate=1/480)
    assert pm.summarize_experiment(rows, SEEDS)['selected']['progress_reward_scale'] == 0.


def test_summary_rounds_tie_break_and_exact_tie_prefers_sparse(pm):
    rows = completed_rows(pm)
    assert pm.summarize_experiment(rows, SEEDS)['selected']['progress_reward_scale'] == 0.
    for j in rows:
        if j['progress_reward_scale'] == .5:
            j['metrics']['mean_rounds'] += 1
    assert pm.summarize_experiment(rows, SEEDS)['selected']['progress_reward_scale'] == .5


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'quality', 'legacy', 'fault', 'budget'])
def test_summary_rejects_incomplete_or_invalid_evidence(pm, fault):
    rows = completed_rows(pm)
    if fault == 'missing': rows.pop()
    elif fault == 'duplicate': rows.append(copy.deepcopy(rows[0]))
    elif fault == 'quality': rows[0]['metrics']['quality_valid'] = False
    elif fault == 'legacy': rows[0]['metrics']['reach_uses_legacy_terminal_ante'] = True
    elif fault == 'fault': rows[0]['metrics']['faults']['overflows'] = 1
    elif fault == 'budget': rows[0]['metrics']['decisions'] -= 1
    with pytest.raises(ValueError):
        pm.summarize_experiment(rows, SEEDS)


def test_origin_protects_foreign_runs_and_manifest_owner(pm, tmp_path):
    job = pm.build_plan(BASE, [1], 1048576, 'paired')[0]
    directory = tmp_path/'run'
    directory.mkdir()
    foreign = directory/'latest.pt'
    foreign.write_bytes(b'untouched')
    with pytest.raises(ValueError, match='unbound'):
        pm.bind_origin(directory, job, 'fingerprint', '/manifest')
    assert foreign.read_bytes() == b'untouched'
    empty = tmp_path/'empty'
    pm.bind_origin(empty, job, 'fingerprint', '/manifest')
    pm.bind_origin(empty, job, 'fingerprint', '/manifest')
    with pytest.raises(ValueError, match='origin'):
        pm.bind_origin(empty, job, 'fingerprint', '/different-manifest')


def test_resume_checks_job_order_and_config_even_if_fingerprint_unchanged(pm):
    plan = pm.build_plan(BASE, SEEDS, 1048576, 'paired')
    actual = [dict(j, status='completed') for j in copy.deepcopy(plan)]
    pm.validate_resume_jobs(plan, actual)
    actual[0]['config']['progress_reward_scale'] = .9
    with pytest.raises(ValueError, match='identity'):
        pm.validate_resume_jobs(plan, actual)
    with pytest.raises(ValueError, match='identity'):
        pm.validate_resume_jobs(plan, list(reversed(plan)))


@pytest.mark.parametrize('field', ['source', 'validation_split', 'validation_episodes_per_deck', 'shuffle_seed'])
def test_resume_checks_identity_contents_not_just_fingerprint(pm, field):
    from balatro_ai.experiments.learning import _fingerprint
    identity = dict(jobs=pm.build_plan(BASE, [1], 1048576, 'paired'), source={'binary': 'frozen'},
                    validation_split='validation', validation_episodes_per_deck=32, shuffle_seed=873421)
    manifest = copy.deepcopy(identity)
    manifest['fingerprint'] = _fingerprint(identity)
    pm.validate_resume_manifest(identity, manifest)
    manifest[field] = 'changed'
    with pytest.raises(ValueError, match='frozen'):
        pm.validate_resume_manifest(identity, manifest)


@pytest.mark.parametrize('missing', ['checkpoint_sha256', 'latest_sha256', 'config_sha256', 'evaluation', 'midpoint'])
def test_completed_job_cannot_silently_rebind_missing_evidence(pm, missing):
    job = completed_rows(pm)[0]
    job.update(checkpoint_sha256='checkpoint', latest_sha256='latest', config_sha256='config',
               evaluation=dict(eval_id='id', evaluation_sha256='evaluation', episodes_sha256='episodes'),
               midpoint=dict(checkpoint='checkpoints/update-000032.pt', checkpoint_sha256='midpoint',
                             diagnostics_only=True, evaluation=dict(eval_id='mid-id',
                             evaluation_sha256='mid-evaluation', episodes_sha256='mid-episodes'), metrics={}))
    pm.validate_job_bindings(job)
    job.pop(missing)
    with pytest.raises(ValueError, match='binding'):
        pm.validate_job_bindings(job)


def test_bound_config_byte_change_fails_before_training_or_native_access(pm, tmp_path):
    job = pm.build_plan(BASE, [1], 1048576, 'paired')[0]
    job.update(status='trained', checkpoint_sha256='checkpoint', latest_sha256='latest', config_sha256='original')
    (tmp_path/'experiment-config.json').write_text(json.dumps(job['config']))
    with pytest.raises(ValueError, match='configuration hash'):
        pm._train_once(tmp_path, job, {}, tmp_path/'manifest.json')


def test_checkpoint_exact_budget_config_schema_hash_and_no_restart(pm, tmp_path):
    job = pm.build_plan(BASE, [1], 1048576, 'paired')[0]
    path = tmp_path/'latest.pt'
    saved = checkpoint(path, job)
    sha, progress = pm.check_checkpoint(path, job, SPEC)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest() and progress['steps'] == 1048576
    with pytest.raises(ValueError, match='hash'):
        pm.check_checkpoint(path, job, SPEC, expected_sha256='different')
    with pytest.raises(ValueError, match='schema'):
        pm.check_checkpoint(path, job, {**SPEC, 'global_dim': 99})
    checkpoint(path, job, update=32)
    with pytest.raises(ValueError, match='uninterrupted'):
        pm.check_checkpoint(path, job, SPEC)
    checkpoint(path, job, restarts=1)
    with pytest.raises(ValueError, match='restart'):
        pm.check_checkpoint(path, job, SPEC)
    saved['config']['progress_reward_scale'] = .8
    torch.save(saved, path)
    with pytest.raises(ValueError, match='configuration'):
        pm.check_checkpoint(path, job, SPEC)


@pytest.mark.parametrize('changes', [dict(stats=dict(decisions=1048576, engine_steps=1048576,
    refusals=0, rebuild_errors=0, overflows=1)), dict(train=dict(attempts=2, episodes=1,
    wins=0, censored_episodes=1, censored_by_reason={'step_limit': 1}))])
def test_checkpoint_quality_is_not_hidden_by_completed_status(pm, tmp_path, changes):
    job = pm.build_plan(BASE, [1], 1048576, 'paired')[0]
    path = tmp_path/'latest.pt'
    checkpoint(path, job, **changes)
    with pytest.raises(ValueError, match='quality'):
        pm.check_checkpoint(path, job, SPEC)


def test_midpoint_archive_is_exact_immutable_and_does_not_change_final(pm, tmp_path):
    job = pm.build_plan(BASE, [1], 1048576, 'paired')[0]
    final = tmp_path/'checkpoints/latest.pt'
    checkpoint(final, job)
    checkpoint(tmp_path/'checkpoints/previous.pt', job, update=32)
    final_bytes = final.read_bytes()
    binding = pm.archive_midpoint(tmp_path, job, SPEC)
    assert binding['update'] == 32 and binding['decisions'] == 524288 and binding['diagnostics_only']
    archive = tmp_path/binding['checkpoint']
    assert archive.name == 'update-000032.pt'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == binding['checkpoint_sha256']
    assert pm.archive_midpoint(tmp_path, job, SPEC, binding) == binding
    assert final.read_bytes() == final_bytes
    archive.write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash'):
        pm.archive_midpoint(tmp_path, job, SPEC, binding)


def test_historical_evaluation_binding_and_same_midpoint_identities(pm, tmp_path):
    final_dir, mid_dir = tmp_path/'final', tmp_path/'midpoint-evaluation'
    evaluation(final_dir, 64, 'final-sha')
    evaluation(mid_dir, 32, 'mid-sha')
    result, rows, binding = pm.read_evaluation(final_dir, 64, 2, 'final-sha')
    _, midpoint, _ = pm.read_evaluation(mid_dir, 32, 2, 'mid-sha')
    assert [(r['deck'], r['seed']) for r in rows] == [(r['deck'], r['seed']) for r in midpoint]
    metrics = pm.result_metrics(result, rows, dict(steps=1048576), None)
    assert metrics['reach_ante4'] == 1. and metrics['mean_ante'] == 1.
    pm.read_evaluation(final_dir, 64, 2, 'final-sha', binding)
    episodes = final_dir/'validation-fixed-episodes.jsonl'
    episodes.write_text(episodes.read_text()+'\n')
    with pytest.raises(ValueError, match='binding'):
        pm.read_evaluation(final_dir, 64, 2, 'final-sha', binding)


@pytest.mark.parametrize('fault', ['checkpoint', 'split', 'legacy', 'censored', 'history'])
def test_evaluation_rejects_wrong_checkpoint_test_split_hidden_censor_and_legacy(pm, tmp_path, fault):
    result, rows = evaluation(tmp_path, 64, 'sha')
    if fault == 'checkpoint': result['checkpoint_sha256'] = 'other'
    elif fault == 'split': result['split'] = 'test'
    elif fault == 'legacy': rows[0].pop('max_ante')
    elif fault == 'censored': rows[0]['truncated'] = True
    elif fault == 'history': rows[0]['max_ante'] = 0
    (tmp_path/'evaluation.json').write_text(json.dumps(result))
    (tmp_path/'validation-fixed-episodes.jsonl').write_text('\n'.join(map(json.dumps, rows))+'\n')
    with pytest.raises(ValueError):
        pm.read_evaluation(tmp_path, 64, 2, 'sha')
