"""Bounded exploratory continuation, lineage and parent-retention contracts."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import platform

import pytest
import torch

from balatro_ai.experiments import public_memory as pm


SPEC = dict(schema_version=4, action_version=3, global_dim=1112, entity_count=96,
            entity_dim=57, candidate_dim=40, candidates=64, inventory_count=128, inventory_dim=8)
BASE = dict(num_envs=512, horizon=32, width=128, layers=3, heads=4,
            candidates=64, preview_budget=16, device='cpu')
SEEDS = [104729, 130363, 155921]


@pytest.fixture
def rc():
    return importlib.import_module('balatro_ai.experiments.research_cycle')


def metrics(*, wins=0, reach=.2, rounds=5, steps=1048576):
    return dict(quality_valid=True, wins=wins, episodes=480, decisions=steps,
                faults=dict(refusals=0, rebuild_errors=0, overflows=0), win_rate=wins/480,
                reach_ante4=reach, mean_rounds=rounds, mean_max_ante=2., reach_ante8=0.,
                mean_ante=1., reach_uses_legacy_terminal_ante=False)


def jobs():
    rows = pm.build_plan(BASE, SEEDS, 1048576, 'parent')
    for j in rows:
        j.update(status='completed', metrics=metrics())
    return rows


def progress(update=64, restarts=0):
    steps = update*16384
    return dict(update=update, steps=steps, restarts=restarts,
                stats=dict(decisions=steps, engine_steps=steps, refusals=0, overflows=0, rebuild_errors=0),
                train=dict(attempts=5, episodes=5, wins=0, censored_episodes=0, censored_by_reason={}))


def checkpoint(path, cfg, *, update=128, restarts=1):
    saved = dict(format_version=1, config=copy.deepcopy(cfg), schema=SPEC,
                 progress=progress(update, restarts), model={'weight': torch.tensor([3.])},
                 optimizer={'state': {0: {'step': torch.tensor(float(update)), 'exp_avg': torch.tensor([.2])}},
                            'param_groups': [{'params': [0], 'lr': .0003}]},
                 rng={'python': (), 'numpy': (), 'torch': torch.get_rng_state()},
                 python=platform.python_version(), torch_version=str(torch.__version__))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, path)
    return saved


def test_parent_comes_from_winning_arm_then_best_final_seed(rc):
    rows = jobs()
    # Best individual sparse run loses to the progress arm's mean across seeds.
    for j in rows:
        j['metrics'] = metrics(wins=4 if j['progress_reward_scale'] == .5 else (9 if j['seed'] == SEEDS[0] else 0))
    chosen = rc.choose_parent(rows, SEEDS)
    assert chosen['progress_reward_scale'] == .5 and chosen['seed'] == min(SEEDS)
    next(j for j in rows if j['progress_reward_scale'] == .5 and j['seed'] == SEEDS[1])['metrics']['reach_ante4'] = .8
    assert rc.choose_parent(rows, SEEDS)['seed'] == SEEDS[1]


def test_parent_seed_exact_tie_is_smallest_and_does_not_use_midpoint(rc):
    rows = jobs()
    for j in rows:
        j['midpoint'] = {'metrics': metrics(wins=480)}
    assert rc.choose_parent(rows, SEEDS)['seed'] == min(SEEDS)
    assert rc.choose_parent(rows, SEEDS)['progress_reward_scale'] == 0.


def test_fixed_additional_budget_preserves_config_and_accounts_for_restart(rc):
    job = jobs()[0]
    before = copy.deepcopy(job)
    plan = rc.build_plan(job, progress())
    assert job == before and plan['config'] == job['config']
    assert plan['additional_updates'] == 64 and plan['added_decisions'] == 1048576
    assert (plan['midpoint_update'], plan['final_update']) == (96, 128)
    assert (plan['midpoint_steps'], plan['final_steps']) == (1572864, 2097152)
    assert plan['expected_restarts'] == 1 and plan['config']['save_every'] == 32
    command = rc.training_command(Path('/fresh'), plan)
    assert command[-4:] == ['--updates', '64', '--resume', 'auto']


@pytest.mark.parametrize('updates', [0, -2, 1, 63, 64.5])
def test_additional_budget_is_positive_even_and_finite(rc, updates):
    with pytest.raises(ValueError):
        rc.build_plan(jobs()[0], progress(), updates)


def test_save_cadence_must_preserve_midpoint_without_changing_parent_config(rc):
    job = jobs()[0]
    job['config']['save_every'] = 8
    with pytest.raises(ValueError, match='save_every'):
        rc.build_plan(job, progress())


def test_exact_checkpoint_budget_restart_config_schema_and_optimizer(rc, tmp_path):
    cfg = jobs()[0]['config']
    path = tmp_path/'final.pt'
    saved = checkpoint(path, cfg)
    sha, p = rc.check_checkpoint(path, cfg, SPEC, update=128, steps=2097152, restarts=1)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest() and p['restarts'] == 1
    with pytest.raises(ValueError, match='restart'):
        rc.check_checkpoint(path, cfg, SPEC, update=128, steps=2097152, restarts=2)
    with pytest.raises(ValueError, match='budget'):
        rc.check_checkpoint(path, cfg, SPEC, update=127, steps=127*16384, restarts=1)
    with pytest.raises(ValueError, match='configuration'):
        rc.check_checkpoint(path, {**cfg, 'progress_reward_scale': .9}, SPEC, update=128, steps=2097152, restarts=1)
    with pytest.raises(ValueError, match='schema'):
        rc.check_checkpoint(path, cfg, {**SPEC, 'candidate_dim': 99}, update=128, steps=2097152, restarts=1)
    saved.pop('optimizer')
    torch.save(saved, path)
    with pytest.raises(ValueError, match='optimizer'):
        rc.check_checkpoint(path, cfg, SPEC, update=128, steps=2097152, restarts=1)


@pytest.mark.parametrize('fault', ['refusal', 'censor', 'engine_steps', 'restart', 'partial'])
def test_progress_rejects_faults_censoring_partial_runs_and_extra_restarts(rc, fault):
    p = progress(128, 1)
    if fault == 'refusal': p['stats']['refusals'] = 1
    elif fault == 'censor': p['train'].update(attempts=6, censored_episodes=1)
    elif fault == 'engine_steps': p['stats']['engine_steps'] -= 1
    elif fault == 'restart': p['restarts'] += 1
    elif fault == 'partial': p['update'] -= 1
    with pytest.raises(ValueError):
        rc.validate_progress(p, update=128, steps=2097152, restarts=1)


def test_copy_preserves_parent_model_optimizer_bytes_and_binds_hash(rc, tmp_path):
    cfg = jobs()[0]['config']
    parent = tmp_path/'parent.pt'
    checkpoint(parent, cfg, update=64, restarts=0)
    original = parent.read_bytes()
    archive = tmp_path/'new/parent-update-000064.pt'
    binding = rc.copy_checkpoint(parent, archive, cfg, SPEC, update=64, steps=1048576, restarts=0,
                                 expected_sha256=hashlib.sha256(original).hexdigest())
    assert parent.read_bytes() == archive.read_bytes() == original
    assert binding['checkpoint_sha256'] == hashlib.sha256(original).hexdigest()
    assert torch.load(archive, map_location='cpu', weights_only=False)['optimizer']['state'][0]['exp_avg'].item() == pytest.approx(.2)
    with pytest.raises(ValueError, match='existing'):
        rc.copy_checkpoint(parent, archive, cfg, SPEC, update=64, steps=1048576, restarts=0)


def test_fresh_output_refuses_foreign_completed_or_partial_directories(rc, tmp_path):
    foreign = tmp_path/'foreign'
    foreign.mkdir()
    marker = foreign/'do-not-touch'
    marker.write_bytes(b'preserved')
    with pytest.raises(ValueError, match='fresh'):
        rc.reserve_output(foreign, [])
    assert marker.read_bytes() == b'preserved'
    with pytest.raises(ValueError, match='protected'):
        rc.reserve_output(tmp_path/'original'/'nested', [tmp_path/'original'])
    fresh = tmp_path/'fresh'
    rc.reserve_output(fresh, [])
    assert fresh.is_dir()
    with pytest.raises(ValueError, match='fresh'):
        rc.reserve_output(fresh, [])


def test_parent_retained_on_regression_or_exact_tie(rc):
    records = [dict(label='parent', update=64, metrics=metrics()),
               dict(label='midpoint', update=96, metrics=metrics()),
               dict(label='final', update=128, metrics=metrics(rounds=4))]
    assert rc.choose_checkpoint(records)['label'] == 'parent'
    records[1]['metrics']['reach_ante4'] = .3
    assert rc.choose_checkpoint(records)['label'] == 'midpoint'
    records[2]['metrics'].update(wins=1, win_rate=1/480)
    assert rc.choose_checkpoint(records)['label'] == 'final'


def test_censored_or_legacy_evidence_cannot_win_selection(rc):
    rows = [dict(label=label, update=update, metrics=metrics())
            for label, update in [('parent', 64), ('midpoint', 96), ('final', 128)]]
    rows[2]['metrics'].update(wins=480, quality_valid=False)
    with pytest.raises(ValueError, match='quality'):
        rc.choose_checkpoint(rows)
    rows[2]['metrics'].update(quality_valid=True, reach_uses_legacy_terminal_ante=True)
    with pytest.raises(ValueError, match='quality'):
        rc.choose_checkpoint(rows)


def test_source_receipt_extends_e2_identity_and_rejects_binary_change(rc, monkeypatch):
    frozen = dict(python_sha256={'train.py': 'train'}, native_sha256={'engine': 'binary'}, schema=SPEC)
    monkeypatch.setattr(pm, 'source_identity', lambda cfg: copy.deepcopy(frozen))
    source = rc.source_identity(BASE)
    assert 'experiments/research_cycle.py' in source['python_sha256']
    assert 'experiments/research_cycle.py' not in frozen['python_sha256']
    rc.require_source(source, BASE)
    frozen['native_sha256']['engine'] = 'changed'
    with pytest.raises(ValueError, match='source'):
        rc.require_source(source, BASE)


def test_config_binding_checks_contents_and_bytes(rc, tmp_path):
    cfg = jobs()[0]['config']
    path = tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    digest = rc.check_config(path, cfg)
    rc.check_config(path, cfg, digest)
    path.write_text(json.dumps(cfg, indent=2))
    with pytest.raises(ValueError, match='hash'):
        rc.check_config(path, cfg, digest)
    with pytest.raises(ValueError, match='configuration'):
        rc.check_config(path, {**cfg, 'candidates': 128})


@pytest.mark.parametrize('tamper', ['source', 'config', 'budget', 'status'])
def test_frozen_e2_identity_is_recomputed_before_trusting_parent_selection(rc, tamper):
    rows = jobs()
    identity = dict(protocol=pm.PROTOCOL, protocol_scale='full_e2', runs_root='/runs',
        source={'schema': SPEC, 'native_sha256': {'engine': 'frozen'}}, seed_schema=pm.SEED_SCHEMA,
        shuffle_seed=pm.SHUFFLE_SEED, validation_split='validation', validation_stakes=[1],
        validation_episodes_per_deck=32, validation_execution={'num_envs': 32, 'threads': 4, 'device': 'cpu'},
        primary_checkpoint='final', midpoint_diagnostics_only=True,
        selection_order=list(pm.SELECTION_METRICS), exact_tie_rule='sparse_0',
        jobs=[{k: j[k] for k in rc.E2_JOB_FIELDS} for j in rows])
    manifest = copy.deepcopy(identity)
    manifest.update(fingerprint=pm._fingerprint(identity), status='completed', jobs=rows)
    rc.frozen_e2_identity(manifest)
    if tamper == 'source': manifest['source']['native_sha256']['engine'] = 'changed'
    elif tamper == 'config': manifest['jobs'][0]['config']['score_prior'] = 0.
    elif tamper == 'budget': manifest['validation_episodes_per_deck'] = 1
    else: manifest['status'] = 'running'
    with pytest.raises(ValueError):
        rc.frozen_e2_identity(manifest)


def test_stopped_or_disagreeing_trainer_status_cannot_pass_as_completed(rc, tmp_path):
    cfg = jobs()[0]['config']
    p = progress(128, 1)
    latest = dict(status='stopped', config=cfg, schema=SPEC, **p)
    (tmp_path/'latest.json').write_text(json.dumps(latest))
    with pytest.raises(ValueError, match='complete'):
        rc.check_latest(tmp_path, cfg, SPEC, p)
    latest['status'] = 'completed'
    latest['restarts'] = 2
    (tmp_path/'latest.json').write_text(json.dumps(latest))
    with pytest.raises(ValueError, match='complete'):
        rc.check_latest(tmp_path, cfg, SPEC, p)
