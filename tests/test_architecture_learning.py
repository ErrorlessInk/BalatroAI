import copy
import hashlib
import json

import pytest

from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, summarize_cell
from balatro_ai.experiments import architecture_learning as study


def test_screen_freezes_five_architectures_with_matching_seeds_and_unique_paths():
    base = dict(num_envs=512, horizon=32, heads=4, stakes=[8], decks=['b_red'],
                eval_every=5, progress_reward_schedule={'kind': 'old'}, candidates=64)
    jobs = study.build_screen(base, [27011, 39019], 524288)
    assert jobs == study.build_screen(base, [27011, 39019], 524288)
    assert len(jobs) == len({j['id'] for j in jobs}) == 10
    expected = {(2, 96, 'entity_transformer_v1'), (3, 128, 'entity_transformer_v1'),
                (4, 192, 'entity_transformer_v1'), (2, 96, 'candidate_attention_v2'),
                (3, 128, 'candidate_attention_v2')}
    for seed in (27011, 39019):
        cfgs = [j['config'] for j in jobs if j['seed'] == seed]
        assert {(c['layers'], c['width'], c['architecture']) for c in cfgs} == expected
        for c in cfgs:
            assert c['decks'] == list(DECKS) and c['stakes'] == [1]
            assert c['progress_reward_scale'] == .5 and 'progress_reward_schedule' not in c
            assert c['terminal_reward_scale'] == 1 and c['eval_every'] == 0 and c['gamma'] == 1
    assert all(j['steps'] == 524288 and j['updates'] == j['additional_updates'] == 32 for j in jobs)
    assert base['stakes'] == [8] and base['progress_reward_schedule'] == {'kind': 'old'}
    with pytest.raises(ValueError, match='budget'):
        study.build_screen(base, [27011, 39019], 524289)


def test_frozen_manifest_rejects_same_job_names_with_changed_configuration(tmp_path):
    config = tmp_path/'base.json'
    config.write_text(json.dumps(dict(num_envs=4, horizon=2)))
    frozen = dict(config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                  screen=study.build_screen(dict(num_envs=4, horizon=2), [9, 11], 16))
    path = tmp_path/'study'/'manifest.json'
    path.parent.mkdir()
    study.freeze_manifest(path, frozen)
    assert study.freeze_manifest(path, frozen)['frozen'] == frozen
    changed = copy.deepcopy(frozen)
    changed['screen'][0]['config']['num_envs'] = 8
    with pytest.raises(ValueError, match='frozen'):
        study.freeze_manifest(path, changed)


def test_frozen_manifest_does_not_claim_a_directory_with_an_existing_trainer(tmp_path):
    (tmp_path/'latest.json').write_text('{}')
    with pytest.raises(ValueError, match='existing artifacts'):
        study.freeze_manifest(tmp_path/'manifest.json', {'screen': []})
    assert not (tmp_path/'manifest.json').exists()


def metrics(wins=0, reach_ante8=0., reach_ante6=0., reach_ante4=0., mean_rounds=1., training_dps=50.):
    return dict(wins=wins, reach_ante8=reach_ante8, reach_ante6=reach_ante6,
                reach_ante4=reach_ante4, mean_rounds=mean_rounds, training_dps=training_dps)


def test_paired_ranking_uses_late_reach_before_speed_and_matches_seeds():
    def row(arm, seed, **kwargs):
        return dict(arm=arm, seed=seed, metrics=metrics(**kwargs))
    rows = [row('control', 9, reach_ante8=.01), row('control', 11, reach_ante6=.20),
            row('large', 9, reach_ante6=.60, training_dps=2000), row('large', 11, reach_ante6=.20),
            row('tiny', 9, wins=5)]
    ranking = study.paired_ranking(rows, [9, 11])
    assert [r['arm'] for r in ranking] == ['control', 'large']
    assert ranking[0]['ranks_by_seed'] == {'9': 1.0, '11': 1.5}
    assert ranking[1]['ranks_by_seed'] == {'9': 2.0, '11': 1.5}


def test_finalist_budgets_and_reward_schedule_keep_lineage_explicit():
    seeds = [9, 11]
    screen = study.build_screen(dict(num_envs=4, horizon=2), seeds, 16)
    arms = ['baseline-3x128', 'candidate-2x96']
    evidence = {j['id']: dict(checkpoint_sha256='a'*64) for j in screen}
    finalists = study.build_finalists(screen, arms, evidence, 32)
    assert len(finalists) == 4 and {j['arm'] for j in finalists} == set(arms)
    assert all(j['updates'] == 4 and j['additional_updates'] == 2 and j['restarts'] == 1
               and j['parent_sha256'] == 'a'*64 and j['steps'] == 32 for j in finalists)
    jobs = study.build_rewards(finalists, arms[0])
    assert len(jobs) == 6 and all(j['restarts'] == 0 and j['updates'] == j['additional_updates'] == 4
                                  and j['steps'] == 32 and 'parent' not in j for j in jobs)
    assert {j['config']['progress_reward_scale'] for j in jobs} == {0., .5}
    assert {j['seed'] for j in jobs if j['arm'] == 'control' and j['config']['progress_reward_scale'] == .5} == set(seeds)
    assert [j['config'].get('progress_reward_schedule') for j in jobs if j['arm'] == 'decay'] == [
        dict(kind='linear', start_steps=0, end_steps=32, final_scale=.1)]*2


def test_validation_verifies_the_exact_current_deck_seed_range_and_natural_results():
    start = 20000
    rows = [dict(deck=d, stake=1, split='validation', index=i, seed=seed_for('validation', d, 1, i),
                 reason='loss', won=False, truncated=False, ante=3, max_ante=6, rounds=7)
            for d in DECKS for i in range(start, start+2)]
    result = dict(split='validation', stake=1, seed_schema=SEED_SCHEMA, search_budget=0,
                  search_simulations=0, checkpoint_sha256='a'*64, checkpoint_update=2,
                  index_start=start, quality_valid=True, censored=0, episodes=30, attempts=30, wins=0,
                  diagnostics=dict(engine_faults_all_lanes=dict(refusals=0, rebuild_errors=0, overflows=0)),
                  cells=[summarize_cell(d, 1, [r for r in rows if r['deck'] == d]) for d in DECKS])
    assert study.validation_metrics(result, rows, 2, 'a'*64, start, 2) == dict(
        wins=0, episodes=30, reach_ante8=0., reach_ante6=1., reach_ante4=1., mean_rounds=7.)
    invalid = copy.deepcopy(rows)
    invalid[0]['index'] = 0
    with pytest.raises(ValueError, match='identities'):
        study.validation_metrics(result, invalid, 2, 'a'*64, start, 2)
    invalid = copy.deepcopy(rows)
    invalid[0]['truncated'] = True
    with pytest.raises(ValueError, match='completion'):
        study.validation_metrics(result, invalid, 2, 'a'*64, start, 2)
    faulted = copy.deepcopy(result)
    faulted['diagnostics']['engine_faults_all_lanes']['overflows'] = 1
    with pytest.raises(ValueError, match='fault'):
        study.validation_metrics(faulted, rows, 2, 'a'*64, start, 2)
