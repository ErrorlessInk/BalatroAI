"""Reward accounting must survive terminal auto-reset and preserve native potential."""
from copy import deepcopy

import numpy as np
import pytest


def packets(before, after, rewards, episodes=()):
    current = {'global': np.zeros((len(before), 1170), np.float32)}
    following = {'global': np.zeros((len(after), 1170), np.float32),
                 'rewards': np.asarray(rewards, np.float32), 'episodes': list(episodes),
                 'terminated': np.zeros(len(after), bool), 'truncated': np.zeros(len(after), bool)}
    current['global'][:, 1111] = np.asarray(before) / 24
    following['global'][:, 1111] = np.asarray(after) / 24
    for row in episodes:
        following['terminated'][row['env']] = row['reason'] in ('win', 'loss')
        following['truncated'][row['env']] = row['reason'] not in ('win', 'loss')
    return current, following


def test_reward_schedule_validation_and_clamped_endpoints():
    from balatro_ai.reward_schedule import validate_reward_config, effective_progress_scale
    cfg = dict(gamma=1., progress_reward_scale=.5,
               progress_reward_schedule=dict(kind='linear', start_steps=100, end_steps=1000, final_scale=.1))
    validate_reward_config(cfg)
    assert effective_progress_scale(cfg, 0) == .5
    assert effective_progress_scale(cfg, 550) == pytest.approx(.3)
    assert effective_progress_scale(cfg, 1000) == pytest.approx(.1)
    assert effective_progress_scale(cfg, 2000) == pytest.approx(.1)
    for bad in ({'gamma': .99}, {'progress_reward_scale': float('nan')},
                {'terminal_reward_scale': 0},
                {'progress_reward_schedule': dict(kind='linear', start_steps=5, end_steps=5, final_scale=.1)}):
        with pytest.raises(ValueError):
            validate_reward_config({**cfg, **bad})


def test_reward_transform_keeps_terminal_progress_before_autoreset():
    from balatro_ai.reward_schedule import transform_rewards
    rows = [dict(env=1, reason='loss', won=False, furthest_cleared=9),
            dict(env=2, reason='win', won=True, furthest_cleared=24)]
    p, q = packets([2, 9, 23], [3, 0, 0], [.02 + .5/24, -1.1, .9 + .5/24], rows)
    got, components = transform_rewards(p, q, native_scale=.5, progress_scale=.1, terminal_scale=2.)
    np.testing.assert_allclose(got, [.02 + .1/24, -2.1, 1.9 + .1/24], atol=2e-7)
    assert components['terminal'] == pytest.approx(0.)
    assert components['progress'] == pytest.approx(.2/24)
    assert sum(components.values()) == pytest.approx(float(got.sum()), abs=3e-7)


def test_reward_transform_bootstraps_time_limit_and_drops_faults():
    from balatro_ai.reward_schedule import transform_rewards
    rows = [dict(env=0, reason='step_limit', furthest_cleared=4, won=False),
            dict(env=1, reason='public_rebuild', furthest_cleared=5, won=False)]
    p, q = packets([3, 4], [0, 0], [.03 + .5/24, 0.], rows)
    got, components = transform_rewards(p, q, native_scale=.5, progress_scale=.2, terminal_scale=2.)
    np.testing.assert_allclose(got, [.03 + .2/24, 0.], atol=2e-7)
    assert components['terminal'] == 0.
    assert components['progress'] == pytest.approx(.2/24)


def test_identity_transform_is_bitwise_identity_and_cannot_reward_revisited_stage():
    from balatro_ai.reward_schedule import transform_rewards
    p, q = packets([12, 12], [12, 12], [0., -.01])
    original = q['rewards'].copy()
    got, _ = transform_rewards(p, q, native_scale=.5, progress_scale=.5, terminal_scale=1.)
    np.testing.assert_array_equal(got, original)
    changed, parts = transform_rewards(p, q, native_scale=.5, progress_scale=1., terminal_scale=1.)
    np.testing.assert_array_equal(changed, original)
    assert parts['progress'] == 0.


def test_resume_rejects_architecture_or_reward_objective_changes():
    from balatro_ai.reward_schedule import validate_resume_config
    cfg = dict(width=128, layers=3, heads=4, score_prior=4., progress_reward_scale=.5)
    validate_resume_config(cfg, deepcopy(cfg))
    for change in ({'architecture': 'candidate_attention_v2'}, {'terminal_reward_scale': 2.},
                   {'progress_reward_schedule': dict(kind='linear', start_steps=0, end_steps=1000, final_scale=.1)}):
        with pytest.raises(ValueError, match='resume'):
            validate_resume_config({**cfg, **change}, cfg)


@pytest.mark.parametrize('config', [dict(terminal_reward_scale=2.),
    dict(progress_reward_scale=0., progress_reward_schedule=dict(kind='linear', start_steps=0, end_steps=100, final_scale=.1))])
def test_search_rejects_other_unsupported_reward_objectives(tmp_path, monkeypatch, config):
    from argparse import Namespace
    from balatro_ai.evaluate import evaluate
    import balatro_ai.checkpoint as checkpoint
    class StubModel:
        def eval(self):
            return self
    path = tmp_path/'checkpoint.pt'
    path.write_bytes(b'checkpoint-test')
    monkeypatch.setattr(checkpoint, 'load_model_checkpoint', lambda *a: (StubModel(), {'config': config}))
    with pytest.raises(ValueError, match='search does not yet support'):
        evaluate(Namespace(device='cpu', checkpoint=str(path), search_budget=1))


def test_curriculum_rejects_observation_overflow_even_when_natural_games_end():
    from balatro_ai.curriculum import Curriculum
    curriculum = Curriculum([1], minimum=1, threshold=0.)
    row = dict(eval_id='faulted', split='validation', stake=1, episodes=10, attempts=10,
               wins=10, quality_valid=True,
               diagnostics=dict(engine_faults_all_lanes=dict(refusals=0, rebuild_errors=0, overflows=1)))
    assert not curriculum.observe(row)
    assert curriculum.stakes == [1]


def test_evaluator_can_use_new_disjoint_index_range(tmp_path):
    from argparse import Namespace
    from balatro_ai.evaluate import evaluate
    from balatro_ai.evaluation_utils import seed_for
    cfg = Namespace(device='cpu', checkpoint=None, search_budget=0, search_depth=1,
                    run=str(tmp_path), all_decks=False, decks=['b_red'], stakes=[1],
                    episodes=2, num_envs=2, threads=1, split='test', index_start=20000)
    result = evaluate(cfg)
    import json
    rows = [json.loads(line) for line in (tmp_path/(result['eval_id']+'-episodes.jsonl')).read_text().splitlines()]
    assert sorted(r['index'] for r in rows) == [20000, 20001]
    assert {r['seed'] for r in rows} == {seed_for('test', 'b_red', 1, i) for i in (20000, 20001)}
    assert result['index_start'] == 20000
    assert result['diagnostics']['action_types']
    assert result['diagnostics']['decisions'] == result['decisions']
    assert result['diagnostics']['engine_faults_all_lanes'] == dict(refusals=0, rebuild_errors=0, overflows=0)
    assert result['diagnostics']['fault_counts_include_finished_lane_autoresets'] is True


def test_zero_optional_cadences_disable_periodic_work_and_still_save_final(tmp_path):
    import json
    import os
    import subprocess
    import sys
    cfg = dict(device='cpu', num_envs=2, num_threads=1, torch_threads=1, horizon=2,
               minibatch=4, width=32, layers=1, heads=4, epochs=1, candidates=32,
               preview_budget=0, max_steps=128, score_prior=0., gamma=1.,
               inspect_every=0, print_every=0, save_every=0, eval_every=0, curriculum=False,
               outcome_states_per_episode=0, universal_decks=True, stakes=[1])
    path = tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    run = tmp_path/'run'
    result = subprocess.run([sys.executable, '-m', 'balatro_ai.train', '--config', str(path),
                             '--run', str(run), '--updates', '2'], capture_output=True, text=True,
                            env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=45)
    assert result.returncode == 0, result.stderr
    status = json.loads((run/'latest.json').read_text())
    assert status['status'] == 'completed' and status['update'] == 2 and status['steps'] == 8
    assert (run/'checkpoints'/'latest.pt').exists()
    assert not (run/'public_view.json').exists()


def test_progress_power_pays_later_blinds_more_and_telescopes():
    """With power 2 a blind's progress reward is scale * ((to/24)^2 - (from/24)^2): beating the
    twelfth blind pays more than the third, and a run's total depends only on how far it got."""
    from balatro_ai.reward_schedule import transform_rewards
    rows = [dict(env=1, reason='loss', won=False, furthest_cleared=12)]
    # lane 0: stage 2 -> 3; lane 1: loses having gone 9 -> 12 in this step; lane 2: no new blind
    p, q = packets([2, 9, 5], [3, 0, 5], [.02 + .5/24, -1.1 + .5*3/24, .01], rows)
    got, parts = transform_rewards(p, q, native_scale=.5, progress_scale=.5, terminal_scale=1., progress_power=2.)
    np.testing.assert_allclose(got, [.02 + .5*(9 - 4)/576, -1.1 + .5*(144 - 81)/576, .01], atol=2e-7)
    assert parts['progress'] == pytest.approx(.5*(5 + 63)/576)
    assert parts['terminal'] == pytest.approx(-1.)
    assert sum(parts.values()) == pytest.approx(float(got.sum()), abs=3e-7)
    whole, _ = transform_rewards(*packets([0], [24], [.5]), native_scale=.5, progress_scale=.5, progress_power=2.)
    assert whole[0] == pytest.approx(.5)                       # a whole run still sums to the scale


def test_progress_power_of_one_is_the_plain_reward_bit_for_bit():
    from balatro_ai.reward_schedule import transform_rewards
    rows = [dict(env=1, reason='loss', won=False, furthest_cleared=9),
            dict(env=2, reason='win', won=True, furthest_cleared=24)]
    for scales in (dict(native_scale=.5, progress_scale=.1, terminal_scale=2.), dict(native_scale=.5, progress_scale=.5)):
        p, q = packets([2, 9, 23], [3, 0, 0], [.02 + .5/24, -1.1, .9 + .5/24], rows)
        plain, plain_parts = transform_rewards(p, q, **scales)
        same, same_parts = transform_rewards(p, q, **scales, progress_power=1.)
        np.testing.assert_array_equal(plain, same)
        assert plain_parts == same_parts


def test_progress_power_is_validated_and_is_part_of_the_reward_objective():
    from balatro_ai.reward_schedule import validate_reward_config, validate_resume_config
    cfg = dict(width=128, layers=3, heads=4, score_prior=4., progress_reward_scale=.5)
    validate_reward_config({**cfg, 'progress_reward_power': 2.})
    for bad in (.5, 0, float('nan'), 9.):
        with pytest.raises(ValueError, match='progress_reward_power'):
            validate_reward_config({**cfg, 'progress_reward_power': bad})
    validate_resume_config({**cfg, 'progress_reward_power': 2.}, {**cfg, 'progress_reward_power': 2.})
    validate_resume_config({**cfg, 'progress_reward_power': 1.}, cfg)          # 1 is the absent default
    with pytest.raises(ValueError, match='resume'):
        validate_resume_config({**cfg, 'progress_reward_power': 2.}, cfg)


def test_the_collector_pays_progress_with_the_configured_power():
    import torch
    from balatro_ai.train import collect

    class Flat(torch.nn.Module):
        def forward(self, obs):
            value = obs['global'][:, 0]
            return value.new_zeros(obs['mask'].shape).masked_fill(~obs['mask'], -torch.inf), value, value

    def frame(stages):
        g = np.zeros((2, 1170), np.float32)
        g[:, 1111] = np.asarray(stages) / 24
        return {'global': g, 'entities': np.zeros((2, 5, 6), np.float32), 'candidates': np.zeros((2, 4, 12), np.float32),
                'mask': np.tile([1, 1, 0, 0], (2, 1))}

    class TwoSteps:
        path = [[6, 4], [7, 4]]                        # lane 0 beats blinds 6 and 7, lane 1 none

        def __init__(self):
            self.t = 0

        def step(self, actions):
            stages = self.path[self.t]
            self.t += 1
            return {**frame(stages), 'rewards': np.asarray([.5/24, 0.], np.float32), 'terminated': np.zeros(2, bool),
                    'truncated': np.zeros(2, bool), 'final_observations': {}, 'episodes': [], 'stats': {'decisions': 2}}

    config = dict(progress_reward_scale=.5, progress_reward_power=2.)
    _, batch, *_ = collect(TwoSteps(), frame([5, 4]), Flat(), 2, 'cpu', reward_config=config)
    np.testing.assert_allclose(batch['rewards'].numpy(), [[.5*(36 - 25)/576, 0.], [.5*(49 - 36)/576, 0.]], atol=2e-7)


def test_without_potential_shaping_only_the_ending_and_the_progress_pay():
    """The ablation that trains on wins and losses alone: the engine's built-in potential (up to
    0.195 over a run, paid as it rises and taken back at the end) is left out. What remains is
    the terminal reward and the configured progress reward, nothing else, also at a time limit."""
    from balatro_ai.reward_schedule import transform_rewards
    rows = [dict(env=1, reason='loss', won=False, furthest_cleared=9),
            dict(env=2, reason='win', won=True, furthest_cleared=24),
            dict(env=3, reason='step_limit', won=False, furthest_cleared=5),
            dict(env=4, reason='public_rebuild', won=False, furthest_cleared=6)]
    # Native rewards: potential change plus native progress (scale .5) plus the ending.
    p, q = packets([2, 9, 23, 4, 5], [3, 0, 0, 0, 0],
                   [.02 + .5/24, -1.1, .9 + .5/24, .03 + .5/24, .01], rows)
    got, parts = transform_rewards(p, q, native_scale=.5, progress_scale=.1, terminal_scale=2.,
                                   potential_shaping=False)
    np.testing.assert_array_equal(got, np.float32([.1/24, -2., 2. + np.float32(.1)*np.float32(1/24),
                                                   np.float32(.1)*np.float32(1/24), 0.]))
    assert parts['potential'] == 0.
    assert parts['terminal'] == pytest.approx(0.)
    # No progress reward either: the ending alone, exactly +-1 at the terminal step.
    alone, _ = transform_rewards(p, q, native_scale=.5, progress_scale=0., potential_shaping=False)
    np.testing.assert_array_equal(alone, np.float32([0., -1., 1., 0., 0.]))


def test_without_potential_shaping_the_power_progress_still_sums_to_its_scale():
    from balatro_ai.reward_schedule import transform_rewards
    rows = [dict(env=1, reason='win', won=True, furthest_cleared=24),
            dict(env=2, reason='public_rebuild', won=False, furthest_cleared=5)]
    p, q = packets([0, 12, 3], [6, 0, 0], [.05 + .5/4, .9 + .5/2, .01], rows)
    got, parts = transform_rewards(p, q, native_scale=.5, progress_scale=.5, progress_power=2.,
                                   potential_shaping=False)
    np.testing.assert_allclose(got, [.5 * (6/24)**2, 1. + .5 * (1 - (12/24)**2), 0.], atol=1e-7)
    assert parts['potential'] == 0.
    assert parts['progress'] == pytest.approx(.5 * (6/24)**2 + .5 * (1 - (12/24)**2))


def test_the_potential_switch_defaults_to_on_and_is_part_of_the_reward_objective():
    from balatro_ai.reward_schedule import transform_rewards, validate_reward_config, validate_resume_config
    p, q = packets([12, 3], [12, 4], [-.01, .02 + .5/24])
    default, _ = transform_rewards(p, q, native_scale=.5, progress_scale=.3)
    on, _ = transform_rewards(p, q, native_scale=.5, progress_scale=.3, potential_shaping=True)
    np.testing.assert_array_equal(default, on)
    validate_reward_config(dict(potential_shaping=False))
    with pytest.raises(ValueError, match='potential_shaping'):
        validate_reward_config(dict(potential_shaping='no'))
    cfg = dict(width=128, layers=3, heads=4, progress_reward_scale=.5)
    validate_resume_config({**cfg, 'potential_shaping': True}, cfg)
    with pytest.raises(ValueError, match='resume'):
        validate_resume_config({**cfg, 'potential_shaping': False}, cfg)
