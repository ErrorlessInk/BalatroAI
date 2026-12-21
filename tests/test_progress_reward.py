"""Bounded curriculum progress must describe actual clears and retain sparse control."""
import numpy as np
import pytest

from balatro_ai.env import NativeEnv
from balatro_ai.search import heuristic_actions
from balatro_ai.evaluation_utils import summarize_cell
from balatro_ai.experiments.learning import result_metrics


def test_historical_reach_survives_ante_reduction_and_labels_legacy():
    rows = [dict(reason='loss', won=False, ante=3, max_ante=4, rounds=8),
            dict(reason='loss', won=False, ante=2, max_ante=2, rounds=4)]
    cell = summarize_cell('b_red', 1, rows)
    assert cell['reach_ante4'] == .5
    assert cell['mean_max_ante'] == 3
    assert cell['reach_uses_legacy_terminal_ante'] is False
    legacy = summarize_cell('b_red', 1, [dict(reason='loss', won=False, ante=4, rounds=8)])
    assert legacy['reach_ante4'] == 1
    assert legacy['reach_uses_legacy_terminal_ante'] is True


def test_experiment_metrics_use_historical_reach_after_ante_reduction():
    rows = [dict(reason='loss', won=False, ante=3, max_ante=4, rounds=8)]
    cell = summarize_cell('b_red', 1, rows)
    evaluation = dict(episodes=1, wins=0, cells=[cell], quality_valid=True,
                      censored=0, attempts=1)
    metrics = result_metrics(evaluation, rows, dict(steps=0, stats={}), None)
    assert metrics['reach_ante4'] == 1
    assert metrics['mean_max_ante'] == 4
    assert metrics['reach_uses_legacy_terminal_ante'] is False


def test_training_summary_retains_highest_ante():
    from balatro_ai.train import add_episode, empty_summary
    summary = empty_summary()
    add_episode(summary, dict(reason='loss', won=False, ante=3, max_ante=4,
                              rounds=8, stake=1, deck='b_red'))
    assert summary['by_deck']['b_red']['max_ante'] == 4
    assert summary['by_stake']['1']['max_ante'] == 4
    assert summary['by_deck']['b_red']['ante_sum'] == 3


def test_progress_trained_search_rejects_inconsistent_return_objective(tmp_path, monkeypatch):
    from argparse import Namespace
    from balatro_ai.evaluate import evaluate
    import balatro_ai.checkpoint
    class StubModel:
        def eval(self):
            return self
    path = tmp_path/'checkpoint.pt'
    path.write_bytes(b'test-stub')
    monkeypatch.setattr(balatro_ai.checkpoint, 'load_model_checkpoint',
                        lambda *args: (StubModel(), {'config': {'progress_reward_scale': .5}}))
    with pytest.raises(ValueError, match='search does not yet support progress_reward_scale'):
        evaluate(Namespace(device='cpu', checkpoint=str(path), search_budget=1))


@pytest.mark.parametrize('scale', [-.1, 1.01, float('nan'), float('inf')])
def test_progress_scale_rejects_invalid_values(scale):
    with pytest.raises(ValueError, match='progress_reward_scale'):
        NativeEnv(num_envs=1, progress_reward_scale=scale)


def test_sparse_and_progress_same_worlds_have_bounded_return_difference():
    base = dict(num_envs=4, num_threads=2, candidates=64, preview_budget=16, max_steps=500)
    sparse = NativeEnv(**base)
    shaped = NativeEnv(**base, progress_reward_scale=.5)
    seeds = ['PROGRESS_CHECK_'+str(i) for i in range(4)]
    p = sparse.reset_fixed(seeds, [1]*4, ['b_yellow']*4, public_seeds=[11,12,13,14])
    q = shaped.reset_fixed(seeds, [1]*4, ['b_yellow']*4, public_seeds=[11,12,13,14])
    active = np.ones(4, bool)
    total = np.zeros(4)
    highest = np.zeros(4)
    clears = 0
    for _ in range(502):
        np.testing.assert_array_equal(p['candidates'], q['candidates'])
        actions = heuristic_actions(p)
        p, q = sparse.step(actions), shaped.step(actions)
        total[active] += (q['rewards']-p['rewards'])[active]
        for row in q['episodes']:
            i = row['env']
            if not active[i]:
                continue
            assert row['reason'] in ('win', 'loss')
            assert row['max_ante'] >= row['ante']
            assert row['progress_reward_scale'] == .5
            assert np.isclose(total[i], .5*row['furthest_cleared']/24, atol=2e-6)
            assert 0 <= total[i] <= .5+2e-6
            clears += row['furthest_cleared'] > 0
            active[i] = False
        stage = q['global'][:, 1111]*24
        assert np.all(stage[active] >= highest[active])
        highest[active] = stage[active]
        if not active.any():
            break
    assert not active.any()
    assert clears > 0, 'fixture must exercise real blind-clear bonus'


def test_skip_pays_no_progress_and_does_not_change_high_water_mark():
    env = NativeEnv(num_envs=1, num_threads=1, progress_reward_scale=.5)
    p = env.reset()
    # Native action 3 skips the small/big blind, but does not beat it.
    index = np.flatnonzero((p['candidates'][0,:,0] == 3) & p['mask'][0].astype(bool))[0]
    q = env.step([int(index)])
    assert q['global'][0,1111] == 0
    assert q['meta'][0,4] == 0
    assert q['rewards'][0] == 0
