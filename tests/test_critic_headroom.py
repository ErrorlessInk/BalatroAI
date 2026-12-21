"""Critic headroom (experiments/critic_headroom.py): the luck-free accuracy of a value estimate,
the out-of-fold refit, and a small run on the engine.

The engine part needs a module with ``scout_many`` and ``observe`` (native-v8l or later).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from balatro_ai.experiments import critic_headroom as ch

ROOT = Path(__file__).resolve().parents[1]


def _supports_scouts():
    try:
        from balatro_ai.env import NativeEnv
        env = NativeEnv(num_envs=2, num_threads=1)
        env.reset()
        env.scout_many([(0, 1, 5)])
        env.observe()
        return True
    except (AttributeError, TypeError):
        return False


def _states(n=4000, worlds=4, luck=1., seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.normal(0., 1., n)                       # E[G | state], spread 1
    outcomes = truth[:, None] + rng.normal(0., luck, (n, worlds))
    return truth, outcomes


def test_the_truth_scores_one_and_a_constant_zero_whatever_the_luck():
    truth, outcomes = _states(luck=2.)                  # luck 4x the spread of the truth
    exact, flat = ch.noise_corrected(truth, outcomes), ch.noise_corrected(np.zeros_like(truth), outcomes)
    assert exact['ev_true'] == pytest.approx(1., abs=.05)
    assert flat['ev_true'] == pytest.approx(0., abs=.05)
    assert exact['within'] == pytest.approx(4., rel=.05) and exact['between'] == pytest.approx(1., rel=.1)
    # Against single outcomes even the truth explains only the share the luck leaves.
    assert exact['ceiling'] == pytest.approx(.2, abs=.02)
    assert exact['ev_single'] == pytest.approx(.2, abs=.03)


def test_half_the_truth_scores_three_quarters():
    truth, outcomes = _states(luck=1.)
    s = ch.noise_corrected(.5 * truth, outcomes)        # error .5 x truth: mse .25 of a spread of 1
    assert s['ev_true'] == pytest.approx(.75, abs=.05)
    assert s['corr_true'] == pytest.approx(1., abs=.05)


def test_one_world_per_state_is_refused():
    truth, outcomes = _states(worlds=1)
    with pytest.raises(ValueError):
        ch.noise_corrected(truth, outcomes)


def test_the_refit_finds_a_linear_truth_and_not_a_random_one():
    rng = np.random.default_rng(1)
    n, d = 1500, 20
    x = rng.normal(size=(n, d))
    truth = x[:, :3] @ np.array([1., -.5, .25])
    outcomes = truth[:, None] + rng.normal(0., 1., (n, 3))
    fit, alphas = ch.ridge_cv(x, outcomes.mean(1), folds=5, seed=0)
    assert len(alphas) == 5
    assert ch.noise_corrected(fit, outcomes)['ev_true'] > .9
    noise = rng.normal(size=(n, d))
    junk, _ = ch.ridge_cv(noise, outcomes.mean(1), folds=5, seed=0)
    assert ch.noise_corrected(junk, outcomes)['ev_true'] < .1


def test_phase_split_features_give_each_phase_its_own_weights():
    x = np.array([[1., 2.], [3., 4.]])
    hand = np.array([True, False])
    assert ch.phase_features(x, hand).tolist() == [[1., 2., 0., 0., 1.], [0., 0., 3., 4., 0.]]


def test_summary_reports_each_estimate_with_its_spread():
    truth, outcomes = _states(n=600, worlds=3)
    rng = np.random.default_rng(2)
    records = [dict(branched=True, complete=True, apart=0, hand=bool(i % 2), value=float(t), winp=.5,
                    worlds=[dict(G=float(g), won=int(g > 0), reason='loss') for g in row])
               for i, (t, row) in enumerate(zip(truth, outcomes))]
    records.append(dict(branched=False, complete=False, apart=0, worlds=[]))
    features = np.vstack([rng.normal(size=(600, 8)), np.full((1, 8), np.nan)])   # one row per record
    s = ch.summarize(records, features, folds=3, boot=20)
    assert s['states'] == 601 and s['used'] == 600
    head = s['return']['value head']
    assert head['ev_true'] == pytest.approx(1., abs=.1) and head['ev_true_se'] > 0
    assert set(s['return']) >= {'value head', 'value head, affine refit', 'refit on the state token', 'spread'}
    assert set(s['win']) >= {'win head', 'win head, affine refit', 'refit on the state token', 'spread'}
    assert set(s['return']['value head by phase']) == {'hand', 'build'}
    json.dumps(s)


@pytest.mark.skipif(not _supports_scouts(), reason='native module has no scouts')
def test_worlds_share_the_past_and_part_at_the_branch(tmp_path):
    import torch
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0,
               free_moves=False, exhaustive_preview=True, lookahead_samples=2,
               progress_reward_scale=.5, progress_reward_power=2., potential_shaping=False)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'run'), '--updates', '1'])
    model, state = load_model_checkpoint(tmp_path / 'run' / 'checkpoints' / 'latest.pt', 'cpu')
    games = [('b_red', 65000 + i) for i in range(4)]
    with torch.no_grad():
        records, features, _ = ch.run_batch(model.eval(), 'cpu', state['config'], games, 3, 2,
                                            branch_at=[1, 2, 4, 6])
    width = int(state['config']['width'])
    assert features.shape == (4, width) and np.isfinite(features).all()
    json.dumps(records)                                  # the CLI writes them as JSON lines
    assert all(r['branched'] and r['complete'] for r in records)
    assert sum(r['apart'] for r in records) == 0, 'the worlds of a game parted before the branch'
    assert [r['at'] for r in records] == [1, 2, 4, 6]
    for r in records:
        assert np.isfinite([r['value'], r['winp']]).all()
        assert len(r['worlds']) == 3
        for w in r['worlds']:
            assert w['reason'] in ('win', 'loss', 'step_limit')
            # The return from the branch on is the training objective: +-1 at the end plus
            # .5 x the squared stage gained since the branch (no potential here).
            if w['reason'] != 'step_limit':
                gained = .5 * ((w['stage'] / 24) ** 2 - (r['branch_stage'] / 24) ** 2)
                assert w['G'] == pytest.approx((1. if w['won'] else -1.) + gained, abs=1e-4)
    # After the branch each world goes its own way (its own luck and its own sampled moves).
    assert any(len({w['steps'] for w in r['worlds']}) > 1 for r in records)
