"""Targets built from a search (balatro_ai/planning/ledger_targets.py)."""
import numpy as np

from balatro_ai.planning.ledger_targets import replay, soft_target


def test_a_soft_target_moves_towards_the_better_move_and_stays_near_the_prior():
    prior = np.array([0.6, 0.3, 0.1])
    same = soft_target(prior, [0., 0., 0.], [0., 0., 0.], scale=0.06)
    assert np.allclose(same, prior)
    target = soft_target(prior, [0., 5., -5.], [0., 0.1, 0.1], scale=0.06)
    assert target[1] > prior[1] and target[2] < prior[2] and abs(target.sum() - 1) < 1e-12
    # However large the lead, the clipped target stays within tanh(clip / 2) of the prior (Muesli, theorem 4.1).
    assert 0.5 * np.abs(target - prior).sum() <= np.tanh(0.5) + 1e-9


def test_an_uncertain_lead_moves_the_target_less():
    prior = np.array([0.5, 0.5])
    sure = soft_target(prior, [0., 0.03], [0., 0.001], scale=0.06, true_sd=0.06)
    unsure = soft_target(prior, [0., 0.03], [0., 0.2], scale=0.06, true_sd=0.06)
    assert sure[1] > unsure[1] > 0.5


def test_replay_scores_targets_on_the_worlds_they_were_not_built_on():
    rng = np.random.default_rng(0)
    n, K, W = 40, 3, 24
    values = np.zeros((n, K, W))
    values[:, 1, :] = 0.2                     # the second move is better in every world, the third is worse
    values[:, 2, :] = -0.2
    stage = values * 10
    probs = np.tile([0.6, 0.3, 0.1], (n, 1))
    allowed = np.tile([False, True, True], (n, 1))
    out, right, switched = replay(values, stage, probs, allowed, worlds=4, draws=3, scale=0.06, clip=1., true_sd=0.06, rng=rng)
    assert right == 1. and np.all(switched == 1.)
    assert np.allclose(out['hard']['top'], 2.) and np.all(out['hard']['flips'] == 1.)
    assert np.all(out['soft']['sampled'] > 0) and np.all(out['soft']['moved'] <= np.tanh(0.5) + 1e-9)
    assert np.all(out['soft']['sampled'] < out['hard']['sampled'])
