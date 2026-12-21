"""The plug-in's ledger rules (balatro_ai/planning/ledger_plugin.py) on made-up numbers."""
import numpy as np
import pytest

from balatro_ai.planning.ledger_plugin import (allowed_candidates, per_game, reach_of_early_search, replay_rounds,
                                               replay_single, safety_pick, value_pick)


def test_per_game_counts_the_games_without_a_decision():
    mean, low, high = per_game(np.array([2., 2., 2., 2.]), games=8)
    assert mean == pytest.approx(1.)
    assert 0. <= low < mean < high <= 2.
    assert per_game(np.zeros(3), games=10) == (0., 0., 0.)


def test_the_early_search_reaches_as_far_as_both_conditions_hold():
    good = (0.2, 0.05, 0.4)
    own = {1: good, 2: good, 3: (-0.01, -0.2, 0.2), 4: good}
    cumulative = {k: good for k in own}
    assert reach_of_early_search(own, cumulative) == 2            # ante 3's own gain is not positive: stop there
    cumulative[2] = (0.1, -0.01, 0.3)
    assert reach_of_early_search(own, cumulative) == 1            # antes 1..2: the interval reaches zero
    cumulative[1] = (0.1, 0., 0.3)
    assert reach_of_early_search(own, cumulative) == 0
    assert reach_of_early_search({k: good for k in range(1, 9)}, {k: good for k in range(1, 9)}) == 8


def test_allowed_candidates_need_rank_probability_and_results():
    roots = [dict(probs=[0.6, 0.3, 0.05, 0.01]), dict(probs=[0.9, 0.015])]
    values = np.zeros((2, 4, 3))
    values[0, 1, 2] = np.nan                                       # a world without a result
    values[1, 2:] = np.nan                                         # the decision had two legal moves
    ok = allowed_candidates(roots, values, top_k=3, p_min=0.02)
    assert ok.tolist() == [[True, False, True, False], [True, False, False, False]]


def test_replays_find_a_better_move_and_ignore_an_equal_one():
    rng = np.random.default_rng(0)
    n, K, W = 40, 3, 24
    noise = rng.normal(0, 1, (n, 1, W))                            # shared by the candidates of a world
    truth = np.zeros((n, K, W)) + noise
    truth[:, 1] += 1.                                              # candidate 1 is one blind better everywhere
    values = truth + rng.normal(0, 0.1, (n, K, W))
    allowed = np.ones((n, K), bool)
    gains, switched, jobs = replay_rounds(values, {'stage': truth}, allowed, (2, 2), 20, rng)
    assert gains['stage'].mean() == pytest.approx(1., abs=0.05) and switched.mean() > 0.95
    assert (jobs >= 2 * 3 + 2 * 2).all() and (jobs <= 4 * 3).all()
    single, moved = replay_single(values, {'stage': truth}, allowed, 4, 0., 20, rng)
    assert single['stage'].mean() == pytest.approx(1., abs=0.05) and moved.mean() > 0.95
    # A challenger that is not allowed is never played.
    none, moved = replay_single(values, {'stage': truth}, allowed & (np.arange(K) != 1), 4, 0., 20, rng)
    assert abs(none['stage'].mean()) < 0.05
    # No real difference: the judged gain is about zero whatever the rule picks.
    flat = np.zeros((n, K, W)) + noise
    gains, _, _ = replay_rounds(flat + rng.normal(0, 1, (n, K, W)), {'stage': flat}, allowed, (2, 2), 20, rng)
    assert abs(gains['stage'].mean()) < 1e-9


def test_the_safety_rule_switches_only_for_strictly_more_cleared_worlds():
    worlds = np.arange(4)
    clear = np.zeros((4, 4, 6))
    value = np.zeros((4, 4, 6))
    clear[0, 0, :4] = [1, 1, 1, 0]                                 # decision 0: nobody beats three of four
    clear[0, 1, :4] = [1, 1, 0, 1]
    clear[1, 0, :4] = [1, 0, 0, 0]                                 # decision 1: candidates 1 and 3 level at three
    clear[1, 1, :4] = [1, 1, 1, 0]
    clear[1, 3, :4] = [0, 1, 1, 1]
    value[1, 3, :4] = 0.5                                          # ... the value reading prefers candidate 3
    clear[2, 0, :4] = [0, 0, 0, 0]                                 # decision 2: candidate 2 has a world without a result
    clear[2, 2, :4] = [1, 1, 1, np.nan]
    clear[2, 1, :4] = [1, 0, 0, 0]
    clear[3, 0, :4] = 1                                            # decision 3: the policy's move is safe
    clear[3, 1, :4] = 1
    assert safety_pick(clear, value, 4, worlds, 'value').tolist() == [0, 3, 1, 0]
    assert safety_pick(clear, value, 4, worlds, 'order').tolist() == [0, 1, 1, 0]
    assert safety_pick(clear, value, 2, worlds, 'value').tolist() == [0, 1, 1, 0]       # fewer candidates
    assert safety_pick(clear, value, 1, worlds, 'value').tolist() == [0, 0, 0, 0]
    # Worlds outside the picking set do not count.
    clear[0, 1, 4:] = 1
    assert safety_pick(clear, value, 4, worlds, 'value')[0] == 0


def test_the_value_rule_needs_a_positive_lead():
    value = np.zeros((2, 3, 4))
    value[0, 2] = 0.3
    value[1, 1] = -0.2
    assert value_pick(value, 3, np.arange(4)).tolist() == [2, 0]
    assert value_pick(value, 2, np.arange(4)).tolist() == [0, 0]
