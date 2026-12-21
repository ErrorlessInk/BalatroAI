import importlib.util
import json

import pytest


def test_seed_splits_are_reproducible_and_disjoint():
    from balatro_ai.evaluation_utils import seed_for

    validation = {seed_for("validation", "b_red", 1, i) for i in range(256)}
    testing = {seed_for("test", "b_red", 1, i) for i in range(256)}
    assert validation.isdisjoint(testing)
    assert len(validation) == 256
    assert seed_for("validation", "b_red", 1, 7) == seed_for("validation", "b_red", 1, 7)
    assert seed_for("validation", "b_red", 1, 7) != seed_for("validation", "b_blue", 1, 7)
    with pytest.raises(ValueError):
        seed_for("train", "b_red", 1, 0)


def test_wilson_reports_uncertainty_at_zero_and_one():
    from balatro_ai.evaluation_utils import wilson_interval

    low, high = wilson_interval(0, 100)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert 0.03 < high < 0.04
    low, high = wilson_interval(100, 100)
    assert 0.96 < low < 0.97
    assert high == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_cell_counts_truncations_without_turning_them_into_wins():
    from balatro_ai.evaluation_utils import summarize_cell

    rows = [
        {"won": True, "ante": 9, "rounds": 24, "reason": "won"},
        {"won": False, "ante": 3, "rounds": 6, "reason": "lost"},
        {"won": False, "ante": 5, "rounds": 12, "reason": "step_limit"},
    ]
    cell = summarize_cell("b_red", 8, rows)
    assert cell["wins"] == 1
    assert cell["episodes"] == 2
    assert cell["attempts"] == 3
    assert cell["win_rate"] == pytest.approx(1 / 2)
    assert cell["conservative_win_rate"] == pytest.approx(1 / 3)
    assert cell["censored"] == 1
    assert not cell["quality_valid"]
    assert cell["truncations"] == 1
    assert cell["mean_rounds"] == 14


def test_no_completed_episode_has_no_invented_winrate():
    from balatro_ai.evaluation_utils import summarize_cell
    cell = summarize_cell("b_red", 1, [{"won": False, "reason": "public_rebuild"}])
    assert cell["episodes"] == 0 and cell["attempts"] == 1
    assert cell["win_rate"] is None and cell["ci_low"] is None
    assert cell["conservative_win_rate"] == 0
    assert cell["rebuild_errors"] == 1 and cell["truncations"] == 1


def test_public_search_never_mutates_view_and_respects_budget():
    from balatro_ai.search import search_action
    from jackdaw.core import Game
    from jackdaw.engine.actions import SelectBlind

    if importlib.util.find_spec("balatro_native") is None:
        pytest.skip("native extension is needed for policy-ready public candidates")
    from balatro_ai.env import encode_public

    game = Game.new(seed="SEARCH_TEST")
    game.step(SelectBlind())
    view = game.player_view(9021)
    before = json.dumps(view, sort_keys=True)
    packet = encode_public(view, seed="SEARCH_CAND", candidates=32, preview_budget=8)
    choices = packet["choices"]
    result = search_action(view, choices, budget=12, depth=2, top_k=3, seed=123)
    assert 0 <= result.action_index < len(choices)
    assert result.simulations <= 12
    assert result.root_worlds >= 1
    assert json.dumps(view, sort_keys=True) == before
    assert game.state_hash() == game.clone().state_hash()


def test_search_does_not_treat_losing_ante8_as_a_win():
    from balatro_ai.search import search_action
    from jackdaw.core import GameBuilder
    from jackdaw.engine.actions import PlayHand

    game = GameBuilder().ante(8).boss("bl_wall").select_blind().hands(1).build()
    view = game.player_view(99)
    losing = game.clone()
    losing.step(PlayHand((0,)))
    assert losing.phase.value == "game_over"
    # The raw flag is set by vanilla before it checks whether the last boss was lost.
    assert losing.won
    choices = [
        {"action_type": 0, "card_target": [0], "entity_target": None},
        {"action_type": 1, "card_target": [0], "entity_target": None},
    ]
    result = search_action(view, choices, budget=2, depth=1, top_k=2, preview_budget=0)
    assert result.values[0] < 0
    assert result.action_index == 1
