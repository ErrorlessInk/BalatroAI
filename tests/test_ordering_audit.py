"""Contract tests for the offline, public-only ordering recommendation audit."""
from copy import deepcopy
import importlib
import importlib.util

import pytest
from jackdaw.core import Game, GameBuilder
from jackdaw.core.game import encode_action

from balatro_ai.env import sanitize_public_view


@pytest.fixture
def audit():
    # A missing implementation is an explicit failing contract, not a skipped test.
    assert importlib.util.find_spec('balatro_ai.experiments.ordering_audit') is not None
    return importlib.import_module('balatro_ai.experiments.ordering_audit')


def board(jokers, cards=('S_2', 'H_3'), *, editions=None, boss=None):
    builder = GameBuilder(seed='ORDER_AUDIT_TEST')
    if boss:
        builder.boss(boss)
    builder.select_blind()
    for i, key in enumerate(jokers):
        builder.joker(key, edition=editions[i] if editions else None)
    for card in cards:
        if isinstance(card, str):
            builder.card(card)
        else:
            builder.card(card[0], enhancement=card[1], seal=card[2])
    state = builder.build().to_dict()
    state['areas']['deck'].extend(state['areas']['hand'][:-len(cards)])
    state['areas']['hand'] = state['areas']['hand'][-len(cards):]
    state['blind']['chips'] = 1e12
    return Game.from_dict(state)


def test_add_before_multiply_has_hand_calculated_score_and_does_not_mutate(audit):
    game = board(['j_ramen', 'j_joker'])
    before = game.state_hash()
    view = game.player_view(87654)
    original = deepcopy(view)
    result = audit.recommend_order(view, [0], budget=16, seed=19)
    # High Card: 5+2 chips, 1 base mult. Ramen then Joker: 7*(2+4).
    # Joker then Ramen: 7*((1+4)*2).
    assert result['baseline_score'] == 42
    assert result['chosen']['score'] == 70
    assert result['chosen']['order'] == [1, 0]
    assert result['chosen']['minimum_adjacent_swaps'] == 1
    assert result['score_calls'] == 2
    assert result['exactness']['eligible']
    assert view == original and game.state_hash() == before


@pytest.mark.parametrize('budget', [1, 16, 64])
def test_budget_counts_actual_scoring_calls_and_positions_stay_distinct(audit, monkeypatch, budget):
    view = board(['j_joker'] * 6).player_view(87654)
    original_step = Game.step
    calls = []

    def count_scoring(self, action):
        if encode_action(action)[0] == 'PlayHand':
            calls.append(action)
        return original_step(self, action)

    monkeypatch.setattr(Game, 'step', count_scoring)
    result = audit.recommend_order(view, [0], budget=budget, seed=19)
    assert result['score_calls'] == len(calls) == budget
    orders = [tuple(row['order']) for row in result['evaluations']]
    assert len(set(orders)) == len(orders)
    assert all(sorted(order) == list(range(6)) for order in orders)
    assert orders[0] == tuple(range(6))
    # Equal-scoring instances still have distinct positions; ties retain identity.
    assert result['chosen']['order'] == list(range(6))


def test_reversal_requires_ten_executable_adjacent_swaps(audit):
    plan = audit.adjacent_swap_plan([4, 3, 2, 1, 0])
    items = list(range(5))
    for action, index in plan:
        assert action == 'SwapJokersLeft'
        items[index - 1], items[index] = items[index], items[index - 1]
    assert items == [4, 3, 2, 1, 0]
    assert len(plan) == 10
    for bad in ([0, 0], [1, 2], [-1, 0]):
        with pytest.raises(ValueError):
            audit.adjacent_swap_plan(bad)


def test_actual_optimum_can_exceed_six_swap_cap(audit):
    game = board(['j_joker', 'j_jolly', 'j_zany', 'j_abstract', 'j_half'],
                 cards=('S_2', 'H_2', 'D_2', 'C_3'), editions=['polychrome'] * 5)
    result = audit.recommend_order(game.player_view(87654), [0, 1, 2],
                                   exhaustive=True, seed=19)
    assert result['score_calls'] == 120
    assert result['chosen']['order'] == [4, 3, 2, 1, 0]
    assert result['chosen']['minimum_adjacent_swaps'] == 10
    assert result['chosen']['exceeds_six_swap_cap']


def test_hidden_rng_and_deck_order_cannot_affect_recommendation(audit):
    game = board(['j_blueprint', 'j_ramen', 'j_joker'])
    state = game.to_dict()
    state['areas']['deck'].reverse()
    state['rng'] = Game.new('b_red', seed='UNRELATED_HIDDEN_SEED').to_dict()['rng']
    state['run']['seed'] = state['rng']['seed']
    other = Game.from_dict(state)
    left, right = [g.player_view(87654) for g in (game, other)]
    assert sanitize_public_view(left) == sanitize_public_view(right)
    # Also reject a private copy bit accidentally present in the external format.
    left['hand'][0]['ability']['played_this_ante'] = True
    right['hand'][0]['ability']['played_this_ante'] = False
    a, b = [audit.recommend_order(v, [0], budget=16, seed=19) for v in (left, right)]
    assert a['chosen']['order'] == b['chosen']['order']
    assert a['public_view_sha256'] == b['public_view_sha256']
    assert [(x['order'], x['score'], x['side_effects']) for x in a['evaluations']] == [
        (x['order'], x['score'], x['side_effects']) for x in b['evaluations']]


@pytest.mark.parametrize('jokers,cards,boss', [
    (['j_misprint', 'j_joker'], ('S_2', 'H_3'), None),
    (['j_joker', 'j_ramen'], (('S_2', 'm_lucky', None), 'H_3'), None),
    (['j_baron', 'j_mime'], ('S_2', 'H_K', 'S_K', 'C_3'), 'bl_hook'),
])
def test_chance_scenario_is_not_certified_as_exact(audit, jokers, cards, boss):
    result = audit.recommend_order(board(jokers, cards, boss=boss).player_view(87654),
                                   [0], budget=16, seed=19)
    assert not result['exactness']['eligible']
    assert result['exactness']['uncertainties']
    assert result['scenario'] == 'low_chance_scenario'
    assert not result['claims_expectation']


def test_concealed_cards_and_unknown_jokers_fail_closed(audit):
    view = board(['j_joker', 'j_ramen']).player_view(87654)
    hidden = deepcopy(view)
    hidden['hand'][1]['face_down'] = True
    assert not audit.classify_public_view(hidden)['eligible']
    unknown = deepcopy(view)
    unknown['jokers'][0]['key'] = 'j_new_unknown_mechanic'
    assert not audit.classify_public_view(unknown)['eligible']


def test_midas_vampire_preserves_non_score_tradeoff_in_report(audit):
    game = board(['j_vampire', 'j_midas_mask'], cards=('S_K', 'H_3'))
    result = audit.recommend_order(game.player_view(87654), [0], budget=16, seed=19)
    assert result['exactness']['eligible']
    assert result['exactness']['persistent_side_effects_possible']
    assert result['has_distinct_persistent_outcomes']
    assert result['chosen']['order'] == [1, 0]
    before = result['evaluations'][0]['side_effects']
    after = result['chosen']['side_effects']
    assert any(x['card']['key'] == 'm_gold' for x in before['playing_cards_added'])
    assert not any(x['card']['key'] == 'm_gold' for x in after['playing_cards_added'])
    assert after['jokers_changed']


def test_pinned_joker_is_never_crossed(audit):
    view = board(['j_ramen', 'j_joker', 'j_blueprint', 'j_half']).player_view(87654)
    view['jokers'][1]['stickers']['pinned'] = True
    result = audit.recommend_order(view, [0], exhaustive=True, seed=19)
    assert result['score_calls'] == 2
    assert all(row['order'][:2] == [0, 1] for row in result['evaluations'])


def test_oversized_exhaustive_and_invalid_selection_are_refused(audit):
    view = board(['j_joker'] * 7).player_view(87654)
    with pytest.raises(ValueError, match='six'):
        audit.recommend_order(view, [0], exhaustive=True)
    for selected in ([], [0, 0], [12]):
        with pytest.raises(ValueError):
            audit.recommend_order(view, selected, budget=16)
    with pytest.raises(ValueError):
        audit.recommend_order(view, [0], budget=0)


def test_benchmark_has_bounded_large_boards_and_measured_regret(audit):
    report = audit.run_benchmark(repeats=1, seed=19)
    assert set(range(2, 9)) <= {row['joker_count'] for row in report['fixtures']}
    reversal = next(row for row in report['fixtures'] if row['name'] == 'five_joker_reversal')
    assert reversal['methods']['exhaustive']['chosen']['minimum_adjacent_swaps'] == 10
    for row in report['fixtures']:
        for name, method in row['methods'].items():
            assert method['latency_ms']['p50'] >= 0
            assert method['latency_ms']['p95'] >= method['latency_ms']['p50']
            if name.startswith('bounded_'):
                assert method['score_calls'] <= int(name.split('_')[1])
            if row['joker_count'] > 6:
                assert 'exhaustive' not in row['methods']
                assert method['oracle_immediate_score_regret'] is None
    assert report['invariance']['passed']
