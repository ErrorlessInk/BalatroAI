"""One representation per adjacent swap, with actual engine-transition checks."""
from collections import Counter

import numpy as np
import pytest
from jackdaw.core import Game, GameBuilder

from balatro_ai.env import encode_public


SWAPS = {15: ('jokers', -1), 16: ('jokers', 1),
         17: ('hand', -1), 18: ('hand', 1)}


def position(*, boss=None, identical=False):
    builder = GameBuilder(seed='ACTION_DEDUP')
    for key in (['j_joker']*5 if identical else
                ['j_joker', 'j_blueprint', 'j_brainstorm', 'j_dna', 'j_abstract']):
        builder.joker(key)
    if boss:
        builder.boss(boss)
    builder.select_blind()
    if identical:
        for _ in range(8):
            builder.card('H_A')
        snapshot = builder.build().to_dict()
        snapshot['areas']['deck'].extend(snapshot['areas']['hand'][:-8])
        snapshot['areas']['hand'] = snapshot['areas']['hand'][-8:]
        return Game.from_dict(snapshot)
    return builder.build()


def packet(game, *, candidates=64, free_moves=0):
    return encode_public(game.player_view(1709), seed='PUBLIC_DEDUP', candidates=candidates,
                         preview_budget=16, free_moves=free_moves)


def swap_key(choice):
    area, direction = SWAPS[choice['action_type']]
    index = choice['entity_target']
    return area, index-1 if direction == -1 else index


@pytest.mark.parametrize('area,left,right', [
    ('hand', 'SwapHandLeft', 'SwapHandRight'),
    ('jokers', 'SwapJokersLeft', 'SwapJokersRight'),
])
def test_each_adjacent_swap_has_one_candidate_and_preserves_engine_transition(area, left, right):
    game = position()
    choices = [c for c in packet(game)['choices'] if c['action_type'] in SWAPS
               and SWAPS[c['action_type']][0] == area]
    counts = Counter(swap_key(c)[1] for c in choices)
    expected = set(range(len(game.to_dict()['areas'][area])-1))
    assert set(counts) == expected, 'every legal adjacent transposition must remain available'
    for index in expected:
        # Independently execute both original syntactic forms, then the retained form.
        a, b, retained = game.clone(), game.clone(), game.clone()
        a.step([left, index+1])
        b.step([right, index])
        choice = next(c for c in choices if swap_key(c)[1] == index)
        retained.step(choice['engine_action'])
        assert a.state_hash() == b.state_hash() == retained.state_hash()
        assert a.player_view(1709) == b.player_view(1709) == retained.player_view(1709)
    assert all(n == 1 for n in counts.values()), 'left/right aliases still duplicate a transition'


def test_pinned_jokers_keep_every_unpinned_edge_once():
    snapshot = position().to_dict()
    snapshot['areas']['jokers'][2]['stickers']['pinned'] = True
    game = Game.from_dict(snapshot)
    choices = [c for c in packet(game)['choices'] if c['action_type'] in (15, 16)]
    assert Counter(swap_key(c)[1] for c in choices) == {0: 1, 3: 1}
    for choice in choices:
        trial = game.clone()
        trial.step(choice['engine_action'])
        assert trial.to_dict()['areas']['jokers'][2] == snapshot['areas']['jokers'][2]


def test_identical_card_attributes_do_not_merge_distinct_adjacent_positions():
    game = position(identical=True)
    choices = [c for c in packet(game)['choices'] if c['action_type'] in SWAPS]
    assert Counter(swap_key(c) for c in choices) == {
        **{('hand', i): 1 for i in range(7)}, **{('jokers', i): 1 for i in range(4)}}


def test_sort_actions_remain_even_when_the_visible_order_is_already_sorted():
    game = position()
    sort_rank = next(c['engine_action'] for c in packet(game)['choices'] if c['action_type'] == 19)
    game.step(sort_rank)
    repeated = game.clone()
    repeated.step(sort_rank)
    assert repeated.player_view(1709) == game.player_view(1709)
    assert {19, 20}.issubset({c['action_type'] for c in packet(game)['choices']})


@pytest.mark.parametrize('boss', [None, 'bl_house', 'bl_final_acorn'])
def test_hidden_deck_order_cannot_affect_swap_deduplication(boss):
    # Canonicalize both sides: transient DNA shaking hints are not snapshot fields.
    original = Game.from_dict(position(boss=boss).to_dict())
    snapshot = original.to_dict()
    snapshot['areas']['deck'].reverse()
    changed = Game.from_dict(snapshot)
    assert original.state_hash() != changed.state_hash()
    assert original.player_view(1709) == changed.player_view(1709)
    first, second = packet(original), packet(changed)
    assert first['choices'] == second['choices']
    for name in ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta'):
        np.testing.assert_array_equal(first[name], second[name])
    swaps = [swap_key(c) for c in first['choices'] if c['action_type'] in SWAPS]
    assert len(swaps) == len(set(swaps))


@pytest.mark.parametrize('candidates', [23, 64, 128])
def test_candidate_and_preview_caps_do_not_expand(candidates):
    encoded = packet(position(), candidates=candidates)
    assert encoded['candidates'].shape == (1, candidates, 40)
    assert len(encoded['choices']) == int(encoded['mask'].sum()) <= candidates
    assert encoded['stats']['preview_calls'] <= 16
    if candidates == 64:
        assert encoded['stats']['preview_calls'] == 16
    assert encoded['stats']['overflows'] == 0


def test_existing_six_free_move_cap_still_applies():
    game = position()
    before = packet(game, free_moves=5)
    after = packet(game, free_moves=6)
    assert any(c['action_type'] in SWAPS for c in before['choices'])
    assert not any(15 <= c['action_type'] <= 20 for c in after['choices'])
