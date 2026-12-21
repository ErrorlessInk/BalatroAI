"""Real action tapes for public evidence, including a hidden-card counterfactual."""
from copy import deepcopy

import numpy as np
from jackdaw.core import Game, GameBuilder

from balatro_ai.env import NativeEnv, PublicObserver, encode_public


def advance(observer, game, action):
    observer.step(action)
    game.step(action)
    observer.update(game.player_view(41))


def fields(packet):
    assert packet['global'].shape[-1] == 1171, 'public history channels are missing'
    return packet['global'][0, 1112:]


def test_ectoplasm_confirms_use_from_real_outcome_and_survives_fork():
    game = GameBuilder().joker('j_joker').consumable('c_ectoplasm').select_blind().build()
    observer = PublicObserver()
    observer.update(game.player_view(41))
    advance(observer, game, ['UseConsumable', 0])
    seen = fields(observer.encode(preview_budget=0))
    np.testing.assert_allclose(seen[:2], [np.log(2), 1])
    np.testing.assert_allclose(fields(observer.fork().encode(preview_budget=0)), seen)
    np.testing.assert_array_equal(fields(encode_public(game.player_view(41)))[:2], [0, 0])
    observer.update(game.player_view(41))
    np.testing.assert_allclose(fields(observer.encode(preview_budget=0))[:2], seen[:2])


def test_gros_michel_sale_and_end_round_extinction_are_separate():
    def game():
        snapshot = GameBuilder(seed='0').joker('j_gros_michel').select_blind().build().to_dict()
        snapshot['blind']['chips'] = 1
        return Game.from_dict(snapshot)

    real = game()
    observer = PublicObserver()
    observer.update(real.player_view(41))
    advance(observer, real, ['SellCard', 'jokers', 0])
    assert fields(observer.encode(preview_budget=0))[2] == 0
    real = game()
    observer.reset()
    observer.update(real.player_view(41))
    advance(observer, real, ['PlayHand', [0]])
    assert real.player_view(41)['jokers'] == []
    np.testing.assert_array_equal(fields(observer.encode(preview_budget=0))[2:4], [1, 1])


def test_play_history_counts_public_fronts_and_only_unknown_for_facedown():
    for hidden in (False, True):
        builder = GameBuilder(seed='PILLAR_PUBLIC')
        if hidden:
            builder.boss('bl_house')
        game = builder.select_blind().build()
        view = game.player_view(41)
        front = view['hand'][0]['front']
        observer = PublicObserver()
        observer.update(view)
        advance(observer, game, ['PlayHand', [0]])
        counts = fields(observer.encode(preview_budget=0))[4:58]
        if hidden:
            index = 53
        else:
            suit, rank = front.split('_')
            index = 'SHCD'.index(suit) * 13 + '23456789TJQKA'.index(rank)
        expected = np.zeros(54)
        expected[index] = np.log(2)
        np.testing.assert_allclose(counts, expected)


def test_unobservable_pillar_copy_marker_cannot_change_inputs():
    snapshot = GameBuilder().select_blind().card('S_A').card('S_A').build().to_dict()
    hidden_copy = snapshot['areas']['hand'].pop()
    hidden_copy['facing'] = 'back'
    snapshot['areas']['deck'].append(hidden_copy)
    alternate = deepcopy(snapshot)
    snapshot['areas']['hand'][-1]['ability']['played_this_ante'] = True
    alternate['areas']['deck'][-1]['ability']['played_this_ante'] = True
    view, altered = (Game.from_dict(s).player_view(41) for s in (snapshot, alternate))
    assert view['hand'][-1]['front'] == altered['hand'][-1]['front'] == 'S_A'
    assert view['hand'][-1]['ability'] != altered['hand'][-1]['ability']
    a, b = (encode_public(v, seed="same") for v in (view, altered))
    for key in ('global', 'entities', 'inventory', 'candidates', 'mask'):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_native_and_tracker_record_same_visible_play():
    env = NativeEnv(num_envs=1, num_threads=1, candidates=64, preview_budget=0)
    env.reset_fixed(['HISTORY_SLOT'], [1], ['b_red'])
    tracker = PublicObserver()
    for name in ('SelectBlind', 'PlayHand'):
        info = env.inspect(0)
        tracker.update(info['view'])
        idx, choice = next((i, c) for i,c in enumerate(info['candidates']) if c['engine_action'][0] == name)
        tracker.step(choice['engine_action'])
        result = env.step([idx])
    tracker.update(env.inspect(0)['view'])
    np.testing.assert_array_equal(fields(result), fields(tracker.encode(preview_budget=0)))
    assert np.expm1(fields(result)[4:58]).sum() > 0


def test_exported_view_boundary_preserves_visible_pillar_debuff_and_removes_copy_flag():
    import json
    import balatro_native
    view = GameBuilder().boss('bl_pillar').select_blind().build().player_view(41)
    view['hand'][0]['ability']['played_this_ante'] = True
    view['hand'][0]['debuff'] = True
    sanitize = getattr(balatro_native, 'sanitize_public_view', None)
    assert sanitize is not None, 'Python rollouts must share the same public boundary'
    public = json.loads(sanitize(json.dumps(view)))
    assert 'played_this_ante' not in public['hand'][0]['ability']
    assert public['hand'][0]['debuff'] is True
    assert encode_public(public)['entities'][0,0,56] == 1


def test_malformed_public_view_uses_normal_validation():
    import pytest
    with pytest.raises(ValueError):
        encode_public("invalid view")


def test_identical_aces_creation_time_cannot_distinguish_raw_views_or_shadow_features():
    from balatro_ai.env import sanitize_public_view

    snapshot = GameBuilder().select_blind().card('S_A').card('S_A').build().to_dict()
    hidden = snapshot['areas']['hand'].pop()
    hidden['facing'] = 'back'
    snapshot['areas']['deck'].append(hidden)
    alternate = deepcopy(snapshot)
    snapshot['areas']['hand'][-1]['ability']['hands_played_at_create'] = 11
    alternate['areas']['deck'][-1]['ability']['hands_played_at_create'] = 11
    views = [Game.from_dict(state).player_view(41) for state in (snapshot, alternate)]
    assert views[0] != views[1]
    assert sanitize_public_view(views[0]) == sanitize_public_view(views[1])
    a, b = (encode_public(v, seed='timestamp') for v in views)
    for key in ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta'):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    assert a['choices'] == b['choices']


def test_creation_time_sanitizes_playing_zones_and_preserves_loyalty():
    from balatro_ai.env import sanitize_public_view

    view = GameBuilder().joker('j_loyalty_card').select_blind().build().player_view(41)
    playing = view['hand'][0]
    playing['ability']['hands_played_at_create'] = 9
    playing['ability']['played_this_ante'] = True
    loyalty = view['jokers'][0]
    loyalty['ability']['hands_played_at_create'] = 5
    view['play'] = [deepcopy(playing)]
    view['shop'] = {'jokers': [deepcopy(playing), deepcopy(loyalty)]}
    view['pack'] = {'cards': [deepcopy(playing), deepcopy(loyalty)]}
    public = sanitize_public_view(view)
    for card in (public['hand'][0], public['play'][0], public['shop']['jokers'][0], public['pack']['cards'][0]):
        assert card['ability']['hands_played_at_create'] == 0
        assert 'played_this_ante' not in card['ability']
    for card in (public['jokers'][0], public['shop']['jokers'][1], public['pack']['cards'][1]):
        assert card['ability']['hands_played_at_create'] == 5


def test_coupon_purchase_cannot_identify_one_of_two_redealt_kings():
    from balatro_ai.env import sanitize_public_view

    state = GameBuilder(seed='0').select_blind().chips(500).build().to_dict()
    state['game'].update(playing_card_rate=4, joker_rate=0, tarot_rate=0, planet_rate=0)
    state['tags'] = [{'key':'tag_coupon'}]
    game = Game.from_dict(state)
    game.step(['PlayHand', [0]])
    game.step(['CashOut'])
    shop = game.player_view(1)
    index, bought = next((i,c) for i,c in enumerate(shop['shop']['jokers']) if c['cost'] == 0 and c['front'])
    assert bought['front'] == 'C_K'
    assert sanitize_public_view(shop)['shop']['jokers'][index]['cost'] == 0
    game.step(['BuyCard', index])
    game.step(['NextRound'])
    game.step(['SelectBlind'])
    game.step(['Discard', [i for i,c in enumerate(game.player_view(1)['hand']) if c['front'] != 'C_K'][:5]])
    raw = game.player_view(1)
    hits = [i for i,c in enumerate(raw['hand']) if c['front'] == 'C_K']
    assert hits == [0, 1]
    assert [raw['hand'][i]['cost'] for i in hits] == [1, 0]
    assert all(raw['hand'][i]['id'] != bought['id'] for i in hits)
    public = sanitize_public_view(raw)
    a,b = [dict(public['hand'][i]) for i in hits]
    a.pop('id')
    b.pop('id')
    assert a == b
    assert 'couponed' not in a['ability']
    encoded = encode_public(raw, seed='COUPON')
    np.testing.assert_array_equal(encoded['entities'][0,:2,8:10], 0)
    other_ids = encode_public(game.player_view(2), seed='COUPON')
    for key in ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta'):
        np.testing.assert_array_equal(encoded[key], other_ids[key], err_msg=key)
    assert encoded['choices'] == other_ids['choices']


def test_pack_playing_card_price_is_private_and_shop_buy_price_is_visible():
    from balatro_ai.env import sanitize_public_view

    raw = GameBuilder().select_blind().build().player_view(91)
    card = raw['hand'][0]
    card.update(cost=5, sell_cost=2)
    card['ability']['couponed'] = True
    raw['shop'] = {'jokers':[deepcopy(card)]}
    raw['play'] = [deepcopy(card)]
    raw['pack'] = {'cards':[deepcopy(card)]}
    view = sanitize_public_view(raw)
    for c in (view['hand'][0],view['play'][0],view['pack']['cards'][0]):
        assert (c['cost'], c['sell_cost']) == (0,0)
        assert 'couponed' not in c['ability']
    assert view['shop']['jokers'][0]['cost'] == 5


def test_play_history_completeness_distinguishes_midante_attachment():
    game = GameBuilder(seed='PILLAR').select_blind().build()
    observer = PublicObserver()
    observer.update(game.player_view(41))
    advance(observer, game, ['PlayHand', [0]])
    live = observer.encode(preview_budget=0)['global'][0]
    cold = encode_public(game.player_view(41))['global'][0]
    assert len(live) > 1170, 'mid-ante history completeness flag is missing'
    assert live[1170] == 1 and cold[1170] == 0
    assert cold[1116:1170].sum() == 0 and live[1116:1170].sum() > 0


def test_hidden_purchase_history_of_held_jokers_and_consumables_is_redacted():
    from balatro_ai.env import sanitize_public_view

    real = GameBuilder().joker('j_joker').consumable('c_hermit').build().player_view(71)
    alternative = deepcopy(real)
    for zone in ('jokers','consumables'):
        alternative[zone][0]['cost'] = 0
        alternative[zone][0]['ability'].update(couponed=True, hands_played_at_create=12)
        assert real[zone][0]['sell_cost'] > 0
    a,b = sanitize_public_view(real),sanitize_public_view(alternative)
    assert a == b
    for zone in ('jokers','consumables'):
        assert a[zone][0]['sell_cost'] == real[zone][0]['sell_cost']


def test_loyalty_timestamps_one_cycle_apart_have_identical_public_phase():
    from balatro_ai.env import sanitize_public_view

    root = GameBuilder().joker('j_loyalty_card').select_blind().build().player_view(17)
    later = deepcopy(root)
    later['jokers'][0]['ability']['hands_played_at_create'] += 6
    a,b = sanitize_public_view(root), sanitize_public_view(later)
    assert a == b
    assert a['jokers'][0]['ability']['loyalty_remaining'] == root['jokers'][0]['ability']['loyalty_remaining']
