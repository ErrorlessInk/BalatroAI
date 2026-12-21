"""Simulator-scoped certainty checks at the public preview boundary."""
from copy import deepcopy

import numpy as np
import pytest
from jackdaw.core import Game, GameBuilder

from balatro_ai.env import encode_public


def single_card_game(card='H_A', enhancement=None, *, back='b_red', jokers=(),
                     perma_bonus=0):
    builder = GameBuilder(back=back, seed='STONE_VAMP')
    for joker in jokers:
        builder.joker(joker)
    builder.select_blind().card(card, enhancement=enhancement)
    state = builder.build().to_dict()
    state['areas']['deck'].extend(state['areas']['hand'][:-1])
    state['areas']['hand'] = state['areas']['hand'][-1:]
    state['areas']['hand'][0]['ability']['perma_bonus'] = perma_bonus
    return Game.from_dict(state)


def preview(game, *, seed='PUBLIC_CERTAINTY'):
    packet = encode_public(game.player_view(77), seed=seed, candidates=64,
                           preview_budget=16)
    index = next(i for i, choice in enumerate(packet['choices'])
                 if choice['action_type'] == 0 and choice['card_target'] == [0])
    return packet, packet['choices'][index], packet['candidates'][0, index]


@pytest.mark.parametrize(('back', 'bonus', 'raw_scores'), [
    # Plasma balances (1e12 + 16) chips and 1 or 21 mult before squaring.
    ('b_plasma', 1e12, (2.50000000008e23, 2.50000000018e23)),
    # Both endpoints reach the observation's 1e30 cap although Lucky changes the score.
    ('b_red', 1e30, (1e30, 2.1000000000000002e31)),
])
def test_lossy_endpoint_encoding_cannot_certify_a_chance_dependent_score(back, bonus, raw_scores):
    game = single_card_game(enhancement='m_lucky', back=back, perma_bonus=bonus)
    actual = tuple(game.preview_play([0], rolls=bound).total for bound in ('low', 'high'))
    assert actual == raw_scores
    assert actual[0] != actual[1]
    _, choice, row = preview(game)
    assert choice['preview_valid']
    assert row[8] == row[9], 'the public float32 encoding deliberately remains bounded'
    assert not choice['certified_public_score'], 'encoding equality is not raw-score equality'
    assert row[13] == 1, 'raw endpoint variation must survive the lossy score encoding'


def test_overflowed_raw_scores_do_not_become_finite_certificates():
    game = single_card_game(back='b_plasma', perma_bonus=1e308)
    assert all(np.isinf(game.preview_play([0], rolls=bound).total) for bound in ('low', 'high'))
    _, choice, row = preview(game)
    assert np.isfinite(row[8:11]).all(), 'the observation still bounds its numeric features'
    assert not choice['certified_public_score']


@pytest.mark.parametrize(('jokers', 'scores'), [
    (('j_vampire',), (7, 17)),
    (('j_midas_mask', 'j_pareidolia'), (7, 16)),
])
def test_stone_transformations_flag_latent_identity_despite_visible_cards(jokers, scores):
    games = [single_card_game(card, 'm_stone', jokers=jokers) for card in ('H_2', 'S_A')]
    assert games[0].player_view(77) == games[1].player_view(77)
    assert not any(card['face_down'] for card in games[0].player_view(77)['hand'])
    for game, expected in zip(games, scores):
        assert [game.preview_play([0], rolls=bound).total for bound in ('low', 'high')] == [expected]*2
    first, choice, row = preview(games[0])
    second, other, _ = preview(games[1])
    assert first['choices'] == second['choices']
    np.testing.assert_array_equal(first['candidates'], second['candidates'])
    assert choice['preview_valid'] and choice['log_score_low'] == choice['log_score_high']
    assert choice['conditional_on_hidden_world'] and other['conditional_on_hidden_world']
    assert row[12] == 1 and not choice['certified_public_score']


def test_plain_stone_remains_certifiable_when_its_base_cannot_affect_scoring():
    game = single_card_game('H_2', 'm_stone')
    _, choice, row = preview(game)
    assert game.preview_play([0], rolls='low').total == 55
    assert choice['certified_public_score']
    assert not choice['conditional_on_hidden_world'] and row[13] == 0


@pytest.mark.parametrize('jokers', [('j_midas_mask',), ('j_pareidolia',)])
def test_nontransforming_stone_jokers_do_not_claim_a_latent_score_dependency(jokers):
    game = single_card_game('H_2', 'm_stone', jokers=jokers)
    _, choice, _ = preview(game)
    assert not choice['conditional_on_hidden_world']
    assert not choice['certified_public_score'], 'the conservative no-Joker certificate remains'


def test_debuffed_vampire_does_not_expose_a_stone_base():
    game = single_card_game('H_2', 'm_stone', jokers=('j_vampire',))
    state = deepcopy(game.to_dict())
    state['areas']['jokers'][0]['debuff'] = True
    _, choice, _ = preview(Game.from_dict(state))
    assert not choice['conditional_on_hidden_world']
    assert not choice['certified_public_score']


@pytest.mark.parametrize('disabled', [False, True])
def test_hook_previews_label_sampled_discards_outside_the_roll_endpoints(disabled):
    builder = (GameBuilder(seed='HOOK_SCORE').boss('bl_hook').select_blind()
               .card('C_2').card('H_3', enhancement='m_steel').card('D_4').card('S_5'))
    state = builder.build().to_dict()
    state['areas']['deck'].extend(state['areas']['hand'][:-4])
    state['areas']['hand'] = state['areas']['hand'][-4:]
    state['blind']['disabled'] = disabled
    view = Game.from_dict(state).player_view(77)
    scores = []
    for seed in ('0', '1'):
        packet = encode_public(view, seed=seed, candidates=64, preview_budget=32)
        index = next(i for i, choice in enumerate(packet['choices'])
                     if choice['action_type'] == 0 and choice['card_target'] == [0])
        choice, row = packet['choices'][index], packet['candidates'][0, index]
        assert choice['preview_valid'] and row[8] == row[9] and row[13] == 0
        scores.append(row[8])
        assert choice['conditional_on_hidden_world'] is (not disabled)
        assert not choice['certified_public_score']
    # 5 base chips + the played 2, with Steel either discarded or still held.
    np.testing.assert_allclose(scores, np.log1p([10, 10] if disabled else [7, 10]), rtol=1e-6)


def test_certainty_semantics_have_a_new_schema_without_changing_shapes_or_actions():
    packet, _, _ = preview(single_card_game())
    spec = packet['spec']
    assert spec['schema_version'] == 6
    assert spec['action_version'] == 3
    assert (spec['global_dim'], spec['entity_count'], spec['entity_dim'],
            spec['inventory_count'], spec['inventory_dim'], spec['candidate_dim']) == (
                1171, 96, 57, 128, 8, 40)
    assert packet['stats']['preview_calls'] <= 16
