"""Public counterfactuals and exact, bounded-score mechanic regressions."""
from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
from jackdaw.core import Game, GameBuilder
from balatro_ai.env import encode_public


def fixed_hand(cards, jokers=(), back="b_red", boss=None):
    builder = GameBuilder(back=back, seed="MECHANICS_FIXED")
    if boss:
        builder.boss(boss)
    for joker in jokers:
        builder.joker(joker)
    builder.select_blind()
    for card in cards:
        if isinstance(card, str):
            builder.card(card)
        else:
            builder.card(card[0], enhancement=card[1], seal=card[2])
    snapshot = builder.build().to_dict()
    snapshot["areas"]["deck"].extend(snapshot["areas"]["hand"][:-len(cards)])
    snapshot["areas"]["hand"] = snapshot["areas"]["hand"][-len(cards):]
    return Game.from_dict(snapshot)


def assert_public_difference(a, b):
    p, q = [encode_public(v, preview_budget=0, seed="SAME_PUBLIC") for v in (a, b)]
    assert any(not np.array_equal(p[k], q[k]) for k in ("global", "entities"))
    return p, q


@pytest.mark.parametrize("which", ["fool", "tag_count", "tag_order", "orbital", "garbage", "handy", "last_hand"])
def test_strategic_public_counterfactuals_are_observable(which):
    a = GameBuilder(back="b_anaglyph").ante(3).consumable("c_fool").build().player_view(32)
    b = deepcopy(a)
    if which == "fool":
        a["game"]["last_tarot_planet"], b["game"]["last_tarot_planet"] = "c_death", "c_wheel_of_fortune"
    elif which == "tag_count":
        a["tags"], b["tags"] = ["tag_double"], ["tag_double"] * 5
    elif which == "tag_order":
        a["tags"], b["tags"] = ["tag_foil", "tag_negative"], ["tag_negative", "tag_foil"]
    elif which == "orbital":
        for v, hand in ((a, "High Card"), (b, "Flush")):
            v["blinds"]["Small"].update(tag="tag_orbital", orbital_hand=hand)
    elif which == "garbage":
        for v, value in ((a, 1), (b, 30)):
            v["game"]["unused_discards"] = value
            v["blinds"]["Small"]["tag"] = "tag_garbage"
    elif which == "handy":
        a["game"]["hands_played"], b["game"]["hands_played"] = 2, 30
    else:
        a["game"]["last_hand_played"], b["game"]["last_hand_played"] = "Pair", "Flush"
    assert_public_difference(a, b)


def test_pending_tags_keep_order_and_counts_even_with_entity_overflow():
    view = GameBuilder().build().player_view(82)
    view["tags"] = ["tag_foil", "tag_negative"] + ["tag_double"] * 100
    p = encode_public(view, preview_budget=0)
    tags = p["entities"][0, p["entities"][0, :, 0] == 6]
    assert len(tags) == 96
    assert list(tags[:3, 2]) == [0, 1, 2]
    assert len(set(tags[:3, 1])) == 3
    assert np.all((tags[:, 1] >= 300) & (tags[:, 1] < p["spec"]["center_count"]))
    assert p["stats"]["overflows"] == 6
    # Counts remain complete when the ordered entity tape is clipped.
    assert np.isclose(p["global"][0, 1008:1032].sum(), 102 / 8)


PHOTO_CARDS = ["S_A", "H_A", "C_4", "D_6", "S_8", "H_T", "C_Q", ("D_K", "m_glass", None)]
PHOTO_JOKERS = ["j_photograph", "j_hanging_chad", "j_blueprint", "j_brainstorm"]


def test_mechanism_preview_finds_glass_copy_first_face_at_equal_budget():
    game = fixed_hand(PHOTO_CARDS, PHOTO_JOKERS)
    scores = {cards: game.preview_play(cards, rolls="low").total
              for n in range(1, 6) for cards in combinations(range(8), n)}
    packet = encode_public(game.player_view(32), candidates=64, preview_budget=16, seed="AUDIT_ONLY")
    previewed = [scores[tuple(c["card_target"])] for c in packet["choices"]
                 if c["action_type"] == 0 and c["preview_valid"]]
    assert max(scores.values()) == 143360
    assert max(previewed) == max(scores.values())
    assert packet["stats"]["preview_calls"] <= 16


@pytest.mark.parametrize("cards,jokers,back,boss", [
    (["S_9", "S_8", "H_7", "S_6", "S_3", "C_K", "D_2", "C_5"], ["j_four_fingers"], "b_red", None),
    (["S_2", "H_4", "D_6", "C_8", "S_T", "C_K", "H_A", "D_3"], ["j_shortcut"], "b_red", None),
    ([("S_K", "m_steel", "Red"), ("H_K", "m_steel", None), "D_K", "C_2", "C_3", "H_7", "S_9", "D_A"],
     ["j_baron", "j_mime", "j_blueprint"], "b_red", None),
    (PHOTO_CARDS, PHOTO_JOKERS[::-1], "b_red", None),
    (PHOTO_CARDS, ["j_joker", "j_stuntman"], "b_plasma", None),
    (PHOTO_CARDS, [], "b_red", "bl_psychic"),
    (PHOTO_CARDS, [], "b_red", "bl_flint"),
])
def test_engine_preview_agrees_on_public_mechanics(cards, jokers, back, boss):
    game = fixed_hand(cards, jokers, back, boss)
    packet = encode_public(game.player_view(32), candidates=128, preview_budget=32)
    checked = 0
    for choice in packet["choices"]:
        if choice["action_type"] == 0 and choice["preview_valid"]:
            for bound in ("low", "high"):
                score = game.preview_play(choice["card_target"], rolls=bound).total
                assert np.isclose(choice[f"log_score_{bound}"], np.log1p(score), rtol=2e-6)
            checked += 1
    assert checked > 0


def test_fool_memory_is_identity_token_without_action_pointer_shift():
    view = GameBuilder(back="b_magic").build().player_view(38)
    view["game"]["last_tarot_planet"] = "c_death"
    packet = encode_public(view, preview_budget=0)
    memory = packet["entities"][0, packet["entities"][0, :, 0] == 7]
    assert len(memory) == 1 and memory[0, 1] > 0
    for choice, row in zip(packet["choices"], packet["candidates"][0]):
        if choice["action_type"] == 11:
            assert packet["entities"][0, int(row[1]), 0] == 3


def test_rule_arithmetic_four_fingers_shortcut_plasma_and_bosses():
    # Four Fingers may use different four-card straight and flush subsets of five.
    four = fixed_hand(["S_9", "S_8", "H_7", "S_6", "S_3", "C_K", "D_2", "C_5"], ["j_four_fingers"])
    score = four.preview_play([0, 1, 2, 3, 4])
    assert score.hand_type == "Straight Flush"
    assert score.total == (100 + 9 + 8 + 7 + 6 + 3) * 8
    shortcut = fixed_hand(["S_2", "H_4", "D_6", "C_8", "S_T", "C_K", "H_A", "D_3"], ["j_shortcut"])
    assert shortcut.preview_play([0, 1, 2, 3, 4]).total == (30 + 2 + 4 + 6 + 8 + 10) * 4
    cards = ["S_A", "H_A", "C_4", "D_6", "S_8", "H_T", "C_Q", "D_K"]
    # Pair 10 chips/2 mult; two Aces 22 chips; Stuntman +250; Joker +4;
    # Plasma balances both sides at (282 + 6)/2 = 144.
    plasma = fixed_hand(cards, ["j_joker", "j_stuntman"], "b_plasma")
    assert plasma.preview_play([0, 1]).total == 144 ** 2
    assert fixed_hand(cards, boss="bl_flint").preview_play([0, 1]).total == (5 + 22) * 1
    assert fixed_hand(cards, boss="bl_psychic").preview_play([0, 1]).total == 0


def test_rule_arithmetic_steel_baron_mime_red_seal_and_copy_order():
    held = fixed_hand([("S_K", "m_steel", "Red"), ("H_K", "m_steel", None), "D_K", "C_2", "C_3", "H_7", "S_9", "D_A"],
                      ["j_baron", "j_mime", "j_blueprint"])
    # First King: (Steel + Baron) * (base + Mime + Red) = 6 factors;
    # second: 4 factors; plain King: 2. Rightmost Blueprint has no target.
    assert held.preview_play([3]).total == int(7 * 1.5 ** 12)
    cards = ["S_2", "H_4", "D_6", "C_8", "S_T", "C_K", "H_A", "D_3"]
    assert fixed_hand(cards, ["j_blueprint", "j_joker"]).preview_play([0]).total == 7 * 9
    assert fixed_hand(cards, ["j_joker", "j_blueprint"]).preview_play([0]).total == 7 * 5
    assert fixed_hand(cards, ["j_joker", "j_brainstorm"]).preview_play([0]).total == 7 * 9
    assert fixed_hand(cards, ["j_brainstorm", "j_joker"]).preview_play([0]).total == 7 * 5


def test_mime_retriggers_held_blue_seal_and_gold_at_round_end():
    game = fixed_hand([("S_A", None, "Blue"), "H_A", "C_A", ("D_2", "m_gold", None),
                       "S_8", "H_T", "C_Q", "D_K"], ["j_mime"])
    game.debug_set(chips=299)
    dollars = game.dollars
    game.step(["PlayHand", [1, 2]])
    view = game.player_view(40)
    assert view["phase"] == "round_eval"
    assert [c["key"] for c in view["consumables"]] == ["c_mercury", "c_mercury"]
    assert game.dollars - dollars == 6


def test_preview_keeps_resource_preserving_clear_alternative():
    game = fixed_hand([("S_A", None, "Blue"), ("H_A", "m_gold", "Red"),
                       ("C_4", None, "Gold"), "D_6", "S_8", "H_T", "C_Q", "D_K"], ["j_mime"])
    game.debug_set(chips=290)
    packet = encode_public(game.player_view(94), candidates=64, preview_budget=16)
    previews = [c for c in packet["choices"] if c["action_type"] == 0 and c["preview_valid"]]
    assert any({0, 1}.isdisjoint(c["card_target"]) and game.preview_play(c["card_target"]).total >= 10
               for c in previews)
    # Also retain immediate scoring strength: this is an alternative, not a hard rule
    # to keep the resource cards when playing them is necessary.
    assert any({0, 1}.issubset(c["card_target"]) for c in previews)
