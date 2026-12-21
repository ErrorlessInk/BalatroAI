"""Public-memory counterfactuals and independently enumerated redraw events."""
from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
from jackdaw.core import Game, GameBuilder

from balatro_ai.env import encode_public


def small_game(hand, deck, *, hand_size=None, jokers=(), boss=None):
    """Keep only explicitly named physical cards; duplicate fronts remain distinct."""
    builder = GameBuilder(seed="PUBLIC_MEMORY_TEST")
    for joker in jokers:
        builder.joker(joker)
    if boss:
        builder.boss(boss)
    builder.select_blind()
    for card in [*hand, *deck]:
        if isinstance(card, str):
            builder.card(card)
        else:
            builder.card(card[0], enhancement=card[1])
    snapshot = builder.build().to_dict()
    cards = snapshot["areas"]["hand"][-(len(hand) + len(deck)):]
    snapshot["areas"]["hand"] = cards[:len(hand)]
    snapshot["areas"]["deck"] = cards[len(hand):]
    snapshot["areas"]["play"] = []
    snapshot["areas"]["discard"] = []
    snapshot["game"]["hand_size"] = len(hand) if hand_size is None else hand_size
    return Game.from_dict(snapshot)


def encode(view, *, candidates=512, preview_budget=0):
    return encode_public(view, seed="SAME_PUBLIC_MEMORY", candidates=candidates,
                         preview_budget=preview_budget)


def discard_row(packet, selected):
    assert packet["candidates"].shape[-1] >= 40, "conditional draw fields are missing"
    for choice, row in zip(packet["choices"], packet["candidates"][0]):
        if choice["action_type"] == 1 and choice["card_target"] == list(selected):
            return row
    raise AssertionError(f"discard {selected} absent from exhaustive small candidate table")


def rank_suit(front):
    suit, rank = front.split("_")
    return ({"T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}.get(rank)
            or int(rank)), suit


def brute_events(hand, deck, selected, draws, need=5):
    """Enumerate physical draw subsets, then count each target event separately."""
    kept = [rank_suit(c) for i, c in enumerate(hand) if i not in selected]
    outcomes = [kept + [rank_suit(deck[i]) for i in indices]
                for indices in combinations(range(len(deck)), draws)]
    windows = [set(range(start, start + need)) for start in range(2, 16 - need)]
    windows.append({14, *range(2, need + 1)})

    def probability(predicate):
        return sum(predicate(cards) for cards in outcomes) / len(outcomes)

    suits = max(probability(lambda cs, s=s: sum(c[1] == s for c in cs) >= need)
                for s in "SHCD")
    ranks = [max(probability(lambda cs, r=r, n=n: sum(c[0] == r for c in cs) >= n)
                 for r in range(2, 15)) for n in (2, 3, 4)]
    straight = max(probability(lambda cs, w=w: w.issubset({c[0] for c in cs}))
                   for w in windows)
    return [suits, *ranks, straight]


def test_full_public_card_groups_preserve_joint_attributes_and_permanent_chips():
    a = small_game(["C_2", "D_3"], ["S_A", "H_A"]).player_view(32)
    b = deepcopy(a)
    next(c for c in a["deck"] if c["front"] == "S_A")["key"] = "m_glass"
    next(c for c in b["deck"] if c["front"] == "H_A")["key"] = "m_glass"
    p, q = encode(a), encode(b)
    assert "inventory" in p, "complete public deck groups are missing"
    # The old independent marginals collide; the new full tuples must not.
    np.testing.assert_array_equal(p["global"][0, :1092], q["global"][0, :1092])
    assert not np.array_equal(p["inventory"], q["inventory"])
    c = deepcopy(a)
    next(card for card in c["deck"] if card["remaining"])["perma_bonus"] = 100
    assert not np.array_equal(p["inventory"], encode(c)["inventory"])


def test_inventory_counts_duplicate_cards_and_is_public_order_invariant():
    game = small_game(["S_A", "D_3"], ["S_A", "S_A", "H_2"])
    view = game.player_view(73)
    p = encode(view)
    assert "inventory" in p, "complete public deck groups are missing"
    groups = p["inventory"][0]
    aces = groups[(groups[:, 1] == 1) & (groups[:, 2] == .25)]
    assert len(aces) == 1
    np.testing.assert_allclose(aces[0, 6:8], [3 / 16, 2 / 16])
    permuted = deepcopy(view)
    permuted["deck"].reverse()
    q = encode(permuted)
    for key in ("global", "entities", "inventory", "candidates", "mask", "meta"):
        np.testing.assert_array_equal(p[key], q[key])
    snapshot = game.to_dict()
    snapshot["areas"]["deck"].reverse()
    hidden_order = Game.from_dict(snapshot).player_view(73)
    assert view == hidden_order
    np.testing.assert_array_equal(p["inventory"], encode(hidden_order)["inventory"])


def test_round_counts_are_public_and_private_copy_history_is_masked():
    view = small_game(["S_A", "H_A"], ["D_3"]).player_view(42)
    view["hands"]["High Card"]["played_this_round"] = 2
    view["hands"]["Pair"]["played_this_round"] = 3
    view["hand"][0]["ability"]["played_this_ante"] = True
    p = encode(view)
    assert p["global"].shape[-1] >= 1110, "round/public-pool memory is missing"
    np.testing.assert_allclose(p["global"][0, 1092:1094], np.log1p([2, 3]))
    assert p["entities"][0, 0, 56] == 0
    assert p["entities"][0, 1, 56] == 0
    np.testing.assert_allclose(p["global"][0, 1104:1109], np.log1p([3, 1, 1, 0, 0]))
    assert p["global"][0, 1109] == 1


def test_hidden_hand_and_face_down_discards_are_not_known_draw_cards():
    game = GameBuilder().boss("bl_house").select_blind().build()
    p = encode(game.player_view(58))
    assert p["global"].shape[-1] >= 1110, "public pool uncertainty is missing"
    np.testing.assert_allclose(p["global"][0, 1104:1109], np.log1p([52, 52, 44, 8, 0]))
    assert p["global"][0, 1109] == 0
    game.step(["Discard", [0]])
    view = game.player_view(58)
    p = encode(view)
    assert np.isclose(p["global"][0, 1108], np.log1p(1))
    discards = p["candidates"][0, p["mask"][0].astype(bool)]
    discards = discards[discards[:, 0] == 1]
    assert len(discards) and (discards[:, 32] == 0).all()
    assert (discards[:, 33:39] == 0).all()
    assert (discards[:, 39] == 1).all()


@pytest.mark.parametrize("hand,deck,selected", [
    (["H_2", "D_2", "S_3", "S_4", "C_K"], ["S_5", "H_2", "D_2", "S_6"], [0, 1, 4]),
    (["S_2", "H_K", "D_Q", "C_J", "S_9"], ["H_2", "D_2", "C_2", "S_3", "H_4"], [1, 2, 3, 4]),
    (["S_A", "H_2", "D_3", "C_4", "S_K"], ["S_5", "H_6", "D_7", "C_Q"], [4]),
    (["S_Q", "H_K", "D_A", "C_2", "S_8"], ["S_3", "H_6", "D_7", "C_Q"], [4]),
])
@pytest.mark.parametrize("four_fingers", [False, True])
def test_redraw_events_match_exhaustive_tiny_decks(hand, deck, selected, four_fingers):
    jokers = ["j_four_fingers"] if four_fingers else []
    game = small_game(hand, deck, jokers=jokers)
    row = discard_row(encode(game.player_view(41)), selected)
    draws = min(len(selected), len(deck))
    assert row[32] == 1 and row[39] == 0
    assert np.isclose(row[33], draws / 5)
    np.testing.assert_allclose(row[34:39], brute_events(hand, deck, selected, draws,
                                                      4 if four_fingers else 5), atol=2e-7)


def test_rank_probability_is_best_single_target_not_union_of_pairs():
    hand = ["S_2", "H_3", "D_K", "C_Q", "S_A"]
    deck = ["H_2", "D_3", "C_5", "S_6"]
    row = discard_row(encode(small_game(hand, deck).player_view(92)), [4])
    assert np.isclose(row[35], .25)  # P(draw 2) OR P(draw 3) would be .5.


@pytest.mark.parametrize("hand_size,deck,boss,expected", [
    (5, ["H_2", "D_3"], None, 2),
    (4, ["H_2", "D_3", "C_4", "S_5"], None, 0),
    (4, ["H_2", "D_3", "C_4", "S_5"], "bl_serpent", 3),
    (5, ["H_2", "D_3"], "bl_serpent", 2),
    (5, [], None, 0),
])
def test_refill_respects_oversized_hand_serpent_first_discard_and_depletion(hand_size, deck, boss, expected):
    # The oversized hand can keep more than its limit; ordinary refill is then zero.
    hand = ["S_A", "H_K", "D_Q", "C_J", "S_T", "H_9"]
    selected = [0, 1, 2, 3] if hand_size == 5 else [0]
    game = small_game(hand, deck, hand_size=hand_size, boss=boss)
    assert game.player_view(33)["current_round"]["discards_used"] == 0
    row = discard_row(encode(game.player_view(33)), selected)
    assert row[32] == 1
    assert np.isclose(row[33], expected / 5)
    before = len(game.player_view(33)["hand"])
    game.step(["Discard", selected])
    after = len(game.player_view(33)["hand"])
    assert after - (before - len(selected)) == expected


@pytest.mark.parametrize("joker", ["j_shortcut", "j_smeared", "j_trading"])
def test_unsupported_rule_or_dynamic_discard_masks_probability(joker):
    game = small_game(["S_2", "H_3", "D_4"], ["C_5", "S_6"], jokers=[joker])
    row = discard_row(encode(game.player_view(32)), [0])
    np.testing.assert_array_equal(row[32:39], np.zeros(7))
    assert row[39] == 0  # Known pool; the probability rule is unsupported.


@pytest.mark.parametrize("enhancement", ["m_stone", "m_wild"])
def test_unsupported_rank_or_suit_enhancement_masks_probability(enhancement):
    game = small_game(["S_2", "H_3", "D_4"], [("C_5", enhancement), "S_6"])
    row = discard_row(encode(game.player_view(32)), [0])
    np.testing.assert_array_equal(row[32:40], np.zeros(8))


def test_hidden_joker_masks_rules_without_claiming_the_draw_pool_is_unknown():
    game = (GameBuilder().joker("j_four_fingers").boss("bl_final_acorn")
            .select_blind().build())
    view = game.player_view(34)
    assert view["jokers"][0]["face_down"]
    row = discard_row(encode(view), [0])
    np.testing.assert_array_equal(row[32:40], np.zeros(8))


def test_disabled_serpent_uses_ordinary_refill():
    game = small_game(["S_A", "H_K", "D_Q", "C_J", "S_T", "H_9"],
                      ["H_2", "D_3", "C_4", "S_5"], hand_size=4, boss="bl_serpent")
    game.debug_set_blind_disabled()
    row = discard_row(encode(game.player_view(35)), [0])
    assert row[32] == 1 and row[33] == 0
    game.step(["Discard", [0]])
    assert len(game.player_view(35)["hand"]) == 5


def test_underfilled_hand_draws_to_limit_not_just_discard_count():
    game = small_game(["S_A", "H_K", "D_Q"],
                      ["H_2", "D_3", "C_4", "S_5", "H_6", "C_7", "D_8"], hand_size=8)
    row = discard_row(encode(game.player_view(36)), [0])
    assert row[32] == 1 and np.isclose(row[33], 6 / 5)
    game.step(["Discard", [0]])
    assert len(game.player_view(36)["hand"]) == 8


def test_non_discards_have_no_redraw_predictions():
    p = encode(small_game(["S_A", "H_K"], ["D_Q", "C_J"]).player_view(43))
    assert p["candidates"].shape[-1] >= 40, "conditional draw fields are missing"
    rows = p["candidates"][0, p["mask"][0].astype(bool)]
    assert (rows[rows[:, 0] != 1, 32:40] == 0).all()


def test_pruning_keeps_best_public_discard_event_witnesses_without_preview_cost():
    game = small_game(["S_A", "S_K", "S_Q", "H_2", "D_2", "C_3", "H_5", "D_7"],
                      ["S_J", "S_T", "S_9", "S_8", "S_2", "H_2", "C_2", "D_4"])
    full = encode(game.player_view(67))
    small = encode(game.player_view(67), candidates=23)
    assert full["candidates"].shape[-1] >= 40, "conditional draw fields are missing"
    for packet in (full, small):
        assert packet["stats"]["preview_calls"] == 0
    a = full["candidates"][0, full["mask"][0].astype(bool)]
    b = small["candidates"][0, small["mask"][0].astype(bool)]
    a, b = a[a[:, 0] == 1], b[b[:, 0] == 1]
    for column in (34, 35, 36, 38):
        assert np.isclose(a[:, column].max(), b[:, column].max())


def test_inventory_overflow_is_reported_without_truncating_public_count_summary():
    view = GameBuilder().build().player_view(81)
    for bonus in range(1, 130):
        card = deepcopy(view["deck"][0])
        card["perma_bonus"] = bonus
        view["deck"].append(card)
    view["deck_size"] += 129
    p = encode(view)
    assert "inventory" in p, "complete public deck groups are missing"
    assert np.count_nonzero(p["inventory"][0, :, 6]) == 128
    assert p["stats"]["overflows"] == 53  # 52 originals + 129 new full tuples.
    assert np.isclose(p["global"][0, 1104], np.log1p(181))
