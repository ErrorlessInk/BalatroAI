import numpy as np
import pytest
from balatro_ai.env import NativeEnv


def make(n=2, **kw):
    return NativeEnv(num_envs=n, num_threads=2, seed=123, stakes=[1], decks=["b_red"],
                     max_steps=kw.pop("max_steps", 100), candidates=64,
                     preview_budget=kw.pop("preview_budget", 8), **kw)


def choose(packet, action):
    return [int(np.flatnonzero((c[:, 0] == action) & m.astype(bool))[0])
            for c, m in zip(packet["candidates"], packet["mask"])]


def test_repeatable_and_immutable():
    a, b = make(), make()
    p, q = a.reset(), b.reset()
    before = p["global"].copy()
    for key in ("global", "entities", "candidates", "mask", "meta"):
        np.testing.assert_array_equal(p[key], q[key])
    acts = choose(p, 2)
    p2, q2 = a.step(acts), b.step(acts)
    np.testing.assert_array_equal(before, p["global"])
    np.testing.assert_array_equal(p2["candidates"], q2["candidates"])
    assert p2["stats"]["decisions"] == 2
    assert p2["stats"]["preview_calls"] > 0
    assert len(a.inspect(0)["view"]["hand"]) == 8
    assert p2["candidates"][:,:,7].sum() > 0


def test_preview_budget_does_not_advance_real_game():
    a, b = make(preview_budget=0), make(preview_budget=16)
    for env in (a, b):
        p = env.reset_fixed(["one", "two"], [1, 8], ["b_red", "b_painted"])
        env.step(choose(p, 2))
    assert a.inspect(1)["view"] == b.inspect(1)["view"]
    assert len(a.inspect(1)["view"]["hand"]) == 10
    v = a.inspect(0)["view"]
    assert "seed" not in v["run"] and "rng" not in v


def test_invalid_action_atomic_and_time_limit():
    env = make(max_steps=1)
    p = env.reset()
    first = env.inspect(0)
    with pytest.raises(ValueError):
        env.step([0, 900])
    assert env.inspect(0) == first
    final = env.step(choose(p, 2))
    assert final["truncated"].all()
    assert all(x["reason"] == "step_limit" for x in final["episodes"])
    assert set(final["final_observations"]) == {0, 1}
    assert final["stats"]["engine_steps"] == 2


def test_hidden_deck_permutation_cannot_change_model_inputs():
    from jackdaw.core import Game
    from jackdaw.engine.actions import SelectBlind
    from balatro_ai.env import encode_public

    original = Game.new("b_red", 1, "HIDDENTEST")
    original.step(SelectBlind())
    edited = original.to_dict()
    edited["areas"]["deck"].reverse()
    variant = Game.from_dict(edited)
    assert original.state_hash() != variant.state_hash()
    first = original.player_view(123)
    second = variant.player_view(123)
    assert first == second
    a, b = (encode_public(view, seed="SEPARATE", rounds_beaten=5) for view in (first, second))
    assert a["meta"][0, 4] == 5
    for key in ("global", "entities", "candidates", "mask"):
        np.testing.assert_array_equal(a[key], b[key])
    assert a["choices"] == b["choices"]


def test_blind_shop_pack_and_targets():
    env = make(n=1, preview_budget=32)
    p = env.reset_fixed(["PHASE001"], [1], ["b_yellow"])
    phases = set()
    for _ in range(35):
        phase = int(p["meta"][0, 0])
        phases.add(phase)
        c = p["candidates"][0, p["mask"][0].astype(bool)]
        actions = c[:, 0]
        if phase == 0:
            desired = 2
        elif phase == 1:
            index = int(np.argmax(np.where((actions == 0) & (c[:, 7] > 0), c[:, 8], -1)))
            p = env.step([index])
            continue
        elif phase == 2:
            desired = 4
        elif phase == 3:
            desired = 13
        elif phase == 4:
            card_rows = p["entities"][0, p["entities"][0,:,0] == 5]
            assert len(card_rows) and np.all(card_rows[:,1] > 0)
            assert 14 in actions and 7 in actions
            break
        assert desired in actions
        p = env.step([int(np.flatnonzero(actions == desired)[0])])
    assert phases == {0, 1, 2, 3, 4}


def test_four_fingers_and_held_steel_baron_have_coverage():
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public

    builder = GameBuilder().joker("j_four_fingers").joker("j_baron").select_blind()
    for key, enhancement in [("H_2", None), ("H_4", None), ("H_7", None), ("H_9", None),
                             ("S_K", "m_steel"), ("D_K", None), ("C_A", None)]:
        builder.card(key, enhancement=enhancement)
    game = builder.build()
    snap = game.to_dict()
    extra = snap["areas"]["hand"][:-7]
    snap["areas"]["deck"].extend(extra)
    snap["areas"]["hand"] = snap["areas"]["hand"][-7:]
    view = GameBuilder().build().from_dict(snap).player_view(55)
    p = encode_public(view, candidates=64, preview_budget=16)
    available = p["candidates"][0, p["mask"][0].astype(bool)]
    plays = available[available[:,0] == 0]
    assert any(row[17] == 6 and np.count_nonzero(row[2:7] >= 0) == 4 for row in plays)
    assert any(row[7] and row[17] == 1 and sum(row[2:7] >= 0) == 1 and row[18] > 0 for row in plays)
    assert any(row[17] == 2 for row in plays)


def test_certified_scores_match_real_game_and_chance_is_flagged():
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public

    game = GameBuilder().select_blind().build()
    p = encode_public(game.player_view(293), candidates=64, preview_budget=32)
    verified = 0
    for row, desc in zip(p["candidates"][0], p["choices"]):
        if row[19]:
            actual = game.preview_play(desc["card_target"]).total
            assert np.isclose(row[8], np.log1p(actual))
            assert row[8] == row[9]
            verified += 1
    assert verified > 0

    # Face-down cards are assigned plausible substitutes by the independent world.
    hidden = GameBuilder().boss("bl_house").select_blind().build()
    q = encode_public(hidden.player_view(293), candidates=64, preview_budget=32)
    previewed = q["candidates"][0, q["candidates"][0,:,7] > 0]
    assert len(previewed) and (previewed[:,12] == 1).all()
    assert (previewed[:,19] == 0).all()


def test_negative_jokers_and_overflow_are_visible():
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public

    builder = GameBuilder().joker("j_ice_cream")
    for _ in range(7):
        builder.joker("j_joker", edition="negative")
    g = builder.build()
    packet = encode_public(g.player_view(991))
    jokers = packet["entities"][0, packet["entities"][0, :, 0] == 2]
    assert len(jokers) == 8
    assert np.all(jokers[1:,10] == 1)
    assert jokers[0,41] > 0 and jokers[0,48] > 0  # extra.chips and extra.chip_mod
    assert packet["stats"]["overflows"] == 0
    for _ in range(90):
        builder.joker("j_joker", edition="negative")
    overflow = encode_public(builder.build().player_view(991))
    assert overflow["stats"]["overflows"] == 2


def test_public_inventory_joint_counts_and_stone_unknown():
    from copy import deepcopy
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public
    view = GameBuilder().build().player_view(42)
    changed = deepcopy(view)
    for card in changed["deck"]:
        card.update(key="m_steel", seal="Red")
    first, second = [encode_public(v)["global"][0] for v in (view, changed)]
    assert len(second) in (1171, 1178)  # schema 5/6, or schema 7 with its seven appended strength features
    assert np.any(first[256:] != second[256:])
    for offset in (256, 620):
        np.testing.assert_array_equal(second[offset+350:offset+364], [0]+[.25]*13)
    stone = GameBuilder().card("H_K", enhancement="m_stone").build().player_view(42)
    features = encode_public(stone)["global"][0]
    assert features[256] == 1/16  # unknown rank, unknown suit


def test_unpreviewed_face_down_hand_labels_are_conditional():
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public
    view = GameBuilder().boss("bl_house").select_blind().build().player_view(221)
    p = encode_public(view, preview_budget=0)
    hand_actions = p["candidates"][0, p["mask"][0].astype(bool)]
    hand_actions = hand_actions[hand_actions[:,0] < 2]
    assert len(hand_actions) and (hand_actions[:,7] == 0).all()
    assert (hand_actions[:,12] == 1).all()


def test_aura_selects_each_editionless_card_for_slot_and_pack():
    from copy import deepcopy
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public
    view = GameBuilder().select_blind().card("S_A", edition="foil").consumable("c_aura").build().player_view(32)
    for t in (11, 14):
        v = deepcopy(view)
        if t == 14:
            v["phase"] = "pack_opening"
            v["pack"] = {"kind":"Spectral", "choices_remaining":1, "cards":v["consumables"]}
            v["consumables"] = []
        packet = encode_public(v, preview_budget=0)
        choices = [c for c in packet["choices"] if c["action_type"] == t]
        assert all(c["engine_action"][2] == c["card_target"] for c in choices)
        eligible = {i for i,c in enumerate(v["hand"]) if not c["edition"]}
        assert {c["card_target"][0] for c in choices} == eligible
        from jackdaw.core import Game
        trial = Game.from_player_view(v, seed="AURA_TARGET")
        chosen = max(choices, key=lambda c:c["card_target"][0])
        target = chosen["card_target"][0]
        trial.step(chosen["engine_action"])
        if t == 11:
            assert trial.player_view(33)["hand"][target]["edition"] in {"foil", "holo", "polychrome"}


def test_fixed_public_seed_is_lane_independent():
    single = make(n=1)
    batch = make(n=2)
    a = single.reset_fixed(["SAME"], [1], ["b_red"], public_seeds=[738])
    b = batch.reset_fixed(["DIFFERENT", "SAME"], [3, 1], ["b_painted", "b_red"], public_seeds=[71,738])
    a, b = single.step(choose(a,2)), batch.step(choose(b,2))
    for key in ("global","entities","candidates","mask"):
        np.testing.assert_array_equal(a[key][0],b[key][1])


def test_public_seed_does_not_select_next_actual_random_run():
    envs = [make(n=1, max_steps=2) for _ in range(2)]
    hands = []
    for env, public_seed in zip(envs, (51, 716)):
        p = env.reset_fixed(["start"], [1], ["b_red"], public_seeds=[public_seed])
        p = env.step(choose(p, 2))
        p = env.step(choose(p, 0))  # step limit, automatic reset
        assert p["truncated"][0]
        env.step(choose(p, 2))
        hands.append([c["front"] for c in env.inspect(0)["view"]["hand"]])
    assert hands[0] == hands[1]


@pytest.mark.parametrize(("boss","start"), [("bl_eye",984),("bl_mouth",996)])
def test_boss_remembers_public_played_hand(boss, start):
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public
    game = GameBuilder().boss(boss).select_blind().build()
    game.step(["PlayHand", [0]])
    packet = encode_public(game.player_view(54), preview_budget=0)
    np.testing.assert_array_equal(packet["global"][0,start:start+12], [1]+[0]*11)
