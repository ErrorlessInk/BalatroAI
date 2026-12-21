"""History-safe public search and exact greedy-tie regressions."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from jackdaw.core import Game, GameBuilder, ViewTracker

from balatro_ai import env as public_env
from balatro_ai.search import search_action


def observer(seed="PUBLIC_OBSERVER"):
    cls = getattr(public_env, "PublicObserver", None)
    assert cls is not None, "history-aware public observer is missing"
    return cls(seed=seed)


def consumed_tag_history():
    view = GameBuilder(seed="TAG_FIXTURE").ante(2).consumable("c_mercury").build().player_view(923)
    view["blinds"]["Small"].update(tag="tag_handy", orbital_hand=None)
    real = Game.from_player_view(view, seed="SEPARATE_TEST_WORLD")
    tracker = ViewTracker(seed="PUBLIC_WORLD_HISTORY")
    tracker.update(view)
    tracked = observer()
    tracked.update(view)
    action = ["SkipBlind"]
    real.step(action)
    tracker.step(action)
    assert tracked.step(action)
    next_view = real.player_view(923)
    # Handy triggers immediately: its history is known, but there is no pending tag.
    assert "tag_handy" not in next_view["tags"]
    history = tracker.update(next_view)
    tracked.update(next_view)
    return next_view, tracked, history


def test_public_observer_preserves_consumed_tag_history_and_fork_rekeys_ids():
    view, tracked, history = consumed_tag_history()
    packet = tracked.encode(seed="LEAF", preview_budget=0)
    stateless = public_env.encode_public(view, seed="LEAF", preview_budget=0)
    # Inherited awarded-tag bitmap: sorted tag_handy is index10 in135:159.
    assert packet["global"][0, 145] == 1
    assert stateless["global"][0, 145] == 0
    world = Game.from_player_view(view, shadow=history, seed="WORLD_FORK")
    renamed = world.player_view(0xBA1A7)
    assert renamed["consumables"][0]["id"] != view["consumables"][0]["id"]
    forked = tracked.fork(view=renamed, seed="INDEPENDENT_ACTOR")
    assert forked.encode(seed="LEAF", preview_budget=0)["global"][0, 145] == 1
    edited = deepcopy(renamed)
    edited["game"]["dollars"] += 1
    with pytest.raises(ValueError, match="same public"):
        tracked.fork(view=edited)


def test_public_observer_fork_does_not_mutate_root_history():
    view = GameBuilder().ante(2).build().player_view(172)
    view["blinds"]["Small"].update(tag="tag_handy", orbital_hand=None)
    root = observer()
    root.update(view)
    branch = root.fork(seed="BRANCH")
    real = Game.from_player_view(view, seed="WORLD")
    real.step(["SkipBlind"])
    branch.step(["SkipBlind"])
    branch.update(real.player_view(172))
    assert branch.encode(preview_budget=0)["global"][0, 145] == 1
    assert root.encode(preview_budget=0)["global"][0, 145] == 0


def test_search_leaf_policy_receives_history_and_root_is_immutable():
    view, tracked, history = consumed_tag_history()
    packet = tracked.encode(seed="ROOT", preview_budget=0)
    choices = [c for c in packet["choices"] if c["action_type"] in (2, 3)]
    assert len(choices) == 2

    class InspectHistory(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []

        def forward(self, obs):
            self.seen.append(float(obs["global"][0, 145]))
            v = obs["global"].new_zeros(len(obs["global"]))
            logits = v.new_zeros(obs["mask"].shape).masked_fill(~obs["mask"], -torch.inf)
            return logits, v, v

    model = InspectHistory()
    result = search_action(view, choices, model=model, shadow=history, observer=tracked,
                           budget=4, depth=2, top_k=2, preview_budget=0)
    assert result.refused_simulations == 0
    assert model.seen and all(v == 1 for v in model.seen)
    after = tracked.encode(seed="ROOT", preview_budget=0)
    for key in ("global", "entities", "candidates", "mask"):
        np.testing.assert_array_equal(packet[key], after[key])


def test_public_observer_cannot_access_true_hidden_draw_order():
    game = GameBuilder(seed="HIDDEN_ORIGINAL").select_blind().build()
    snap = game.to_dict()
    snap["areas"]["deck"].reverse()
    other = Game.from_dict(snap)
    assert game.state_hash() != other.state_hash()
    a, b = game.player_view(981), other.player_view(981)
    assert a == b
    packets = []
    for view in (a, b):
        tracked = observer(seed="SAME_OBSERVER_SEED")
        tracked.update(view)
        packets.append(tracked.encode(seed="SAME_CANDIDATE_SEED", preview_budget=16))
    for key in ("global", "entities", "candidates", "mask"):
        np.testing.assert_array_equal(packets[0][key], packets[1][key])
    assert packets[0]["choices"] == packets[1]["choices"]


def test_exact_search_value_tie_prefers_explicit_greedy_index():
    view = GameBuilder().select_blind().build().player_view(33)
    packet = public_env.encode_public(view, preview_budget=0)
    choices = [c for c in packet["choices"] if c["action_type"] in (19, 20)]
    assert len(choices) == 2
    result = search_action(view, choices, logits=np.array([2., 1.]), greedy_index=1,
                           budget=2, depth=1, top_k=2, preview_budget=0)
    assert result.values[0] == result.values[1]
    assert result.action_index == 1


def test_history_world_requires_its_public_observer():
    view = GameBuilder().select_blind().build().player_view(33)
    choices = public_env.encode_public(view, preview_budget=0)["choices"]
    world = Game.from_player_view(view, seed="HISTORY")
    with pytest.raises(ValueError, match="observer"):
        search_action(view, choices, shadow=world, budget=2)
