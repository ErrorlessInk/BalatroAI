from copy import deepcopy

from jackdaw.core import GameBuilder


def test_external_search_view_removes_private_copy_bits_without_mutating_source():
    from balatro_ai.env import sanitize_public_view
    from balatro_ai.search import search_action
    from balatro_ai.env import encode_public
    game = GameBuilder(seed='EXTERNAL_PUBLIC_BOUNDARY').select_blind().build()
    view = game.player_view(123)
    view['hand'][0]['ability']['played_this_ante'] = True
    before = deepcopy(view)
    clean = sanitize_public_view(view)
    assert view == before
    assert 'played_this_ante' not in clean['hand'][0]['ability']
    assert clean['hand'][0]['rank'] == view['hand'][0]['rank']
    other = deepcopy(view)
    other['hand'][0]['ability']['played_this_ante'] = False
    assert sanitize_public_view(other) == clean
    choices = encode_public(clean, candidates=32, preview_budget=4)['choices']
    a = search_action(view, choices, budget=4, depth=1, top_k=4, seed=19)
    b = search_action(other, choices, budget=4, depth=1, top_k=4, seed=19)
    assert a.values == b.values and a.action_index == b.action_index


def test_search_sampler_identity_is_independent_of_requested_index_range(tmp_path, monkeypatch):
    from argparse import Namespace
    from balatro_ai.evaluate import evaluate
    import balatro_ai.search as search
    actual = search.search_action
    calls = []
    def record(view, choices, **kwargs):
        calls.append(kwargs['seed'])
        return actual(view, choices, **kwargs)
    monkeypatch.setattr(search, 'search_action', record)
    common = dict(device='cpu', checkpoint=None, search_budget=1, search_depth=1,
                  all_decks=False, decks=['b_red'], stakes=[1], num_envs=2, threads=1, split='test')
    evaluate(Namespace(**common, run=str(tmp_path/'batch'), index_start=20, episodes=2))
    # Initial tactical step is visited by both lanes; second call belongs to absolute index21.
    batch_second_seed = calls[1]
    calls.clear()
    evaluate(Namespace(**common, run=str(tmp_path/'single'), index_start=21, episodes=1))
    assert calls[0] == batch_second_seed
