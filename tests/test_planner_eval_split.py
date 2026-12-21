"""The search evaluation's identities: validation by default; the sealed test split only when it is
named and unsealed in the same call. No game is played here."""
import json

import pytest

from balatro_ai.evaluation_utils import public_seed_for, seed_for
from balatro_ai.experiments import planner_eval


def test_identities_are_validation_seeds_unless_the_test_split_is_named():
    games = planner_eval.identities(2, 60000, ['b_red', 'b_blue'])
    assert [g['index_key'] for g in games] == ['b_red/60000', 'b_blue/60000', 'b_red/60001', 'b_blue/60001']
    assert all(g['split'] == 'validation' and g['stake'] == 8
               and g['seed'] == seed_for('validation', g['deck'], 8, g['index'])
               and g['public_seed'] == public_seed_for('validation', g['deck'], 8, g['index']) for g in games)
    test = planner_eval.identities(2, 70000, ['b_red', 'b_blue'], split='test')
    assert [g['index_key'] for g in test] == ['b_red/70000', 'b_blue/70000', 'b_red/70001', 'b_blue/70001']
    assert all(g['split'] == 'test' and g['stake'] == 8 and g['seed'].startswith('EVAL_TEST_')
               and g['seed'] == seed_for('test', g['deck'], 8, g['index'])
               and g['public_seed'] == public_seed_for('test', g['deck'], 8, g['index']) for g in test)
    # A test game is no validation game, even at the same number.
    assert seed_for('test', 'b_red', 8, 70000) != seed_for('validation', 'b_red', 8, 70000)
    assert public_seed_for('test', 'b_red', 8, 70000) != public_seed_for('validation', 'b_red', 8, 70000)


def test_the_test_split_needs_its_name_and_the_unsealing_switch():
    check = planner_eval.check_split
    assert check('validation', False, 60000, 600) is None
    assert check('validation', False, 69400, 600) is None
    assert 'sealed' in check('validation', False, 70000, 600)          # test numbers without naming the split
    assert 'sealed' in check('validation', False, 69500, 600)          # a run over the border
    assert 'sealed' in check('validation', True, 70000, 600)           # the switch alone does not open it
    assert check('validation', False, 59999, 1) is not None
    assert '--unseal-test-split' in check('test', False, 70000, 600)   # the name alone does not open it
    assert check('test', True, 70000, 600) is None
    assert check('test', True, 60000, 600) is not None                 # test games are numbered from 70000
    assert check('test', True, 69999, 2) is not None
    assert check('validation', True, 60000, 600) is not None           # the switch is for the test split only


def run(tmp_path, monkeypatch, *extra):
    """``main`` with the network and the games replaced: returns the games it asked to be played."""
    from balatro_ai.planning import numpy_policy

    asked = []

    class Dummy:
        config, rows = {}, 0

    def play(policy, config, games, *, threads, planner=None):
        asked.extend(games)
        return [dict(g, won=False, furthest_cleared=3, reason='loss', decisions=10) for g in games], 1.

    monkeypatch.setattr(numpy_policy.NumpyPolicy, 'load', classmethod(lambda cls, path, chunk=96: Dummy()))
    monkeypatch.setattr(planner_eval, 'play', play)
    code = planner_eval.main(['--weights', 'unused.npz', '--out', str(tmp_path / 'out'), '--decks', 'b_red', 'b_plasma',
                              '--games-per-deck', '2', '--chunk', '2', '--greedy-only', '--min-free-gb', '0', *extra])
    return code, asked


def test_the_program_refuses_test_numbers_until_both_are_given(tmp_path, monkeypatch):
    for extra in (['--index-start', '70000'],
                  ['--index-start', '70000', '--split', 'test'],
                  ['--index-start', '70000', '--unseal-test-split'],
                  ['--index-start', '69999'],
                  ['--index-start', '60000', '--split', 'test', '--unseal-test-split']):
        with pytest.raises(SystemExit):
            run(tmp_path, monkeypatch, *extra)
    assert not (tmp_path / 'out').exists()             # refused before anything was written


def test_with_both_given_the_games_are_the_test_games(tmp_path, monkeypatch):
    code, asked = run(tmp_path, monkeypatch, '--index-start', '70000', '--split', 'test', '--unseal-test-split')
    assert code == 0 and len(asked) == 4
    assert {g['index_key'] for g in asked} == {'b_red/70000', 'b_red/70001', 'b_plasma/70000', 'b_plasma/70001'}
    assert all(g['seed'] == seed_for('test', g['deck'], 8, g['index']) for g in asked)
    assert all(g['public_seed'] == public_seed_for('test', g['deck'], 8, g['index']) for g in asked)
    rows = [json.loads(line) for line in (tmp_path / 'out' / 'greedy.70000-2.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 4 and all(r['split'] == 'test' for r in rows)
    assert json.loads((tmp_path / 'out' / 'summary.json').read_text(encoding='utf-8'))['split'] == 'test'


def test_validation_games_are_what_they_were(tmp_path, monkeypatch):
    code, asked = run(tmp_path, monkeypatch, '--index-start', '60000')
    assert code == 0 and all(g['seed'] == seed_for('validation', g['deck'], 8, g['index']) for g in asked)
    assert json.loads((tmp_path / 'out' / 'summary.json').read_text(encoding='utf-8'))['split'] == 'validation'


def test_a_stored_validation_scoring_cannot_stand_in_for_the_test_greedy_arm(tmp_path, monkeypatch):
    stored = tmp_path / 'stored.jsonl'
    stored.write_text('', encoding='utf-8')
    for option in ('--greedy-rows', '--compare-rows'):
        with pytest.raises(SystemExit):
            run(tmp_path, monkeypatch, '--index-start', '70000', '--split', 'test', '--unseal-test-split', option, str(stored))
