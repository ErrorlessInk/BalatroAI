"""paper/scripts/deck_table.py: per-deck comparison of greedy and plug-in rows, checked against the summary."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('deck_table', Path(__file__).resolve().parents[1] / 'paper/scripts/deck_table.py')
deck_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deck_table)


def row(key, deck, won, cleared):
    return {'index_key': key, 'deck': deck, 'won': won, 'furthest_cleared': cleared}


GREEDY = {'r1': row('r1', 'b_red', False, 10), 'r2': row('r2', 'b_red', True, 24),
          'b1': row('b1', 'b_blue', False, 6), 'b2': row('b2', 'b_blue', False, 8)}
PLUGIN = {'r1': row('r1', 'b_red', True, 24), 'r2': row('r2', 'b_red', True, 24),
          'b1': row('b1', 'b_blue', False, 7), 'b2': row('b2', 'b_blue', True, 24)}


def test_compare_counts_wins_blinds_and_paired_changes_per_deck_and_in_total():
    table = deck_table.compare(GREEDY, PLUGIN, decks=['b_red', 'b_blue'])
    red, blue, total = table
    assert (red['games'], red['greedy_wins'], red['plugin_wins'], red['gained'], red['lost']) == (2, 1, 2, 1, 0)
    assert blue['greedy_blinds'] == 7.0 and blue['plugin_blinds'] == 15.5
    assert total['deck'] == 'all' and (total['greedy_wins'], total['plugin_wins']) == (1, 3)


def test_compare_refuses_arms_over_different_games():
    with pytest.raises(ValueError):
        deck_table.compare(GREEDY, {k: v for k, v in PLUGIN.items() if k != 'b2'}, decks=['b_red', 'b_blue'])


def test_check_stops_when_the_table_disagrees_with_the_summary():
    table = deck_table.compare(GREEDY, PLUGIN, decks=['b_red', 'b_blue'])
    good = {'full_vs_greedy': {'pairs': 4, 'reference_win': 0.25, 'other_win': 0.75, 'wins_gained': 2, 'wins_lost': 0},
            'by_deck': {'b_red': [2, 1, 2], 'b_blue': [2, 0, 1]}}
    deck_table.check(table, good)
    bad = {**good, 'by_deck': {'b_red': [2, 1, 2], 'b_blue': [2, 0, 2]}}
    with pytest.raises(ValueError):
        deck_table.check(table, bad)
