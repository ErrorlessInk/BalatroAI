"""paper/scripts/general_curve.py: groups of points averaged per game, then paired."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('general_curve', Path(__file__).resolve().parents[1] / 'paper/scripts/general_curve.py')
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)


def test_groups_average_per_game_and_compare_pairs_the_games():
    p1 = {'b_red/1': (0., 10.), 'b_red/2': (1., 24.)}
    p2 = {'b_red/1': (1., 12.), 'b_red/2': (1., 24.)}
    p3 = {'b_red/1': (1., 14.), 'b_red/2': (0., 20.)}
    first = gc.group([p1, p2])
    assert first == {'b_red/1': (0.5, 11.), 'b_red/2': (1., 24.)}
    c = gc.compare(first, gc.group([p3]))
    assert c['games'] == 2
    assert abs(c['win'] + 0.25) < 1e-12 and abs(c['blinds'] + 0.5) < 1e-12


def test_a_game_missing_from_one_point_is_left_out_of_the_group():
    p1 = {'a': (1., 1.), 'b': (0., 0.)}
    p2 = {'a': (1., 1.)}
    assert set(gc.group([p1, p2])) == {'a'}
