"""paper/scripts/control_curve.py: the four runs of the step-size control (two per step), point by point."""
import math
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('control_curve', Path(__file__).resolve().parents[1] / 'paper/scripts/control_curve.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_points_keep_only_the_updates_inside_the_window(tmp_path):
    for u in (2376, 2408, 2984, 3016):
        (tmp_path / f'u{u}.episodes.jsonl').write_text('', encoding='utf-8')
    (tmp_path / 'track.json').write_text('{}', encoding='utf-8')
    assert sorted(cc.points(tmp_path, 2408, 2984)) == [2408, 2984]


def test_differences_pair_the_games_at_updates_every_run_scored():
    old = {2408: {'a': (0., 10.), 'b': (1., 20.)}, 2440: {'a': (0., 10.), 'b': (0., 10.)}}
    small = {2408: {'a': (1., 12.), 'b': (1., 20.)}, 2424: {'a': (1., 24.), 'b': (1., 24.)}}
    d = cc.differences([old], [small])
    assert [x['update'] for x in d] == [2408]
    assert d[0]['games'] == 2
    assert abs(d[0]['win'] - 0.5) < 1e-12 and abs(d[0]['blinds'] - 1.0) < 1e-12


def test_differences_average_the_two_runs_of_a_step_game_by_game():
    olds = [{2408: {'a': (0., 10.), 'b': (0., 10.)}}, {2408: {'a': (1., 14.), 'b': (0., 10.)}}]
    smalls = [{2408: {'a': (1., 14.), 'b': (0., 10.)}}, {2408: {'a': (1., 16.), 'b': (1., 12.)}}]
    d = cc.differences(olds, smalls)
    # game a: old mean (0.5, 12), small mean (1, 15); game b: old (0, 10), small (0.5, 11)
    assert abs(d[0]['win'] - 0.5) < 1e-12 and abs(d[0]['blinds'] - 2.0) < 1e-12


def test_run_spread_treats_the_four_runs_as_four_observations_with_two_degrees_of_freedom():
    r = cc.run_spread(d=1.0, small_gap=0.3, old_gap=-0.4)
    assert abs(r['s'] - 0.25) < 1e-12                       # sqrt((0.3^2 + 0.4^2) / 4)
    assert abs(r['half_width_95'] - 4.303 * 0.25) < 1e-12   # t(0.975, 2 degrees of freedom)
    assert abs(r['low'] - (1.0 - 4.303 * 0.25)) < 1e-12 and abs(r['high'] - (1.0 + 4.303 * 0.25)) < 1e-12


def test_interval_with_an_outside_training_spread_adds_the_paired_luck_of_the_difference():
    r = cc.with_training_spread(d=1.0, luck_half_width=0.392, training_sd=0.3)
    se = math.sqrt(0.3 ** 2 + 0.2 ** 2)          # two runs a side: (1/2 + 1/2) x sd^2, plus the luck of d
    assert math.isclose(r['se'], se) and math.isclose(r['half_width_95'], 1.96 * se)
    assert math.isclose(r['low'], 1.0 - 1.96 * se) and math.isclose(r['high'], 1.0 + 1.96 * se)


def test_verdict_difference_carries_both_training_spread_estimates():
    import json
    table = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/control_curve.json').read_text(encoding='utf-8'))
    noise = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/noise.json').read_text(encoding='utf-8'))
    g = table['groups']['small minus old, verdict']
    outside = g['with the training spread of noise.json']
    assert [o['what'] for o in outside] == [e['what'] for e in noise['training']]
    for o, e in zip(outside, noise['training']):
        assert math.isclose(o['win']['training_sd'], e['win']['training_sd'])
        assert o['win']['low'] < g['win'] < o['win']['high']


def test_seed_paired_check_uses_the_two_same_seed_differences_with_one_degree_of_freedom():
    r = cc.seed_paired(0.008444, 0.014028)
    assert math.isclose(r['mean'], 0.011236)
    se = abs(0.008444 - 0.014028) / 2                       # sd of two values / sqrt(2)
    assert math.isclose(r['half_width_95'], 12.706 * se, rel_tol=1e-4)
    assert round(100 * r['low'], 2) == -2.42 and round(100 * r['high'], 2) == 4.67


def test_verdict_difference_carries_the_seed_paired_check():
    import json
    g = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/control_curve.json').read_text(encoding='utf-8'))
    v = g['groups']['small minus old, verdict']['paired by training seed (post hoc)']
    assert v['seeds'] == [20261201, 20261213]
    assert v['win']['low'] < 0 < v['win']['mean']
