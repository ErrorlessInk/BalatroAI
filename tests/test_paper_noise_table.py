"""paper/scripts/noise_table.py: one point's luck, paired changes, and the spread of a line's points."""
import importlib.util
import math
from pathlib import Path

spec = importlib.util.spec_from_file_location('noise_table', Path(__file__).resolve().parents[1] / 'paper/scripts/noise_table.py')
nt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nt)

A = {'g1': (1., 24.), 'g2': (0., 10.), 'g3': (0., 8.), 'g4': (1., 24.)}
B = {'g1': (1., 24.), 'g2': (1., 24.), 'g3': (0., 9.), 'g4': (0., 12.)}
C = {'g1': (1., 24.), 'g2': (1., 24.), 'g3': (1., 24.), 'g4': (0., 12.)}


def test_one_point_gives_its_mean_and_the_half_width_of_its_games():
    r = nt.one(A)
    assert r['games'] == 4 and r['win'] == 0.5 and r['blinds'] == 16.5
    assert math.isclose(r['win_half_width'], 1.96 * math.sqrt(1 / 3) / 2)


def test_paired_change_is_second_minus_first_over_shared_games():
    r = nt.paired(A, {**B, 'other': (1., 24.)})
    assert r['games'] == 4 and r['win'] == 0. and math.isclose(r['blinds'], (14 + 1 - 12) / 4)


def test_spread_reports_the_sd_over_points_and_the_mean_neighbour_change():
    r = nt.spread([A, B, C])
    assert r['points'] == 3
    assert math.isclose(r['win_sd'], math.sqrt(((0.5 - 7 / 12) ** 2 * 2 + (0.75 - 7 / 12) ** 2) / 2))
    assert math.isclose(r['neighbour_win_abs'], (0. + 0.25) / 2)


def test_training_spread_matches_the_fork_verdict_tool_on_random_runs():
    import random
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from balatro_ai.experiments.fork_verdict import training_noise
    import numpy as np
    rng = random.Random(7)
    games = [f'g{i}' for i in range(50)]
    groups = [[{g: (float(rng.random() < 0.2 + 0.05 * k), float(rng.randint(0, 24))) for g in games}
               for k in range(2)] for _ in range(3)]
    mine = nt.training_spread(groups)
    runs = {f'{i}{k}': dict(wins=np.array([run[g][0] for g in games]), stage=np.array([run[g][1] for g in games]))
            for i, group in enumerate(groups) for k, run in enumerate(group)}
    tool = training_noise(runs, [[f'{i}{k}' for k in range(2)] for i in range(3)])
    for metric, name in (('wins', 'win'), ('stage', 'blinds')):
        assert mine[name]['df'] == tool[metric]['df'] == 3
        assert math.isclose(mine[name]['training_sd'], tool[metric]['training_sd'], abs_tol=1e-12)
        assert math.isclose(mine[name]['scoring_sd'], tool[metric]['scoring_sd'], abs_tol=1e-12)


def test_detectable_change_is_2_8_standard_errors_with_two_seeds_a_side():
    groups = [[A, B], [B, C]]
    r = nt.training_spread(groups)
    for name in ('win', 'blinds'):
        t, s = r[name]['training_sd'], r[name]['scoring_sd']
        assert math.isclose(r[name]['detectable'], 2.8 * math.sqrt(t * t + s * s))
        assert math.isclose(r[name]['detectable_training_only'], 2.8 * t)


def test_noise_json_holds_both_within_recipe_estimates():
    import json
    table = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/noise.json').read_text(encoding='utf-8'))
    estimates = {e['what']: e for e in table['training']}
    six = estimates['six same-recipe pairs forked from the save of update 3,840, scored at u3904']
    three = estimates['the three pairs of the step-size round (lr1) alone']
    assert six['win']['df'] == 6 and three['win']['df'] == 3 and six['games'] == three['games'] == 2400
    assert len(six['groups']) == 6 and all(len(g) == 2 for g in six['groups'])
