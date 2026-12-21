"""paper/scripts/pooled_seeds.py: two-seed comparisons on the same games, pooled as pairs and by game."""
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pooled_seeds', ROOT / 'paper/scripts/pooled_seeds.py')
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def rows(values):
    return [{'index_key': f'b_red/{i}', 'furthest_cleared': v, 'won': v == 24} for i, v in enumerate(values)]


def test_by_game_has_the_same_mean_and_counts_each_game_once():
    seed_a = (rows([10, 12, 14, 16]), rows([11, 12, 15, 16]))      # arm, control per seed
    seed_b = (rows([10, 13, 14, 18]), rows([10, 12, 14, 16]))
    out = ps.compare([seed_a, seed_b])
    assert out['games'] == 4 and out['pairs'] == 8
    assert math.isclose(out['blinds']['pairs']['mean'], out['blinds']['by_game']['mean'])
    assert math.isclose(out['blinds']['by_game']['mean'], (-1 + 0 - 1 + 0 + 0 + 1 + 0 + 2) / 8)


def test_seeds_that_agree_game_by_game_widen_the_interval_by_root_two():
    diffs = [3, -1, 2, 0, 1, -2, 4, 0, 1, -1]
    arm = rows([10 + d for d in diffs])
    control = rows([10] * len(diffs))
    out = ps.compare([(arm, control), (arm, control)])
    pairs, by_game = out['blinds']['pairs'], out['blinds']['by_game']
    n = len(diffs)
    # the same differences twice: the pair interval counts 2n values, the game interval n
    assert math.isclose(by_game['half_width'] / pairs['half_width'],
                        math.sqrt(2) * math.sqrt((2 * n - 1) / (n - 1) / 2), rel_tol=1e-9)


def test_games_missing_from_one_file_are_refused():
    a = (rows([10, 12]), rows([10, 12, 14]))
    try:
        ps.compare([a, a])
    except ValueError:
        return
    raise AssertionError('mismatched games were accepted')


def test_the_data_file_holds_every_pooled_row_with_both_estimates():
    data = json.loads((ROOT / 'paper/data/pooled_seeds.json').read_text(encoding='utf-8'))
    assert {r['row'] for r in data['rows']} == {27, 28, 29, 39, 40, 43, 44, 45}
    for r in data['rows']:
        assert r['pairs'] == 2 * r['games']
        for k in ('blinds', 'win'):
            assert r[k]['by_game']['half_width'] > 0 and r[k]['pairs']['half_width'] > 0
