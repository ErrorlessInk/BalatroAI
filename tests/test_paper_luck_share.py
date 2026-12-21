"""paper/scripts/luck_share.py: the share of the variance of an outcome that belongs to the game, among models
that played the same games (a games x models analysis with the model means removed)."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('luck_share', ROOT / 'paper/scripts/luck_share.py')
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)


def test_models_that_play_every_game_alike_give_a_share_of_one():
    game = np.random.default_rng(1).normal(size=500)
    y = np.column_stack([game + 3.0, game - 1.0, game])  # different model means, same game effect
    assert abs(ls.game_share(y) - 1.0) < 1e-12


def test_no_game_effect_gives_a_share_near_zero():
    y = np.random.default_rng(2).normal(size=(20000, 4))
    assert abs(ls.game_share(y)) < 0.02


def test_equal_game_and_model_noise_gives_a_share_near_one_half():
    rng = np.random.default_rng(3)
    y = rng.normal(size=(20000, 1)) + rng.normal(size=(20000, 4))
    assert abs(ls.game_share(y) - 0.5) < 0.02


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(2000, 1)) + rng.normal(size=(2000, 3))
    lo, hi = ls.bootstrap(y, reps=200, seed=5)
    assert lo < ls.game_share(y) < hi


def test_data_file_reproduces_the_published_shares_and_adds_the_final_stage():
    table = json.loads((ROOT / 'paper/data/luck_share.json').read_text(encoding='utf-8'))
    early, late = table['stages']
    assert early['models'] == 8 and early['games'] == 2400
    assert round(early['win']['share'], 2) == 0.40 and round(early['blinds']['share'], 2) == 0.59
    assert late['models'] == 4 and late['games'] == 9000
    for stage in (early, late):
        for metric in ('win', 'blinds'):
            m = stage[metric]
            assert m['low'] < m['share'] < m['high']
