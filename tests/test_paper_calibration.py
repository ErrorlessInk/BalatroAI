"""paper/scripts/calibration_figure.py: one reading per game and ante, the refit, and the reliability bins."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('calibration_figure', Path(__file__).resolve().parents[1] / 'paper/scripts/calibration_figure.py')
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def test_each_game_gives_its_first_reading_of_each_ante_from_one_to_eight():
    game = np.array([0, 0, 0, 1, 0, 1, 0])
    ante = np.array([0, 1, 1, 1, 2, 2, 9])
    logit = np.array([5., 1., 2., 3., 4., 6., 7.])
    assert cal.ante_starts(game, ante, logit) == {(0, 1): 1., (1, 1): 3., (0, 2): 4., (1, 2): 6.}


def test_the_refit_recovers_a_known_scale_and_shift():
    rng = np.random.default_rng(0)
    logit = rng.normal(0, 2, 200_000)
    won = (rng.random(logit.size) < 1 / (1 + np.exp(-(0.5 * logit + 1.0)))).astype(float)
    a, b = cal.fit_refit(logit, won)
    assert abs(a - 0.5) < 0.02 and abs(b - 1.0) < 0.02


def test_reliability_bins_count_predictions_and_outcomes():
    p = np.array([0.05, 0.05, 0.95, 0.95, 1.0])
    won = np.array([0., 1., 1., 1., 0.])
    bins = cal.reliability(p, won)
    assert [(b['n'], b['happens']) for b in bins] == [(2, 0.5), (3, 2 / 3)]
    assert all(b['low'] <= b['happens'] <= b['high'] for b in bins)
