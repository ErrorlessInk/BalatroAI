"""paper/scripts/control_training.py: what the four lines of the step-size control did in training (live
weights, sampled actions) over the updates that lead to the verdict points."""
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('control_training', ROOT / 'paper/scripts/control_training.py')
ct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ct)


def record(update, episodes, wins, kl, entropy, steps=512):
    return {'update': update, 'train': {'episodes': episodes, 'wins': wins},
            'ppo': {'kl': kl, 'entropy': entropy, 'clip_fraction': 0.05, 'updates': steps}}


def test_window_counts_the_games_of_the_updates_after_first_up_to_last():
    records = [record(10, 1000, 100, 0.9, 9.), record(11, 1100, 130, 0.002, 1.2),
               record(12, 1300, 150, 0.004, 1.0), record(13, 1400, 170, 0.9, 9.)]
    w = ct.window(records, 10, 12)
    assert w['updates'] == 2 and w['episodes'] == 300 and w['wins'] == 50
    assert math.isclose(w['win_rate'], 50 / 300)
    assert math.isclose(w['kl'], 0.003) and math.isclose(w['entropy'], 1.1)
    assert w['optimiser_steps_per_update'] == 512


def test_window_refuses_a_gap_in_the_updates():
    records = [record(10, 1000, 100, 0., 1.), record(12, 1300, 150, 0., 1.)]
    try:
        ct.window(records, 10, 12)
    except ValueError:
        return
    raise AssertionError('a missing update must not pass silently')


def test_data_file_holds_the_four_lines_over_the_same_window():
    table = json.loads((ROOT / 'paper/data/control_training.json').read_text(encoding='utf-8'))
    lines = {line['line']: line for line in table['lines']}
    assert set(lines) == {'small step, first run', 'small step, second run', 'old step, first run', 'old step, second run'}
    assert {(line['first'], line['last']) for line in lines.values()} == {(2728, 2984)}
    assert all(line['updates'] == 256 and line['optimiser_steps_per_update'] == 512 for line in lines.values())
