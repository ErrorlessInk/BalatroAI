"""paper/scripts/setting_table.py: win rates, where games end, and the sampled win rate over a window of updates."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('setting_table', Path(__file__).resolve().parents[1] / 'paper/scripts/setting_table.py')
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

ROWS = [{'won': True, 'ante': 8, 'furthest_cleared': 24}, {'won': False, 'ante': 2, 'furthest_cleared': 4},
        {'won': False, 'ante': 2, 'furthest_cleared': 5}, {'won': False, 'ante': 5, 'furthest_cleared': 13}]


def test_rate_and_ends():
    r = st.rate(ROWS)
    assert r['games'] == 4 and r['win'] == 0.25 and r['blinds'] == 11.5
    e = st.ends(ROWS)
    assert e['2'] == 0.5 and e['5'] == 0.25 and e['8'] == 0 and e['won'] == 0.25


def test_window_takes_the_difference_of_cumulative_counts(tmp_path):
    lines = [{'update': 10, 'train': {'episodes': 100, 'wins': 10, 'by_deck': {'b_red': {'episodes': 100, 'wins': 10}}}},
             {'update': 11, 'train': {'episodes': 150, 'wins': 12, 'by_deck': {'b_red': {'episodes': 150, 'wins': 12}}}},
             {'update': 12, 'train': {'episodes': 300, 'wins': 40, 'by_deck': {'b_red': {'episodes': 300, 'wins': 40}}}}]
    path = tmp_path / 'metrics.jsonl'
    path.write_text(''.join(json.dumps(l) + '\n' for l in lines))
    w = st.window(path, 10, 12)
    assert w['episodes'] == 200 and w['win'] == 0.15 and w['by_deck']['b_red'] == 0.15
