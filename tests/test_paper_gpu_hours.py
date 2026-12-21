"""paper/scripts/gpu_hours.py: training time of the final model's lineage and of the paper's controlled
experiments, from the per-update training logs, with the record's dates where no log survives."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('gpu_hours', ROOT / 'paper/scripts/gpu_hours.py')
gh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gh)


def rec(update, t, gpu='A'):
    return {'update': update, 'timestamp': t, 'gpu': gpu, 'train': {}}


def test_measured_time_sums_consecutive_updates_and_skips_pauses():
    records = [rec(10, 0), rec(11, 60), rec(12, 120), rec(13, 120 + 7200), rec(14, 120 + 7260, 'B')]
    hours = gh.measured(records, 10, 14)
    assert abs(hours['A'] * 3600 - 120) < 1e-9          # 10->11, 11->12; 12->13 is a pause
    assert abs(hours['B'] * 3600 - 60) < 1e-9           # an update is charged to the GPU that ran it
    assert gh.measured(records, 11, 12) == {'A': 60 / 3600}


def test_dated_time_reads_the_record_dates():
    assert abs(gh.dated('2026-11-28 06:19', '2026-11-29 02:00') - (19 + 41 / 60)) < 1e-9


def test_every_dated_segment_matches_the_lineage_dates():
    segments = {s['id']: s for s in json.loads((ROOT / 'paper/data/lineage.json').read_text(encoding='utf-8'))['segments']}
    for sid, (start, end, _) in gh.DATED.items():
        text = segments[sid]['dates']
        for stamp in (start, end):
            day, clock = stamp.split()
            assert clock in text, (sid, clock)


def test_data_file_has_the_lineage_and_the_experiments():
    table = json.loads((ROOT / 'paper/data/gpu_hours.json').read_text(encoding='utf-8'))
    assert {'lineage', 'experiments'} <= set(table)
    assert table['lineage']['measured_hours'] > 0 and table['lineage']['dated_hours'] > 0
    covered = sorted(u for part in table['lineage']['parts'] for u in range(part['first'], part['last']))
    assert covered == sorted(list(range(0, 6336)) + list(range(0, 3496)))    # teacher updates and student updates
