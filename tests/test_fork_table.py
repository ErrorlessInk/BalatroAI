"""The paper's table of fork comparisons (paper/scripts/fork_table.py)."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'paper' / 'scripts' / 'fork_table.py'


def module():
    spec = importlib.util.spec_from_file_location('fork_table', SCRIPT)
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def games(path, stages, wins=()):
    with open(path, 'w', encoding='utf-8') as handle:
        for i, stage in enumerate(stages):
            handle.write(json.dumps(dict(index_key=f'b_red/{i}', furthest_cleared=stage, won=i in wins)) + '\n')
    return str(path)


def test_a_pair_is_compared_game_by_game_and_a_missing_one_is_pending(tmp_path):
    control = games(tmp_path / 'control.jsonl', [10, 12, 14, 24], wins={3})
    arm = games(tmp_path / 'arm.jsonl', [11, 12, 16, 20])
    manifest = dict(forks=[dict(arm='x-a', control='ctrl-a', change='one thing', seed=1, parent='u0',
                                arm_rows=arm, control_rows=control),
                           dict(arm='y-a', control='ctrl-a', change='queued', seed=1, parent='u0',
                                arm_rows=str(tmp_path / 'absent.jsonl'), control_rows=control)])
    (tmp_path / 'forks.json').write_text(json.dumps(manifest), encoding='utf-8')
    table = module().main(['--manifest', str(tmp_path / 'forks.json'), '--markdown', str(tmp_path / 'out.md')])
    done, pending = table
    assert done['status'] == 'done' and pending['status'] == 'pending'
    assert done['control_stage'] == pytest.approx(15.) and done['arm_stage'] == pytest.approx(14.75)
    assert done['delta'] == pytest.approx(-.25)
    assert done['low'] <= done['delta'] <= done['high']
    assert (done['wins_arm'], done['wins_control'], done['gained'], done['lost']) == (0, 1, 0, 1)
    text = (tmp_path / 'out.md').read_text(encoding='utf-8')
    assert '| x-a | one thing |' in text and '-0.250' in text and '| y-a | queued |' in text and 'pending' in text


def test_the_tex_table_escapes_names_and_marks_pending_rows():
    done = dict(status='done', arm='b1-lam-a', control='b1-ctrl-a', change='gae_lambda 0.98 -> 0.995', seed=88101,
                parent='u224', control_stage=12.3, arm_stage=12.28, delta=-0.018, low=-0.196, high=0.155,
                wins_arm=10, wins_control=11, gained=3, lost=4)
    pending = dict(status='pending', arm='x_1', control='c&d', change='50% more', seed=1, parent='u0')
    text = module().tex([done, pending])
    assert r'gae\_lambda 0.98 $\to$ 0.995' in text
    assert '$-0.018$ & [$-0.196$, $+0.155$]' in text
    assert '10 / 11 & +3 / $-$4' in text
    assert r'x\_1' in text and r'c\&d' in text and r'50\% more' in text and 'no result' in text
    assert text.startswith(r'\begin{tabular}') and text.rstrip().endswith(r'\end{tabular}')


def test_every_tex_row_has_as_many_cells_as_the_column_spec():
    done = dict(status='done', arm='a', control='c', change='x', seed=1, parent='u0', control_stage=1., arm_stage=1.,
                delta=0., low=0., high=0., wins_arm=0, wins_control=0, gained=0, lost=0)
    pending = dict(done, status='pending')
    lines = module().tex([done, pending]).splitlines()
    columns = len(lines[0][len(r'\begin{tabular}{'):-1])
    body = [l for l in lines if l.endswith(r'\\')]
    assert len(body) == 3
    for line in body:
        cells = line.count(' & ') + 1
        span = 5 if r'\multicolumn{5}' in line else 6 if r'\multicolumn{6}' in line else 1
        assert cells - 1 + span == columns, line


def test_the_long_table_groups_rows_by_round_and_is_not_scaled():
    base = dict(status='done', control='c', change='x', seed=88101, control_stage=1., arm_stage=1.1, delta=0.1,
                low=-0.1, high=0.3, wins_arm=2, wins_control=1, gained=2, lost=1)
    rows = [dict(base, arm='a1', parent='u224', control_rows='runs/t/c/u288.episodes.jsonl'),
            dict(base, arm='a2', parent='u224', control_rows='runs/t/c/u288.episodes.jsonl'),
            dict(base, arm='b1', parent='u3840', control_rows='runs/t/c/u3904.episodes.jsonl')]
    text = module().longtable(rows)
    assert text.count(r'\begin{longtable}') == 1 and 'resizebox' not in text
    assert text.count('From update 224') == 1 and text.count('From update 3{,}840') == 1
    assert text.index('a2') < text.index('From update 3{,}840') < text.index('b1')
    assert r'\label{tab:forks}' in text


def test_the_manifest_holds_the_later_rounds_with_same_seed_controls():
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/forks.json').read_text(encoding='utf-8'))
    arms = {(f['arm'], f['control']) for f in manifest['forks']}
    for round_, control in (('c5-crit', 'c5-ctrl'), ('w1-cub', 'c5-ctrl'), ('d1-hard', 'c5-ctrl'),
                            ('lr1-lr25', 'lr1-ctrl'), ('dp1', 'lr1-ctrl'), ('rp1', 'lr1-ctrl'), ('w2-cub', 'lr1-ctrl')):
        for s in ('a', 'b'):
            assert (f'{round_}-{s}', f'{control}-{s}') in arms
    assert ('la0-a', 'lr1-ctrl-a') in arms and ('p5-lin-a', 'p5-ctrl-a') in arms


def test_a_round_split_across_the_manifest_gets_one_header():
    base = dict(status='done', control='c', change='x', seed=88101, control_stage=1., arm_stage=1.1, delta=0.1,
                low=-0.1, high=0.3, wins_arm=2, wins_control=1, gained=2, lost=1)
    rows = [dict(base, arm='a1', parent='u224', control_rows='runs/t/c/u288.episodes.jsonl'),
            dict(base, arm='b1', parent='u640', control_rows='runs/t/c/u704.episodes.jsonl'),
            dict(base, arm='a2', parent='u224', control_rows='runs/t/c/u288.episodes.jsonl')]
    text = module().longtable(rows)
    assert text.count('From update 224') == 1 and text.index('a2') < text.index('From update 640')
