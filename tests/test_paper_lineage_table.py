"""paper/scripts/lineage_table.py: the table of the 35 segments of the final model's lineage (Appendix C)."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('lineage_table', ROOT / 'paper/scripts/lineage_table.py')
lt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lt)
SEGMENTS = json.loads((ROOT / 'paper/data/lineage.json').read_text(encoding='utf-8'))['segments']
INTERNAL = ('5090', 'laptop', 'Google', 'VM', 'owner', 'native-', 'runs/', '.pt', 'remote', 'Fable', 'session')


def test_numbers_and_rates_are_typeset():
    assert lt.tex('8,192 x 128 (2,048 x 128 for u2259 to u2261)') == \
        '8{,}192 $\\times$ 128 (2{,}048 $\\times$ 128 for updates 2{,}259 to 2{,}261)'
    assert lt.tex('KL-steered; 1.77e-5 to 2.59e-5') == 'KL-steered; $1.77 \\times 10^{-5}$ to $2.59 \\times 10^{-5}$'
    assert lt.tex('3e-4, 50% of it') == '$3 \\times 10^{-4}$, 50\\% of it'


def test_batch_is_written_compactly():
    assert lt.batch('8,192 games x 32 steps = 262,144 decisions per update; 2 epochs') == '8,192 x 32; 2 passes'
    assert lt.batch('4,096 games x 128 steps = 524,288 decisions per update; 1 epoch') == '4,096 x 128'
    assert lt.batch('3,072 x 128 (2,560 x 128 from u228); 1 epoch') == '3,072 x 128 (2,560 x 128 from u228)'


def test_long_cells_are_set_ragged_right():
    row = lt.rows(SEGMENTS)[0]
    assert row.count('\\raggedright ') == 3 and row.endswith('\\tabularnewline')


def test_table_has_one_row_per_segment_in_order():
    rows = lt.rows(SEGMENTS)
    assert len(rows) == 35
    assert [r.split(' & ')[0] for r in rows] == [s['id'] for s in SEGMENTS]


def test_table_carries_no_internal_names():
    text = lt.table(SEGMENTS)
    for word in INTERNAL:
        assert word not in text, word


def test_committed_table_is_current():
    assert (ROOT / 'paper/data/lineage_table.tex').read_text(encoding='utf-8') == lt.table(SEGMENTS)
