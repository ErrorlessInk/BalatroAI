"""paper/scripts/surgery_table.py: sources are checked and the pooled pair keeps the two seeds' games apart."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('surgery_table', Path(__file__).resolve().parents[1] / 'paper/scripts/surgery_table.py')
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def test_a_missing_or_wrong_source_is_reported():
    data = {'rows': [{'update': 'u1', 'change': 'x', 'sources': ['no/such/file.md:3']},
                     {'update': 'u2', 'change': 'y', 'sources': []},
                     {'update': 'u3', 'change': 'z', 'sources': ['docs/TAKEOVER-2026-11-25.zh-CN.md:2173']}]}
    found = st.problems(data)
    assert len(found) == 2 and 'missing' in found[0] and 'no source' in found[1]


def test_the_normal_interval_pairs_by_game():
    ref = [{'index_key': k, 'furthest_cleared': v} for k, v in (('a', 10), ('b', 12), ('c', 14), ('d', 16))]
    other = [{'index_key': k, 'furthest_cleared': v} for k, v in (('a', 11), ('b', 13), ('c', 15), ('d', 19))]
    lo, hi = st.normal(ref, other)
    # differences 1, 1, 1, 3: mean 1.5, sd 1
    assert (lo + hi) / 2 == pytest.approx(1.5)
    assert hi - lo == pytest.approx(2 * 1.96 * 1 / 2)


def test_the_real_table_passes():
    assert st.main() == 0


def test_the_tex_table_fits_the_text_width():
    # 1-inch margins on letter paper leave 16.5 cm. Fixed columns at footnotesize: update about 0.9 cm, a date
    # without its year about 1.9 cm; ten column gaps of 4pt (0.14 cm each).
    import re
    data = {'rows': [dict(line='teacher', update='u607', when='2026-11-26 19:40', change='c', how='h', check='k')]}
    text = st.tex(data)
    assert r'\setlength{\tabcolsep}{4pt}' in text
    spec = re.search(r'\\begin\{tabular\}\{([^\n]*)\}\n', text).group(1)
    paragraphs = sum(float(w) for w in re.findall(r'p\{([0-9.]+)cm\}', spec))
    assert 0.9 + 1.9 + paragraphs + 10 * 0.14 <= 16.0
    row = [l for l in text.splitlines() if l.startswith('u607')][0]
    assert row.split(' & ')[1] == '11-26 19:40'


def test_the_pooled_money_pair_is_also_counted_by_game():
    import json
    m = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/surgery_money.json').read_text(encoding='utf-8'))['pooled']
    g = m['by_game']
    assert g['games'] == 2400 and g['pairs'] == 4800
    assert g['blinds']['low'] < m['delta'] < g['blinds']['high']
    assert abs(g['blinds']['mean'] - m['delta']) < 1e-9
