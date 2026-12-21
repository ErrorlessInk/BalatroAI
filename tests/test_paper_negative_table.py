"""paper/scripts/negative_table.py: the appendix longtable of changes that were not kept."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('negative_table', Path(__file__).resolve().parents[1] / 'paper/scripts/negative_table.py')
nt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nt)


def test_escape_handles_latex_specials_and_plus_minus():
    assert nt.escape('gae_lambda 0.98 -> 0.995, 50% & #2, +0.2 +- 0.1, {x} ~ ^ $') == (
        r'gae\_lambda 0.98 $\to$ 0.995, 50\% \& \#2, +0.2 $\pm$ 0.1, \{x\} \textasciitilde{} \textasciicircum{} \$')


def test_sources_are_shortened():
    assert nt.short(['docs/TAKEOVER-2026-11-25.zh-CN.md:2173', 'paper/data/forks.json: m1-money-a',
                     'docs/TAKEOVER-2026-11-25.zh-CN.md:552-557']) == r'R2173, F m1-money-a, R552--557'


def test_one_row_per_change_with_four_cells():
    rows = [dict(change='a_b', when='11-26', measure='blinds', result='+0.1 +- 0.2', verdict='flat',
                 sources=['docs/TAKEOVER-2026-11-25.zh-CN.md:10']),
            dict(change='c', when='12-01', measure='m', result='r', verdict='v', sources=[])]
    text = nt.tex(rows)
    body = [l for l in text.splitlines() if l.startswith(('1 &', '2 &'))]
    assert len(body) == 2
    assert all(l.count(' & ') == 4 and l.endswith(r'\\') for l in body)
    assert r'a\_b' in body[0] and r'$\pm$' in body[0] and 'R10' in body[0]
    assert r'\begin{longtable}' in text and r'\end{longtable}' in text and r'\endhead' in text


def test_fixed_columns_fit_the_text_width_with_room_for_a_two_digit_row_number():
    import re
    spec = re.search(r'\\begin\{longtable\}\{([^}]*(?:\}[^}]*)*?)\}\n', nt.tex([])).group(1)
    cm = sum(float(w) for w in re.findall(r'p\{([\d.]+)cm\}', spec))
    columns = len(re.findall(r'[lrcp]', re.sub(r'\{[^}]*\}', '', spec)))   # letters outside the braces
    text_width = 6.5 * 72.27                     # 1 in margins on letter paper, in TeX points
    number = 2 * 4.0                             # two digits at footnotesize, about 4 pt each
    assert cm * 72.27 / 2.54 + columns * 2 * 3 + number <= text_width - 2


def test_the_printed_table_uses_the_paper_names_not_internal_codes():
    import json
    rows = json.loads((Path(__file__).resolve().parents[1] / 'paper/data/negative.json').read_text(encoding='utf-8'))['rows']
    text = nt.tex(rows)
    for code in ('fork\\_verdict', 'survival search', 'component C', 'L1:', 'Q2 (', 'b2-dagger'):
        assert code not in text, code
    assert 'the two-round rule' in text and 'safety search' in text


def test_paper_wording_leaves_other_text_alone():
    assert nt.paper_words('clip 0.2 -> 0.1 (c2-clip)') == 'clip 0.2 -> 0.1 (c2-clip)'
    assert nt.paper_words('fork_verdict said so') == 'the two-round rule said so'


def test_a_replaced_name_that_starts_a_sentence_is_capitalised():
    assert nt.paper_words('a gap of 0.36. fork_verdict: blinds') == 'a gap of 0.36. The two-round rule: blinds'
