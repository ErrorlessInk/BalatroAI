"""The appendix table of changes that were not kept, from paper/data/negative.json.

    python paper/scripts/negative_table.py

Writes paper/data/negative_table.tex, a longtable with one row per tried change: what was changed and when, the
measurement and its result, the verdict, and the sources (R = line of docs/TAKEOVER-2026-11-25.zh-CN.md, F = row of
the fork table). Nothing is computed here; every number is the one stored in the data file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = 'docs/TAKEOVER-2026-11-25.zh-CN.md:'

_SPECIAL = [('\\', r'\textbackslash{}'), ('{', r'\{'), ('}', r'\}'), ('_', r'\_'), ('%', r'\%'), ('&', r'\&'),
            ('#', r'\#'), ('$', r'\$'), ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')]


def escape(text) -> str:
    text = str(text)
    out = []
    for ch in text:
        out.append(next((b for a, b in _SPECIAL if ch == a), ch))
    text = ''.join(out)
    # math pieces are put in after the specials, so their own $ and \ survive
    return text.replace('->', r'$\to$').replace('+-', r'$\pm$')


PAPER_WORDS = [   # internal names in the stored text -> the names the paper uses; applied in this order
    ("fork_verdict said 'second round'; the second round was not run",
     'the two-round rule called for a second round, which was not run'),
    ('fork_verdict against', 'judged by the two-round rule against'),
    ('fork_verdict:', 'the two-round rule:'),
    ('fork_verdict', 'the two-round rule'),
    ('survival search', 'safety search'),
    (', component C', ''),
    ('(L1: ', '('),
    ('Q2 (choose settings on the even half, test on the odd half): ',
     'settings chosen on the even half and tested on the odd half: '),
    (' (b2-dagger)', ''),
]


def paper_words(text: str) -> str:
    for a, b in PAPER_WORDS:
        text = text.replace(a, b)
    return text.replace('. the two-round rule', '. The two-round rule')   # a replacement that starts a sentence


def short(sources: list[str]) -> str:
    out = []
    for s in sources:
        if s.startswith(RECORD):
            out.append('R' + s[len(RECORD):].split(' ')[0].replace('-', '--'))
        elif s.startswith('paper/data/forks.json'):
            out.append('F ' + s.split(':', 1)[1].strip())
        else:
            out.append(s)
    return ', '.join(out)


def tex(rows: list[dict]) -> str:
    lines = [r'{\footnotesize\setlength{\tabcolsep}{3pt}',
             r'\begin{longtable}{rp{3.9cm}p{6.4cm}p{3.1cm}p{1.6cm}}',
             r'\caption{Changes that were tried and not kept. R: line of the project record; F: row of the fork '
             r'table. Totals pooled over two seeds count game--seed pairs on the same games; counted by game, '
             r'their intervals change by less than 0.004 blinds and 0.04 points (Appendix~\ref{app:negative}). '
             r'In rows 44 and 46--48 the $\pm$ values are standard errors, given with $z$ scores. Intervals are '
             r'95\% unless marked otherwise.}\label{tab:negative}\\',
             r'\toprule', r'& Change (date) & Measurement and result & Verdict & Sources \\', r'\midrule', r'\endfirsthead',
             r'\toprule', r'& Change (date) & Measurement and result & Verdict & Sources \\', r'\midrule', r'\endhead',
             r'\bottomrule', r'\endlastfoot']
    for i, r in enumerate(rows, 1):
        word = lambda key: escape(paper_words(r[key]))
        cells = [str(i), f"{word('change')} ({escape(r['when'])})",
                 f"{word('measure')}: {word('result')}", word('verdict'), short(r['sources'])]
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\end{longtable}}']
    return '\n'.join(lines) + '\n'


def main() -> None:
    rows = json.loads((ROOT / 'paper/data/negative.json').read_text(encoding='utf-8'))['rows']
    (ROOT / 'paper/data/negative_table.tex').write_text(tex(rows), encoding='utf-8')
    print(len(rows), 'rows written to paper/data/negative_table.tex')


if __name__ == '__main__':
    main()
