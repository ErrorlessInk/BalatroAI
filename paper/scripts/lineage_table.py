"""The table of the lineage of the final model (Appendix C): one row per segment of paper/data/lineage.json,
with its updates, learning rate, batch, the decisions seen by its end and what changed at its start.

    python paper/scripts/lineage_table.py

Writes paper/data/lineage_table.tex, which app_learning.tex reads. The change column is the segment's
paper_change text; the record's own fields (machines, folders, sources) stay in the JSON.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'paper/data/lineage.json'
OUT = ROOT / 'paper/data/lineage_table.tex'


def thousands(n: str) -> str:
    return f'{int(n):,}'.replace(',', '{,}')


def tex(text: str) -> str:
    """Typeset a plain-text field: rates as powers of ten, update numbers, thousands, times signs, percent."""
    text = text.replace('%', '\\%')
    text = re.sub(r'(\d+(?:\.\d+)?)e-0*(\d+)', lambda m: f'${m[1]} \\times 10^{{-{m[2]}}}$', text)
    text = re.sub(r'\bu(\d+) to u(\d+)', lambda m: f'updates {thousands(m[1])} to {thousands(m[2])}', text)
    text = re.sub(r'\bu(\d+)', lambda m: f'update {thousands(m[1])}', text)
    text = re.sub(r'(?<=\d),(?=\d{3})', '{,}', text)
    text = text.replace(' x ', ' $\\times$ ')
    text = re.sub(r'\bx(\d)', r'$\\times$\1', text)
    text = re.sub(r'\blambda\b', r'$\\lambda$', text)
    return text


def batch(text: str) -> str:
    """'8,192 games x 32 steps = 262,144 decisions per update; 2 epochs' -> '8,192 x 32; 2 passes'."""
    text = re.sub(r' games x (\d+) steps = [\d,]+ decisions per update', r' x \1', text)
    return text.replace('; 1 epoch', '').replace('; 2 epochs', '; 2 passes')


def rows(segments: list[dict]) -> list[str]:
    out = []
    for s in segments:
        updates = f"{thousands(str(s['from_update']))}--{thousands(str(s['to_update']))}"
        decisions = f"{s['decisions_at_end'] / 1e6:,.0f}".replace(',', '{,}')
        ragged = lambda text: '\\raggedright ' + tex(text)
        out.append(' & '.join([s['id'], updates, ragged(s['learning_rate']), ragged(batch(s['batch'])), decisions,
                               ragged(s['paper_change'])]) + ' \\tabularnewline')
    return out


def table(segments: list[dict]) -> str:
    head = ('Segment & Updates & Learning rate & Batch (games $\\times$ steps) & Decisions (M) & What changed '
            'at its start \\\\')
    lines = [
        '{\\footnotesize\\setlength{\\tabcolsep}{3pt}',
        '\\begin{longtable}{lrp{2.4cm}p{2.0cm}rp{5.9cm}}',
        '\\caption{The lineage of the final model in 35 segments. A segment ends where the recipe, the '
        'engine build, the network or the machine changed; the last column gives what changed at its start. T: the teacher, from random weights; S: the student while it was '
        'pulled towards the frozen teacher; G and Q: the student on PPO alone, at the old step (G) and at '
        'the fixed small step (Q). Decisions are counted from the start of each network, in millions, at '
        'the end of the segment. Each batch is used for one pass of updates unless the row says two passes.}'
        '\\label{tab:segments}\\\\',
        '\\toprule', head, '\\midrule', '\\endfirsthead',
        '\\toprule', head, '\\midrule', '\\endhead',
        '\\bottomrule', '\\endfoot',
    ]
    lines += rows(segments)
    lines += ['\\end{longtable}}', '']
    return '\n'.join(lines)


def main() -> None:
    segments = json.loads(DATA.read_text(encoding='utf-8'))['segments']
    OUT.write_text(table(segments), encoding='utf-8')
    print(f'{OUT.relative_to(ROOT)}: {len(segments)} segments')


if __name__ == '__main__':
    main()
