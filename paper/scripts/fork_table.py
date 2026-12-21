"""Every fork comparison of the gold search in one table, from the saved game rows.

    python paper/scripts/fork_table.py [--manifest paper/data/forks.json] [--markdown out.md] [--tex out.tex]

Each manifest entry names an arm, the control it is paired with (same parent snapshot, same
seed, same games), and the two files of scored games. The table gives, per entry, the mean
furthest cleared stage of both, the paired stage difference with its 95% bootstrap interval,
and the wins gained and lost. Entries whose files are not there yet are listed as pending,
so the manifest can name arms that are still queued. Only scored game rows are read; nothing
is trained or played here.

This is the table of experiment E3 in the preprint plan
(docs/superpowers/specs/2026-11-26-preprint-design.md), and the one the takeover record
quotes after each new result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(path):
    with (ROOT / path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rows(manifest):
    from balatro_ai.experiments.macro_rules import paired
    for entry in manifest['forks']:
        arm, control = ROOT / entry['arm_rows'], ROOT / entry['control_rows']
        if not arm.exists() or not control.exists():
            yield dict(entry, status='pending')
            continue
        a, b = load(entry['control_rows']), load(entry['arm_rows'])
        p = paired(a, b)
        mean = lambda games: sum(g['furthest_cleared'] for g in games) / len(games)
        yield dict(entry, status='done', control_stage=mean(a), arm_stage=mean(b), pairs=p['pairs'],
                   delta=p['stage_delta'], low=p['stage_ci'][0], high=p['stage_ci'][1],
                   wins_arm=sum(bool(g['won']) for g in b), wins_control=sum(bool(g['won']) for g in a),
                   gained=p['wins_gained'], lost=p['wins_lost'])


def markdown(table):
    lines = ['| arm | change | seed | from | control | arm | paired difference | 95% interval | wins (arm / control) |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in table:
        if r['status'] != 'done':
            lines.append(f"| {r['arm']} | {r['change']} | {r['seed']} | {r['parent']} | | | pending | | |")
            continue
        lines.append(f"| {r['arm']} | {r['change']} | {r['seed']} | {r['parent']} | {r['control_stage']:.2f} | "
                     f"{r['arm_stage']:.2f} | {r['delta']:+.3f} | {r['low']:+.3f} to {r['high']:+.3f} | "
                     f"{r['wins_arm']} / {r['wins_control']} |")
    return '\n'.join(lines)


def _tex(text):
    text = str(text)
    for a, b in (('\\', r'\textbackslash{}'), ('_', r'\_'), ('%', r'\%'), ('&', r'\&'), ('#', r'\#'), ('->', r'$\to$')):
        text = text.replace(a, b)
    return text


def _signed(x, digits=3):
    return f"${x:+.{digits}f}$"


def tex(table):
    """The appendix table: one row per comparison, blinds cleared and paired difference with its 95% interval."""
    lines = [r'\begin{tabular}{lllllrrrrrr}', r'\toprule',
             r'Arm & Paired with & Change & Seed & From & Control & Arm & Difference & 95\% interval & Wins (arm / control) & Gained / lost \\',
             r'\midrule']
    for r in table:
        head = ' & '.join(_tex(r[k]) for k in ('arm', 'control', 'change', 'seed', 'parent'))
        if r['status'] != 'done':
            lines.append(head + r' & \multicolumn{6}{l}{no result: arm or control not run to the end} \\')
            continue
        lines.append(f"{head} & {r['control_stage']:.2f} & {r['arm_stage']:.2f} & {_signed(r['delta'])} & "
                     f"[{_signed(r['low'])}, {_signed(r['high'])}] & {r['wins_arm']} / {r['wins_control']} & "
                     f"+{r['gained']} / $-${r['lost']} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def _scored(row):
    return int(Path(row['control_rows']).name.split('.')[0][1:])


def longtable(table):
    """The appendix table at its own size: rows grouped by the save they forked from, a header per group,
    the change wrapped, blinds of control and arm in one cell, the difference over its interval."""
    def num(n):
        return f'{n:,}'.replace(',', '{,}')
    two = lambda a, b: r'\begin{tabular}[b]{@{}c@{}}' + a + r'\\{}' + b + r'\end{tabular}'
    head = ('Arm & Paired with & Change & Seed & ' + two('Blinds', '(C / A)') + ' & '
            + two('Difference', r'[95\% interval]') + ' & ' + two('Wins', '(A / C)') + ' & '
            + two('Gained', '/ lost') + r' \\')
    lines = [r'{\footnotesize\setlength{\tabcolsep}{2.5pt}',
             r'\begin{longtable}{@{}lp{2.0cm}p{3.0cm}lcp{2.1cm}cc@{}}',
             r'\caption{Fork comparisons, grouped by the save they forked from. Blinds are the mean blinds cleared '
             r'by control (C) and arm (A), Difference is their paired difference with its 95\% interval, and the last two '
             r'columns count games won. Seeds 88101 and 88102 are the first and second seed of a round.}'
             r'\label{tab:forks}\\',
             r'\toprule', head, r'\midrule', r'\endfirsthead', r'\toprule', head, r'\midrule', r'\endhead',
             r'\bottomrule', r'\endfoot']
    group = None
    table = sorted(table, key=lambda x: int(str(x['parent']).lstrip('u')))   # stable: manifest order within a round
    for r in table:
        parent = int(str(r['parent']).lstrip('u'))
        if parent != group:
            group = parent
            ups = sorted({_scored(x) for x in table if int(str(x['parent']).lstrip('u')) == parent and 'control_rows' in x})
            at = f', scored at update {num(ups[0])}' if len(ups) == 1 else ', scored at updates ' + ' and '.join(num(u) for u in ups)
            same = all(Path(x['arm_rows']).name == Path(x['control_rows']).name for x in table
                       if int(str(x['parent']).lstrip('u')) == parent and 'arm_rows' in x)
            if not same:
                at += ' (arms with more data per update earlier, after the same number of decisions)'
            lines.append(r'\multicolumn{8}{@{}p{\textwidth}@{}}{\emph{From update ' + num(parent) + at + r'}} \\')
        cells = [_tex(r['arm']), r'\raggedright ' + _tex(r['control']), r'\raggedright ' + _tex(r['change']), str(r['seed'])]
        if r['status'] != 'done':
            lines.append(' & '.join(cells) + r' & \multicolumn{4}{l}{no result: arm or control not run to the end} \tabularnewline')
            continue
        cells += [f"{r['control_stage']:.2f} / {r['arm_stage']:.2f}",
                  f"{_signed(r['delta'], 2)} \\newline \\mbox{{[{_signed(r['low'], 2)}, {_signed(r['high'], 2)}]}}",
                  f"{r['wins_arm']} / {r['wins_control']}", f"+{r['gained']} / $-${r['lost']}"]
        lines.append(' & '.join(cells) + r' \tabularnewline')
    lines += [r'\end{longtable}}', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', default='paper/data/forks.json')
    parser.add_argument('--markdown', help='also write the table to this file')
    parser.add_argument('--tex', help='also write the appendix table (LaTeX tabular) to this file')
    parser.add_argument('--longtable', help='also write the appendix table as a longtable to this file')
    args = parser.parse_args(argv)
    manifest = json.loads((ROOT / args.manifest).read_text(encoding='utf-8'))
    table = list(rows(manifest))
    text = markdown(table)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + '\n', encoding='utf-8')
    if args.tex:
        Path(args.tex).write_text(tex(table), encoding='utf-8')
    if args.longtable:
        Path(args.longtable).write_text(longtable(table), encoding='utf-8')
    return table


if __name__ == '__main__':
    main()
