"""Changes made to trained networks during the training line (experiment E5): the rows of paper/data/surgery.json,
each source checked, plus the money-column fork pairs pooled over their 4,800 games.

    python paper/scripts/surgery_table.py

Checks every cited record line (it must exist; see lineage_check.check_source), computes each money fork pair and the
pooled pair from the stored game rows named in paper/data/forks.json, and writes paper/data/surgery.tex (the rows of
the training line) and paper/data/surgery_money.json. Nothing is trained or played.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lineage_check import check_source  # noqa: E402
from fork_table import _tex, load  # noqa: E402


def problems(data: dict) -> list[str]:
    out = []
    for r in data['rows']:
        if not r['sources']:
            out.append(f"{r['update']} {r['change']}: no source")
        for s in r['sources']:
            p = check_source(s)
            if p:
                out.append(f"{r['update']} {r['change']}: {p}")
    return out


def normal(reference: list[dict], other: list[dict]) -> list[float]:
    """95% interval of the mean paired difference in blinds from the game-to-game spread (the bootstrap's twin)."""
    ref = {g['index_key']: g['furthest_cleared'] for g in reference}
    d = [g['furthest_cleared'] - ref[g['index_key']] for g in other if g['index_key'] in ref]
    n = len(d)
    m = sum(d) / n
    sd = (sum((x - m) ** 2 for x in d) / (n - 1)) ** .5
    return [m - 1.96 * sd / n ** .5, m + 1.96 * sd / n ** .5]


def money(data: dict, forks: dict) -> dict:
    from balatro_ai.experiments.macro_rules import paired
    by_arm = {(f['arm'], f['control']): f for f in forks['forks']}
    out, arm_all, ctrl_all, seeds = {'pairs': []}, [], [], []
    for i, pair in enumerate(data['money_fork_pairs']):
        f = by_arm[(pair['arm'], pair['control'])]
        a, b = load(f['control_rows']), load(f['arm_rows'])
        seeds.append((b, a))
        p = paired(a, b)
        out['pairs'].append({**pair, 'games': p['pairs'], 'delta': p['stage_delta'], 'interval': list(p['stage_ci']),
                             'wins_arm': sum(bool(g['won']) for g in b), 'wins_control': sum(bool(g['won']) for g in a)})
        # keep the two pairs apart when pooling: the same game index appears in both
        ctrl_all += [dict(g, index_key=f"{i}/{g['index_key']}") for g in a]
        arm_all += [dict(g, index_key=f"{i}/{g['index_key']}") for g in b]
    p = paired(ctrl_all, arm_all)
    out['pooled'] = {'games': p['pairs'], 'delta': p['stage_delta'], 'interval': list(p['stage_ci']),
                     'interval_normal': normal(ctrl_all, arm_all),
                     'wins_arm': sum(x['wins_arm'] for x in out['pairs']),
                     'wins_control': sum(x['wins_control'] for x in out['pairs'])}
    # both seeds were scored on the same 2,400 games: also count each game once (pooled_seeds.py)
    import importlib.util
    spec = importlib.util.spec_from_file_location('pooled_seeds', Path(__file__).resolve().parent / 'pooled_seeds.py')
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    c = ps.compare(seeds)
    out['pooled']['by_game'] = {'games': c['games'], 'pairs': c['pairs'], 'blinds': c['blinds']['by_game'],
                                'win': c['win']['by_game']}
    return out


def tex(data: dict) -> str:
    # 16.5 cm of text width: narrow column gaps, the year left out of the date (all rows are 2026; say so in the caption)
    lines = [r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{llp{4.0cm}p{3.3cm}p{4.0cm}}', r'\toprule',
             r'Update & Date & Change & How the output was kept & Check at the time \\', r'\midrule']
    for r in data['rows']:
        if r['line'] != 'teacher':
            continue
        cells = dict(r, when=r['when'][5:] if r['when'][:5] == '2026-' else r['when'])
        lines.append(' & '.join(_tex(cells[k]) for k in ('update', 'when', 'change', 'how', 'check')) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main() -> int:
    data = json.loads((ROOT / 'paper/data/surgery.json').read_text(encoding='utf-8'))
    bad = problems(data)
    for b in bad:
        print('FAIL', b)
    m = money(data, json.loads((ROOT / 'paper/data/forks.json').read_text(encoding='utf-8')))
    (ROOT / 'paper/data/surgery_money.json').write_text(json.dumps(m, indent=1) + '\n', encoding='utf-8')
    (ROOT / 'paper/data/surgery.tex').write_text(tex(data), encoding='utf-8')
    for x in m['pairs'] + [dict(m['pooled'], arm='pooled', control='')]:
        print(f"{x['arm']:11s} {x['games']} games: blinds {x['delta']:+.3f} [{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}], "
              f"wins {x['wins_arm']} / {x['wins_control']}")
    lo, hi = m['pooled']['interval_normal']
    print(f"pooled, normal interval [{lo:+.3f}, {hi:+.3f}]")
    print(f"{len(data['rows'])} rows, {len(bad)} with problems")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
