"""Paired split of a joker ban (author 12-11, 「禁掉之后模型靠什么获胜」).

Two recorded runs of the same games (balatro_ai.experiments.final_record), one plain and one with jokers kept out of
every pool. A ban keeps the pool's slots (a banned pick is redrawn), so a game whose plain run never met a banned
joker (never offered in a shop or pack, never gained) should play out the same under the ban. The split checks that
and puts the whole change where it comes from: the games that met one, held one, or only saw one offered.

    python -m balatro_ai.experiments.ban_split <plain run> <banned run> j_hologram j_supernova
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path


def met(row: dict, keys: set[str]) -> bool:
    return any(o[3] in keys for o in row['offers']) or any(e[4] in keys for e in row['joker_events'])


def held(row: dict, keys: set[str]) -> bool:
    return any(e[3] == 'gained' and e[4] in keys for e in row['joker_events'])


def _same(a: dict, b: dict) -> bool:
    return (a['won'], a['furthest_cleared'], a['steps']) == (b['won'], b['furthest_cleared'], b['steps'])


def split(plain: dict[str, dict], banned: dict[str, dict], keys: set[str]) -> list[dict]:
    """Rows of the two runs keyed by index_key; one dict per group."""
    if set(plain) != set(banned):
        raise ValueError('the two runs are not over the same games')
    keys = set(keys)
    groups = [('no contact with either', lambda r: not met(r, keys)),
              ('met one or both', lambda r: met(r, keys)),
              ('offered, never taken', lambda r: met(r, keys) and not held(r, keys)),
              ('held at some time', lambda r: held(r, keys))]
    for k in sorted(keys):
        groups.append((f'met {k}', lambda r, k=k: met(r, {k})))
    total = sum(banned[i]['won'] - plain[i]['won'] for i in plain)
    out = []
    for name, test in groups:
        ids = [i for i in plain if test(plain[i])]
        n = len(ids)
        d = [banned[i]['won'] - plain[i]['won'] for i in ids]
        mean = sum(d) / n if n else 0.
        var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.
        out.append({'group': name, 'games': n, 'identical': sum(_same(plain[i], banned[i]) for i in ids),
                    'win_plain': 100. * sum(plain[i]['won'] for i in ids) / n if n else 0.,
                    'win_banned': 100. * sum(banned[i]['won'] for i in ids) / n if n else 0.,
                    'change': 100. * mean, 'half_width_95': 100. * 1.96 * math.sqrt(var / n) if n else 0.,
                    'share_of_change': 100. * sum(d) / total if total else 0.})
    return out


def load(root: str | Path) -> dict[str, dict]:
    rows = {}
    for f in glob.glob(str(Path(root) / 'b_*' / 'games.*.jsonl')):
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            rows[r['index_key']] = r
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('plain')
    p.add_argument('banned')
    p.add_argument('keys', nargs='+')
    p.add_argument('--save')
    a = p.parse_args(argv)
    plain, banned = load(a.plain), load(a.banned)
    rows = split(plain, banned, set(a.keys))
    total = sum(banned[i]['won'] - plain[i]['won'] for i in plain)
    print(f'{len(plain)} paired games, banned {" ".join(a.keys)}: total change {total:+d} wins '
          f'({100. * total / len(plain):+.2f} points)')
    print('group: games | identical under the ban | win % plain -> banned (paired change, 95%) | share of the change')
    for g in rows:
        print(f"{g['group']:28s} {g['games']:5d} | {g['identical']:5d} | {g['win_plain']:5.1f} -> {g['win_banned']:5.1f} "
              f"({g['change']:+.1f} +- {g['half_width_95']:.1f}) | {g['share_of_change']:4.0f}%")
    if a.save:
        Path(a.save).write_text(json.dumps({'keys': a.keys, 'games': len(plain), 'total_change': total, 'groups': rows},
                                           indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
