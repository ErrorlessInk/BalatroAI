"""Training time of the final model's lineage and of the paper's controlled experiments, in hours of one GPU.

    python paper/scripts/gpu_hours.py

Measured time is read from the per-update training logs: the time between two consecutive updates is
charged to the GPU named in the later record, and gaps longer than 30 minutes (pauses, restarts) are left
out. Where no log survives (the teacher after update 3,312 and the student's first 178 updates) the
wall-clock time between the dates of the record (paper/data/lineage.json) is used instead; it includes
stalls and, at the end, 25 updates that are not ancestors, so it is an upper bound. Every run used one
GPU at a time. Scoring and the search plug-in are not counted. Writes paper/data/gpu_hours.json.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAUSE = 1800.
R5090, R5070, PRO6000 = ('NVIDIA GeForce RTX 5090 Laptop GPU', 'NVIDIA GeForce RTX 5070 Ti Laptop GPU',
                         'NVIDIA RTX PRO 6000 Blackwell Server Edition')
TEACHER = 'runs/remote-backup/runs/gold/gold-main/'
DATED = {   # segment: (start, end, GPU), copied from the dates of paper/data/lineage.json
    'T16': ('2026-11-29 02:00', '2026-11-29 15:31', R5090),
    'T17': ('2026-11-29 15:31', '2026-11-30 18:10', R5090),
    'T18': ('2026-11-30 18:10', '2026-12-01 00:59', R5090),
    'T19': ('2026-12-01 00:59', '2026-12-01 01:05', R5090),
    'T20': ('2026-12-01 01:05', '2026-12-01 01:38', R5090),
    'T21': ('2026-12-01 01:38', '2026-12-01 19:00', R5090),
    'T22': ('2026-12-01 20:04', '2026-12-01 21:49', R5090),
    'S1': ('2026-12-01 22:00', '2026-12-02 02:16', R5090),
}
T15_END = '2026-11-29 02:00'            # the rest of T15 after the last logged update, 3,312
LINEAGE = [   # (network, first, last, how): logs as (files, ...), or dated segments
    ('teacher', 0, 64, ['runs/remote-backup/runs/gold/gold-long/metrics.jsonl']),
    ('teacher', 64, 3312, [TEACHER + 'metrics.previous.jsonl', TEACHER + 'metrics.jsonl']),
    ('teacher', 3312, 6336, 'dated: rest of T15, T16-T22'),
    ('student', 0, 178, 'dated: S1'),
    ('student', 178, 363, ['runs/gold/gold-distill-laptop/metrics.jsonl']),
    ('student', 363, 1771, ['runs/gold/deck-control/metrics.jsonl']),
    ('student', 1771, 1825, ['runs/gold/deck-k4/metrics.jsonl']),
    ('student', 1825, 2375, ['runs/gold/deck-control/metrics.jsonl']),
    ('student', 2375, 3496, ['runs/gold/deck-general-quarter/metrics.jsonl']),
]
EXPERIMENTS = [   # (what, log, first, last): the lines that are not ancestors of the final model
    ('step-size control, small step, second run', 'runs/gold/deck-general-quarter-b/metrics.jsonl', 2375, 2984),
    ('step-size control, old step, first run', 'runs/gold/deck-general-oldstep/metrics.jsonl', 2375, 2984),
    ('step-size control, old step, second run', 'runs/gold/deck-general-oldstep-b/metrics.jsonl', 2375, 2984),
] + [(f'consequence ablation (E1), {arm}, seed {seed}', f'runs/ablation/e1-{arm}-s{seed}/metrics.jsonl', 0, None)
     for arm in ('full', 'no-consequences') for seed in (91001, 91002, 91003, 91004)]


def load(files: list[str]) -> list[dict]:
    out = []
    for f in files:
        for line in open(ROOT / f, encoding='utf-8'):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'update' in r and 'timestamp' in r and 'train' in r:
                out.append(r)
    return out


def measured(records: list[dict], first: int, last: int) -> dict[str, float]:
    """Hours per GPU over the updates after `first` up to `last` (the last record of an update wins)."""
    by_update = {r['update']: r for r in records}
    hours: dict[str, float] = {}
    for u in range(first + 1, last + 1):
        if u in by_update and u - 1 in by_update:
            dt = by_update[u]['timestamp'] - by_update[u - 1]['timestamp']
            if 0 < dt < PAUSE:
                gpu = by_update[u].get('gpu') or 'unknown'
                hours[gpu] = hours.get(gpu, 0.) + dt / 3600
    return hours


def dated(start: str, end: str) -> float:
    parse = lambda s: datetime.strptime(s, '%Y-%m-%d %H:%M')
    return (parse(end) - parse(start)).total_seconds() / 3600


def add(total: dict, part: dict) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0.) + v


def main() -> None:
    table = {'note': __doc__.split('\n\n')[1].replace('\n', ' '), 'lineage': {'parts': []}, 'experiments': []}
    measured_total, dated_total = {}, {}
    for network, first, last, how in LINEAGE:
        if isinstance(how, list):
            hours = measured(load(how), first, last)
            add(measured_total, hours)
            table['lineage']['parts'].append({'network': network, 'first': first, 'last': last, 'source': how,
                                              'measured': hours})
            continue
        if network == 'teacher':
            last_logged = max((r for r in load([TEACHER + 'metrics.jsonl']) if r['update'] == first),
                              key=lambda r: r['timestamp'])
            start = datetime.fromtimestamp(last_logged['timestamp'], timezone.utc).strftime('%Y-%m-%d %H:%M')
            spans = [(start, T15_END, R5090)] + [DATED[f'T{i}'] for i in range(16, 23)]
        else:
            spans = [DATED['S1']]
        hours = {}
        for s, e, gpu in spans:
            add(hours, {gpu: dated(s, e)})
        add(dated_total, hours)
        table['lineage']['parts'].append({'network': network, 'first': first, 'last': last, 'source': how,
                                          'spans': spans, 'dated': hours})
    table['lineage'].update(measured_by_gpu=measured_total, dated_by_gpu=dated_total,
                            measured_hours=sum(measured_total.values()), dated_hours=sum(dated_total.values()))
    for what, log, first, last in EXPERIMENTS:
        records = load([log])
        top = last if last is not None else max(r['update'] for r in records)
        hours = measured(records, first, top)
        table['experiments'].append({'what': what, 'log': log, 'first': first, 'last': top, 'measured': hours,
                                     'hours': sum(hours.values())})
    (ROOT / 'paper/data/gpu_hours.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    lin = table['lineage']
    print(f"lineage: measured {lin['measured_hours']:.1f} h, dated {lin['dated_hours']:.1f} h")
    for gpu in sorted(set(lin['measured_by_gpu']) | set(lin['dated_by_gpu'])):
        print(f"  {gpu}: measured {lin['measured_by_gpu'].get(gpu, 0):.1f} h, dated {lin['dated_by_gpu'].get(gpu, 0):.1f} h")
    for e in table['experiments']:
        print(f"{e['what']}: u{e['first']}-u{e['last']}, {e['hours']:.1f} h on {', '.join(sorted(e['measured']))}")


if __name__ == '__main__':
    main()
