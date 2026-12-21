"""Paired comparison of saved evaluation rows (same fixed identities), across run folders.

    python -m balatro_ai.experiments.compare_rows control=a.episodes.jsonl arm1=b.episodes.jsonl ...

Every later file is compared with the first one on the identities both contain: exact
McNemar on wins and a paired bootstrap on the furthest cleared stage.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None):
    from balatro_ai.experiments.macro_rules import paired, summarize
    items = [arg.split('=', 1) for arg in (argv or sys.argv[1:])]
    rows = {label: [json.loads(line) for line in Path(path).open(encoding='utf-8')] for label, path in items}
    reference_label = items[0][0]
    results = {}
    for label, _ in items:
        s = summarize(rows[label])
        line = (f"{label:24s} wins {s['wins']:3d}/{s['episodes']} ({100 * s['win_rate']:.1f}%)  stage {s['mean_stage']:.2f}  "
                f"reach6 {s['reach6']:.3f} reach8 {s['reach8']:.3f}  money {s['mean_final_money']:.0f}")
        if label != reference_label:
            keys = {r['index_key'] for r in rows[label]} & {r['index_key'] for r in rows[reference_label]}
            a = sorted((r for r in rows[reference_label] if r['index_key'] in keys), key=lambda r: r['index_key'])
            b = sorted((r for r in rows[label] if r['index_key'] in keys), key=lambda r: r['index_key'])
            p = results[label] = paired(a, b)
            line += (f"  | vs {reference_label} on {len(keys)}: wins +{p['wins_gained']}/-{p['wins_lost']} p={p['mcnemar_p']:.4f}  "
                     f"stage {p['stage_delta']:+.3f} [{p['stage_ci'][0]:+.3f},{p['stage_ci'][1]:+.3f}]")
        print(line, flush=True)
    return results


if __name__ == '__main__':
    main()
