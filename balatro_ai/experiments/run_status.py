"""One-line status and recent action mix of a training run directory (reads metrics only)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

NAMES = ('PlayHand Discard SelectBlind SkipBlind CashOut Reroll NextRound SkipPack BuyCard SellJoker SellConsumable '
         'UseConsumable RedeemVoucher OpenBooster PickPackCard SwapJL SwapJR SwapHL SwapHR SortRank SortSuit '
         'RerollBoss BuyAndUse').split()


def main(argv=None):
    for arg in (argv or sys.argv[1:]):
        run = Path(arg)
        try:
            latest = json.loads((run / 'latest.json').read_text(encoding='utf-8'))
            rows = [json.loads(line) for line in (run / 'metrics.jsonl').open(encoding='utf-8')]
        except (OSError, json.JSONDecodeError) as error:
            print(f'{run}: {error}')
            continue
        hist = latest['train']['ante_histogram']
        episodes = max(latest['train']['episodes'], 1)
        tail = rows[-max(1, min(48, len(rows))):]
        mix = {}
        for row in tail:
            for key, value in row['interval_stats']['action_types'].items():
                mix[int(key)] = mix.get(int(key), 0) + value
        blinds = max(mix.get(4, 1), 1)
        def total(row, field):
            return sum(d[field] for d in row['train']['by_stake'].values())
        window_eps = total(tail[-1], 'episodes') - total(tail[0], 'episodes')
        window_wins = total(tail[-1], 'wins') - total(tail[0], 'wins')
        window_ante = (total(tail[-1], 'ante_sum') - total(tail[0], 'ante_sum')) / max(window_eps, 1)
        print(f"{run.name}: {latest['status']} update {latest['update']} steps {latest['steps'] / 1e6:.2f}M "
              f"age {time.time() - latest['timestamp']:.0f}s dps {latest.get('train_dps', 0):.0f} | "
              f"total wins {latest['train']['wins']}/{episodes} | last {len(tail)} updates: wins {window_wins}/{window_eps} "
              f"({100 * window_wins / max(window_eps, 1):.2f}%) mean ante {window_ante:.2f}")
        print('   per blind beaten: ' + '  '.join(f'{NAMES[k]} {v / blinds:.2f}' for k, v in
                                                 sorted(mix.items(), key=lambda kv: -kv[1]) if k not in (2, 4, 6)))
        med = lambda values: sorted(values)[len(values) // 2]
        print(f"   seconds per update (median): collect {med([r['collect_seconds'] for r in tail]):.2f} "
              f"(env {med([r['interval_stats']['env_seconds'] for r in tail]):.2f} + "
              f"policy {med([r['interval_stats']['policy_seconds'] for r in tail]):.2f}) "
              f"optimize {med([r['optimize_seconds'] for r in tail]):.2f} | kl {tail[-1]['ppo'].get('kl', float('nan')):.4f}")
        practice = latest['train'].get('practice')
        if practice:
            print(f'   practice restarts: {practice}')


if __name__ == '__main__':
    main()
