"""Standard evaluation of main-line snapshots as they arrive (fixed identities, greedy, paired).

    python -m balatro_ai.experiments.mainline_track --archive runs/mainline-archive --output runs/mainline-track

Every ``u<update>.pt`` in the archive folder that has no record yet is played on the same
1,005 validation identities as every other decision in this project. Results accumulate in
``<output>/track.json`` with the episode rows next to it, so a later snapshot is always
compared on the same games: against the first evaluated snapshot and against the previous one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', required=True, help='folder holding u<update>.pt snapshots')
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=67, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--only', nargs='+', type=int, help='evaluate only these updates')
    parser.add_argument('--stake', type=int, default=1, help='stake the identities are played on (1 white .. 8 gold)')
    parser.add_argument('--decks', nargs='+', help='play only these decks (default: all fifteen)')
    parser.add_argument('--batch', type=int, default=0,
                        help='play this many identities at a time (default: all at once; fewer use less '
                             'graphics memory, the games end the same)')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for
    from balatro_ai.experiments.macro_rules import paired, run_arm, summarize
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    track_path = output / 'track.json'
    track = (json.loads(track_path.read_text(encoding='utf-8')) if track_path.exists() else
             dict(protocol='fixed-identity-greedy-paired-v1', split='validation', index_start=args.index_start,
                  per_deck=args.episodes, snapshots={}))
    if (track['index_start'], track['per_deck']) != (args.index_start, args.episodes):
        parser.error('this track was started with different identities')
    if track.setdefault('stake', 1 if track['snapshots'] else args.stake) != args.stake:
        parser.error(f"this track was started on stake {track['stake']}")
    decks = list(args.decks) if args.decks else list(DECKS)
    if track.setdefault('decks', None if track['snapshots'] else args.decks) != args.decks:
        parser.error(f"this track was started with decks {track['decks']}")
    identities = [dict(deck=deck, stake=args.stake, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, args.stake, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, args.stake, args.index_start + i))
                  for deck in decks for i in range(args.episodes)]
    found = {}
    for path in Path(args.archive).glob('u*.pt'):
        match = re.fullmatch(r'u(\d+)', path.stem)
        if match:
            found[int(match.group(1))] = path
    for update in sorted(found):
        key = str(update)
        if key in track['snapshots'] or (args.only and update not in args.only):
            continue
        model, state = load_model_checkpoint(found[update], args.device)
        cfg = state['config']
        rows, decisions, seconds = [], 0, 0.
        size = args.batch if args.batch > 0 else len(identities)
        for start in range(0, len(identities), size):
            part, part_decisions, part_seconds = run_arm(
                model, (), identities[start:start + size], device=args.device, threads=args.threads,
                k=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']), max_steps=int(cfg['max_steps']),
                native_options=native_options(cfg), mask_free_moves=bool(cfg.get('mask_free_moves', False)))
            rows += part
            decisions += part_decisions
            seconds += part_seconds
        del model
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        with (output / f'u{update}.episodes.jsonl').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        by_deck = {}
        for row in rows:
            by_deck[row['deck']] = by_deck.get(row['deck'], 0) + int(bool(row['won']))
        track['snapshots'][key] = dict(
            path=str(found[update]), sha256=hashlib.sha256(found[update].read_bytes()).hexdigest(),
            update=state['progress']['update'], steps=state['progress']['steps'], seconds=seconds,
            decisions=decisions, native_options=native_options(cfg), wins_by_deck=by_deck,
            final_money_median=float(sorted(r['final_money'] for r in rows)[len(rows) // 2]), **summarize(rows))
        track_path.write_text(json.dumps(track, ensure_ascii=False, indent=1), encoding='utf-8')

    def load(update):
        return [json.loads(line) for line in (output / f'u{update}.episodes.jsonl').open(encoding='utf-8')]

    order = sorted(int(key) for key in track['snapshots'])
    first = load(order[0]) if order else None
    previous = None
    for update in order:
        s = track['snapshots'][str(update)]
        rows = load(update)
        line = (f"u{update:<6d} {s['steps'] / 1e6:7.2f}M  wins {s['wins']:3d}/{s['episodes']} ({100 * s['win_rate']:.1f}%)  "
                f"stage {s['mean_stage']:.2f}  reach8 {s['reach8']:.3f}  money {s['final_money_median']:.0f}")
        if previous is not None:
            a, b = paired(first, rows), paired(previous, rows)
            line += (f"  | vs first: wins +{a['wins_gained']}/-{a['wins_lost']} p={a['mcnemar_p']:.4f}"
                     f"  | vs previous: wins +{b['wins_gained']}/-{b['wins_lost']} p={b['mcnemar_p']:.4f}"
                     f"  | stage vs previous {b['stage_delta']:+.2f} [{b['stage_ci'][0]:+.2f},{b['stage_ci'][1]:+.2f}]"
                     f" vs first {a['stage_delta']:+.2f} [{a['stage_ci'][0]:+.2f},{a['stage_ci'][1]:+.2f}]")
        print(line, flush=True)
        previous = rows
    weakest = sorted(track['snapshots'][str(order[-1])]['wins_by_deck'].items(), key=lambda kv: kv[1]) if order else []
    if weakest:
        print('latest by deck: ' + '  '.join(f'{deck[2:]} {wins}' for deck, wins in weakest), flush=True)
    return track


if __name__ == '__main__':
    main()
