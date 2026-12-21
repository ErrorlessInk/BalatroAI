"""Does the bounded score preview (K candidates, P engine calls) contain the best play?

Two native batches replay the same game identities in lockstep. The driver batch uses the
training configuration; the reference batch enumerates every legal play and previews all
of them (K=512, preview budget 1024), which is exhaustive for hands of at most nine cards.
The frozen policy acts on the driver batch; its action is located in the reference batch
by the public (type, target, selected cards) columns and applied to both real games.

Diagnostic only. Scores are the low endpoint of the public reconstruction preview.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=8, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=52000)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-free', action='store_true', help='mask free reorder actions')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv
    from balatro_ai.model import to_tensors
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    ids = [(deck, args.index_start + i) for deck in DECKS for i in range(args.episodes)]
    n = len(ids)
    seeds = [seed_for('validation', d, 1, i) for d, i in ids]
    public = [public_seed_for('validation', d, 1, i) for d, i in ids]
    def make(k, budget):
        env = NativeEnv(num_envs=n, num_threads=args.threads, seed=880301, stakes=[1], decks=list(DECKS),
                        max_steps=int(cfg.get('max_steps', 1500)), candidates=k, preview_budget=budget)
        return env, env.reset_fixed(seeds, [1] * n, [d for d, _ in ids], public_seeds=public)
    drive, a = make(int(cfg.get('candidates', 64)), int(cfg.get('preview_budget', 16)))
    full, b = make(512, 1024)
    finished = np.zeros(n, bool)
    records = []
    unmatched = 0
    for _ in range(int(cfg.get('max_steps', 1500)) + 2):
        if finished.all():
            break
        if not np.array_equal(a['meta'], b['meta']):
            raise RuntimeError('lockstep batches diverged')
        obs = to_tensors(a, args.device)
        with torch.inference_mode():
            logits = model(obs)[0].float()
            if args.no_free:
                kinds = obs['candidates'][:, :, 0]
                keep = obs['mask'] & ~((kinds >= 15) & (kinds <= 20))
                keep = torch.where(keep.any(-1, keepdim=True), keep, obs['mask'])
                logits = logits.masked_fill(~keep, -torch.inf)
            action = logits.argmax(-1).cpu().numpy()
        ca, ma = a['candidates'], a['mask'].astype(bool)
        cb, mb = b['candidates'], b['mask'].astype(bool)
        other = np.zeros(n, np.int64)
        for i in range(n):
            key = ca[i, action[i], :7]
            hit = np.flatnonzero(mb[i] & (cb[i, :, :7] == key).all(1))
            if len(hit) == 0:
                unmatched += 1
                raise RuntimeError(f'driver action missing from the exhaustive table: {key}')
            other[i] = hit[0]
            if finished[i] or int(a['meta'][i, 0]) != 1:
                continue
            play_a = ma[i] & (ca[i, :, 0] == 0)
            play_b = mb[i] & (cb[i, :, 0] == 0)
            if not play_b.any():
                continue
            seen_a = play_a & (ca[i, :, 7] > 0)
            seen_b = play_b & (cb[i, :, 7] > 0)
            best_a = float(np.expm1(ca[i, seen_a, 8].max())) if seen_a.any() else 0.
            best_b = float(np.expm1(cb[i, seen_b, 8].max())) if seen_b.any() else 0.
            hand_cards = int((a['entities'][i, :, 0] == 1).sum())
            previewed_all = bool(seen_b.sum() == play_b.sum())
            chosen_kind = int(ca[i, action[i], 0])
            chosen = float(np.expm1(cb[i, other[i], 8])) if chosen_kind == 0 and cb[i, other[i], 7] > 0 else None
            blind_left = float(np.expm1(0))  # placeholder, replaced below
            ratio_a = float(ca[i, seen_a, 10].max()) if seen_a.any() else 0.
            ratio_b = float(cb[i, seen_b, 10].max()) if seen_b.any() else 0.
            records.append(dict(ante=int(a['meta'][i, 3]), hands_left=int(a['meta'][i, 6]),
                                discards_left=int(a['meta'][i, 7]), hand_cards=hand_cards,
                                jokers=int((a['entities'][i, :, 0] == 2).sum()),
                                plays_total=int(play_b.sum()), plays_in_table=int(play_a.sum()),
                                previewed_all=previewed_all, best_table=best_a, best_exhaustive=best_b,
                                clear_table=ratio_a >= 1., clear_exhaustive=ratio_b >= 1.,
                                chosen_kind=chosen_kind, chosen_score=chosen))
        a = drive.step(action.tolist())
        b = full.step(other.tolist())
        for episode in a['episodes']:
            finished[int(episode['env'])] = True
    def table(rows):
        if not rows:
            return None
        better = [r for r in rows if r['best_exhaustive'] > 1.02 * max(r['best_table'], 1.)]
        played = [r for r in rows if r['chosen_score'] is not None]
        loss = [np.log(max(r['best_exhaustive'], 1.) / max(r['best_table'], 1.)) for r in rows]
        return dict(states=len(rows), exhaustive_complete=float(np.mean([r['previewed_all'] for r in rows])),
                    table_misses_best=len(better) / len(rows),
                    mean_log_gap=float(np.mean(loss)),
                    mean_gap_when_missed=float(np.mean([r['best_exhaustive'] / max(r['best_table'], 1.) for r in better])) if better else None,
                    clear_only_exhaustive=float(np.mean([r['clear_exhaustive'] and not r['clear_table'] for r in rows])),
                    clear_table=float(np.mean([r['clear_table'] for r in rows])),
                    plays=len(played),
                    play_below_best=float(np.mean([r['chosen_score'] < .98 * r['best_exhaustive'] for r in played])) if played else None,
                    play_mean_fraction_of_best=float(np.mean([r['chosen_score'] / max(r['best_exhaustive'], 1.) for r in played])) if played else None,
                    discard_while_clear_exists=float(np.mean([r['chosen_kind'] == 1 and r['clear_exhaustive'] for r in rows])),
                    nonclear_play_while_clear_exists=float(np.mean([r['chosen_score'] is not None and r['clear_exhaustive'] and
                                                                    r['chosen_score'] < r['best_exhaustive'] and not r['clear_table'] for r in rows])))
    result = dict(protocol='preview-coverage-lockstep-v1', checkpoint=str(args.checkpoint),
                  checkpoint_update=state['progress']['update'], identities=n, no_free=args.no_free,
                  overall=table(records),
                  by_ante={str(k): table([r for r in records if r['ante'] == k]) for k in sorted({r['ante'] for r in records})},
                  by_jokers={str(k): table([r for r in records if min(r['jokers'], 5) == k]) for k in range(6)})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(result['overall'], indent=1))
    for key in ('by_ante', 'by_jokers'):
        print(key)
        for k, t in result[key].items():
            if t:
                print(f"  {k}: states {t['states']:6d}  misses_best {100*t['table_misses_best']:5.1f}%  gap_when_missed x{(t['mean_gap_when_missed'] or 1):.2f}  "
                      f"clear_only_exhaustive {100*t['clear_only_exhaustive']:.2f}%  play_below_best {100*(t['play_below_best'] or 0):5.1f}%  "
                      f"play/best {(t['play_mean_fraction_of_best'] or 0):.3f}  discard_while_clear {100*t['discard_while_clear_exists']:.2f}%")
    return result


if __name__ == '__main__':
    main()
