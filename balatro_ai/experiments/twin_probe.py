"""Same-luck twins at build decisions, with a frozen policy (direction A, first test).

    python -m balatro_ai.experiments.twin_probe --checkpoint X.pt --out runs/twin-probe/NAME
        [--games-per-deck 16] [--worlds 8] [--lanes 1024] [--index-start 64000]

Each game gets 2 x WORLDS lanes on the same seed (and the same public seed, so the public
rebuild and every sampler agree): they play greedily, bit for bit alike, up to one build
decision (shop, pack, skip or blind choice; no hand play or discard among the legal moves)
after a drawn number of blinds beaten (0-11, antes 1-4). There each lane gets fresh luck
(``env.reseed``, native-v8k): lanes base_m and alt_m get salt m, so they share world m. base
lanes take the greedy move, alt lanes the policy's second choice, then all play on greedily to
the end of the game.

From the same state this gives, per world m:
- coupled difference   alt_m - base_m          (same luck, different decision)
- independent difference alt_{m+1} - base_m    (different luck, the usual comparison)
for the win and for the blinds cleared. Questions answered (takeover doc, 11-29 "运气占多大"):
1. how many times smaller the noise of a decision's measured effect is with the same luck;
2. how much of what happens after a build decision is luck at a fixed state;
3. whether the greedy move is measurably worse than the second choice, and how often.

Validation seeds only (index 64000 upwards by default; the test split is sealed). Nothing
here trains, and the policy never sees anything hidden: reseeding only changes the future.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for

# Build decisions: every legal move is one of these (jackdaw-env ActionType).
BUILD_KINDS = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22}
HAND_KINDS = {0, 1}
KIND_NAMES = {0: 'play', 1: 'discard', 2: 'select_blind', 3: 'skip_blind', 4: 'cash_out', 5: 'reroll',
              6: 'next_round', 7: 'skip_pack', 8: 'buy', 9: 'sell_joker', 10: 'sell_consumable',
              11: 'use_consumable', 12: 'redeem_voucher', 13: 'open_booster', 14: 'pick_pack_card',
              21: 'reroll_boss', 22: 'buy_and_use'}


def draw(text: str, n: int) -> int:
    """A deterministic draw in [0, n) from a text key."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) % n


def plan_for(deck: str, index: int) -> tuple[int, int]:
    """(blinds beaten at the branch, which eligible decision there: 1st, 2nd or 3rd)."""
    return draw(f'TWIN_ROUNDS/{deck}/{index}', 12), 1 + draw(f'TWIN_ORDINAL/{deck}/{index}', 3)


def salt_for(deck: str, index: int, world: int) -> int:
    return draw(f'TWIN_SALT/{deck}/{index}/{world}', 1 << 62)


def eligible(kinds: np.ndarray, legal: np.ndarray) -> bool:
    """A build decision with a real choice: at least two legal moves, none a hand play."""
    k = kinds[legal]
    return len(k) >= 2 and not any(int(x) in HAND_KINDS for x in k) and all(int(x) in BUILD_KINDS for x in k)


def summarize(groups: list[dict], worlds: int) -> dict:
    """Coupled against independent differences, from the groups that branched cleanly."""
    done = [g for g in groups if g.get('branched') and not g.get('diverged') and g.get('complete')]
    out = dict(groups=len(groups), branched=sum(bool(g.get('branched')) for g in groups),
               diverged=sum(bool(g.get('diverged')) for g in groups), used=len(done), worlds=worlds)
    if len(done) < 2:
        return out
    roll = (np.arange(worlds) + 1) % worlds
    for metric in ('won', 'stage'):
        base = np.array([[float(x[metric]) for x in g['base']] for g in done])
        alt = np.array([[float(x[metric]) for x in g['alt']] for g in done])
        coupled, independent = alt - base, alt[:, roll] - base
        var_c, var_i = coupled.var(1, ddof=1).mean(), independent.var(1, ddof=1).mean()
        luck = base.var(1, ddof=1).mean()
        total = base.reshape(-1).var(ddof=1)
        effect = coupled.mean(1)                                   # per decision: alt - greedy
        rng = np.random.default_rng(0)
        boot = [effect[rng.integers(0, len(effect), len(effect))].mean() for _ in range(2000)]
        out[metric] = dict(
            noise_coupled=float(var_c), noise_independent=float(var_i),
            noise_ratio=float(var_i / var_c) if var_c > 0 else None,
            same_result_coupled=float((coupled == 0).mean()), same_result_independent=float((independent == 0).mean()),
            luck_share_after_the_decision=float(luck / total) if total > 0 else None,
            second_choice_minus_greedy=float(effect.mean()),
            interval=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            second_choice_better_in_every_world=int(((coupled >= 0).all(1) & (coupled > 0).any(1)).sum()),
            greedy_better_in_every_world=int(((coupled <= 0).all(1) & (coupled < 0).any(1)).sum()),
            no_difference_in_any_world=int((coupled == 0).all(1).sum()))
    # Does the critic know which build choice is better? Its difference (second choice minus
    # greedy) at the next decision, against the twins' measured difference in the same worlds.
    audited = [g for g in done if g.get('critic')]
    if len(audited) >= 3:
        critic_win = np.array([np.mean(g['critic']['alt_win']) - np.mean(g['critic']['base_win']) for g in audited])
        critic_value = np.array([np.mean(g['critic']['alt_value']) - np.mean(g['critic']['base_value']) for g in audited])
        twin_win = np.array([np.mean([a['won'] - b['won'] for a, b in zip(g['alt'], g['base'])]) for g in audited])
        twin_stage = np.array([np.mean([a['stage'] - b['stage'] for a, b in zip(g['alt'], g['base'])]) for g in audited])

        def corr(x, y):
            return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
        decided = twin_stage != 0
        out['critic'] = dict(
            groups=len(audited),
            win_head_vs_twin_wins=corr(critic_win, twin_win), value_vs_twin_stage=corr(critic_value, twin_stage),
            sign_agreement_on_stage=float((np.sign(critic_value[decided]) == np.sign(twin_stage[decided])).mean())
            if decided.any() else None,
            mean_abs_critic_win_difference=float(np.abs(critic_win).mean()),
            mean_abs_twin_win_difference=float(np.abs(twin_win).mean()))
    by = {}
    for g in done:
        key = f"{KIND_NAMES.get(g['greedy_kind'], g['greedy_kind'])} -> {KIND_NAMES.get(g['alt_kind'], g['alt_kind'])}"
        d = np.mean([a['stage'] - b['stage'] for a, b in zip(g['alt'], g['base'])])
        by.setdefault(key, []).append(float(d))
    out['by_kinds'] = {k: dict(n=len(v), stage_effect=float(np.mean(v))) for k, v in
                       sorted(by.items(), key=lambda kv: -len(kv[1]))}
    return out


def realign_salt(deck: str, index: int, world: int, rounds: int) -> int:
    """The luck of world ``world`` from blind ``rounds`` on, the same in both twins."""
    return draw(f'TWIN_REALIGN/{deck}/{index}/{world}/{rounds}', 1 << 62)


def run_batch(model, device, cfg, games, worlds, threads, plans=None, realign=False):
    """Play one batch of games (each 2 x worlds lanes); returns one record per game.

    ``plans`` (one (blinds beaten, ordinal) per game) replaces the drawn branch points.
    ``realign``: after the branch, each lane gets fresh luck again whenever it has beaten one
    more blind, keyed by its world and the number of blinds beaten, so the two twins of a world
    draw the same luck for the same blind even when their draws have run apart (luck keyed by
    event rather than by draw order)."""
    import torch
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import to_tensors

    native_cfg = cfg.get('env', {})
    k = int(native_cfg.get('candidates', cfg.get('candidates', 64)))
    budget = int(native_cfg.get('preview_budget', cfg.get('preview_budget', 16)))
    max_steps = int(native_cfg.get('max_steps', cfg.get('max_steps', 1500)))
    width = 2 * worlds
    n = width * len(games)
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[8], decks=list(DECKS),
                    max_steps=max_steps, candidates=k, preview_budget=budget,
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg))
    seeds, publics, decks = [], [], []
    for deck, index in games:
        seeds += [seed_for('validation', deck, 8, index)] * width
        publics += [public_seed_for('validation', deck, 8, index)] * width
        decks += [deck] * width
    packet = env.reset_fixed(seeds, [8] * n, decks, public_seeds=publics)
    records = []
    for j, (deck, index) in enumerate(games):
        rounds, ordinal = plans[j] if plans is not None else plan_for(deck, index)
        records.append(dict(deck=deck, index=index, rounds=rounds, ordinal=ordinal, seen=0, branched=False,
                            diverged=False, base=[None] * worlds, alt=[None] * worlds))
    finished = np.zeros(n, dtype=bool)
    last_rounds = np.full(n, -1)
    steps = 0
    while not finished.all():
        steps += 1
        if steps > max_steps + 2:
            raise RuntimeError('a twin lane did not end')
        with torch.inference_mode():
            logits, value, win = model(to_tensors(packet, device))
        logits = logits.float().cpu().numpy()
        value, win = value.float().cpu().numpy(), 1 / (1 + np.exp(-win.float().cpu().numpy()))
        # The critic's view of each branch: its value and win estimate at the first decision
        # after the branch (per lane, so per world), to set against what the twins then did.
        for g, rec in enumerate(records):
            if rec['branched'] and 'critic' not in rec and rec['step'] == steps - 1:
                lanes = np.arange(g * width, (g + 1) * width)
                if not finished[lanes].any():
                    rec['critic'] = dict(base_value=value[lanes[:worlds]].tolist(), alt_value=value[lanes[worlds:]].tolist(),
                                         base_win=win[lanes[:worlds]].tolist(), alt_win=win[lanes[worlds:]].tolist())
        mask = np.asarray(packet['mask'], bool)
        logits = np.where(mask, logits, -np.inf)
        actions = logits.argmax(-1)
        cand, meta = np.asarray(packet['candidates']), np.asarray(packet['meta'])
        if realign:
            for g, rec in enumerate(records):
                if not rec['branched']:
                    continue
                for slot in range(width):
                    lane = g * width + slot
                    r = int(meta[lane, 4])
                    if not finished[lane] and r != last_rounds[lane]:
                        if last_rounds[lane] >= 0:          # not at the branch itself
                            env.reseed(lane, realign_salt(rec['deck'], rec['index'], slot % worlds, r))
                        last_rounds[lane] = r
        for g, rec in enumerate(records):
            lanes = np.arange(g * width, (g + 1) * width)
            if rec['branched'] or finished[lanes].any():
                continue
            if (actions[lanes] != actions[lanes[0]]).any():   # the twins must be alike until here
                rec['diverged'] = True
                continue
            i = lanes[0]
            if int(meta[i, 4]) != rec['rounds'] or not eligible(cand[i, :, 0], mask[i]):
                continue
            rec['seen'] += 1
            if rec['seen'] < rec['ordinal']:
                continue
            greedy = int(actions[i])
            rest = logits[i].copy()
            rest[greedy] = -np.inf
            alt = int(rest.argmax())
            legal = logits[i][mask[i]]
            p = np.exp(legal - legal.max())
            p /= p.sum()
            order = np.sort(p)[::-1]
            rec.update(branched=True, step=steps, ante=int(meta[i, 3]), dollars=float(meta[i, 5]),
                       greedy_kind=int(cand[i, greedy, 0]), alt_kind=int(cand[i, alt, 0]),
                       p_greedy=float(order[0]), p_alt=float(order[1]), legal=int(mask[i].sum()))
            for m in range(worlds):
                salt = salt_for(deck=rec['deck'], index=rec['index'], world=m)
                env.reseed(int(lanes[m]), salt)
                env.reseed(int(lanes[worlds + m]), salt)
                actions[lanes[worlds + m]] = alt
        packet = env.step(actions)
        for episode in packet.get('episodes', []):
            lane = int(episode['env'])
            if finished[lane]:
                continue
            finished[lane] = True
            g, slot = divmod(lane, width)
            role, m = ('base', slot) if slot < worlds else ('alt', slot - worlds)
            records[g][role][m] = dict(won=int(bool(episode.get('won'))), stage=float(episode.get('furthest_cleared', 0)),
                                       reason=episode.get('reason'), truncated=bool(episode.get('truncated', False)))
    for rec in records:
        rec['complete'] = all(x is not None for x in rec['base'] + rec['alt'])
    if hasattr(env, 'close'):
        env.close()
    return records, steps


def main(argv=None) -> int:
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--games-per-deck', type=int, default=16)
    parser.add_argument('--worlds', type=int, default=8)
    parser.add_argument('--lanes', type=int, default=1024, help='lanes per batch (2 x worlds per game)')
    parser.add_argument('--index-start', type=int, default=64000)
    parser.add_argument('--decks', nargs='*', default=list(DECKS))
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--realign', action='store_true',
                        help='after the branch, key the luck by world and blinds beaten (see run_batch)')
    args = parser.parse_args(argv)
    if args.index_start + args.games_per_deck > 70000:
        raise SystemExit('the test split (index 70000 upwards) is sealed')
    if args.worlds < 2:
        raise SystemExit('at least two worlds are needed')
    torch.set_num_threads(1)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    model, state = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    cfg = state.get('config', {})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    games = [(deck, args.index_start + i) for i in range(args.games_per_deck) for deck in args.decks]
    per_batch = max(1, args.lanes // (2 * args.worlds))
    started = time.perf_counter()
    groups = []
    with (out / 'twins.jsonl').open('w', encoding='utf-8') as f:
        for start in range(0, len(games), per_batch):
            records, steps = run_batch(model, device, cfg, games[start:start + per_batch], args.worlds, args.threads,
                                       realign=args.realign)
            for rec in records:
                f.write(json.dumps(rec) + '\n')
            f.flush()
            groups += records
            print(json.dumps(dict(batch=start // per_batch, games=len(records), steps=steps,
                                  seconds=round(time.perf_counter() - started))), flush=True)
    summary = summarize(groups, args.worlds)
    summary.update(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                   index_start=args.index_start, games_per_deck=args.games_per_deck, decks=args.decks, realign=args.realign,
                   seconds=round(time.perf_counter() - started))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
