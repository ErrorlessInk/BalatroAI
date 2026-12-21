"""A recorded run of the final model over the validation games: which jokers it holds, which hands
it plays, where it dies, and what its win head says along the way. CPU only (the network in NumPy).

    python -m balatro_ai.experiments.final_record --weights runs/search/weights/u3496.npz
        --out runs/final-record/u3496/b_red --decks b_red [--index-start 60000] [--games-per-deck 600]
    python -m balatro_ai.experiments.final_record --report runs/final-record/u3496
        --compare-rows runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl --expect 9000
        --save runs/final-record/u3496/summary.json

With ``--ban <joker keys>`` the named jokers never appear in any pool of these games (the engine's
``banned_jokers`` option, in ``runtime/native-v8p6ban`` and later; the model is not told). Such a
record goes into a folder of its own, every row names the ban, and the report counts the banned
jokers that were seen all the same, which should be none. Its games differ from the stored scoring
by design.

Play is greedy, as in scoring, on validation identities only (60000 to 69999). This program has no
way to play the test split. Reading the public view does not change a game: the report counts the
games whose result differs from the stored scoring (``--compare-rows``), and that count should be 0.

What one game's row holds, next to the scorer's own fields:

  blinds         every blind entered, in order: ante, slot (Small, Big, Boss), round, the blind's key
                 and requirement, the jokers held on entering it (keys and editions), money, hands and
                 discards, hand levels above 1, vouchers, blinds skipped so far, and the win head's
                 logit and the value head's number at that moment
  plays          how many times each poker hand was played, by the engine's own count at the game's
                 last decision (so the play that ends the game is not in it)
  final_jokers   the jokers held at the game's last decision
  banned         the jokers kept out of this game's pools (empty in the plain record)
  offers         every joker shown in a shop slot or in an opened pack, once per card:
                 [ante, round, 'shop' or 'pack', key, cost]
  joker_events   every joker that came into the hand or left it, in order:
                 [ante, round, phase, 'gained' or 'lost', key, whether that card had been offered];
                 a joker gained without an offer was made by another card (Riff-Raff at the start
                 of a blind, Judgement, Wraith, The Soul and the like); 'lost' covers selling,
                 destruction and food jokers running out alike
  hand_column_differs  plays whose hand type in the candidate row (column 17) was not the hand the
                 engine then counted; an audit of that input column, not used by any table

A joker that a boss blind turns face down has no key in the public view; its entry then lists the
jokers as they were last seen face up (the same jokers: none can be bought inside a blind) and is
marked ``hidden``.

``decisions.<chunk>.npz`` holds one entry per decision: the game (its row number in the chunk's
file), ante, phase, the kind of the chosen move, the win head's logit and the value.

The round in ``offers`` and ``joker_events`` is the number of the last blind entered, so an entry with
a round below a blind's own round happened before that blind was entered.

The tables (``--report``) are associations. A game that is going well buys more and lives longer, so
"games holding joker X at the start of ante N won more often" does not say that X made them win;
each ante's table is restricted to the games that reached that ante, which removes only part of it.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

# The engine's hand types in its own order; a play candidate's column 17 is 12 minus that index.
HAND_NAMES = ['Flush Five', 'Flush House', 'Five of a Kind', 'Straight Flush', 'Four of a Kind', 'Full House',
              'Flush', 'Straight', 'Three of a Kind', 'Two Pair', 'Pair', 'High Card']
PLAY, PHASE_BLIND = 0, 1


def record(policy, config, games, *, threads, banned=()):
    """Play ``games`` greedily, with the ``banned`` jokers out of every pool, and record them; returns
    (rows, per-decision arrays, seconds)."""
    import balatro_ai.env as env_module
    from balatro_ai.experiments.ban_probe import env_options
    from balatro_ai.planning.worlds import yield_if_memory_is_short

    n, banned = len(games), sorted(banned)
    env = env_module.NativeEnv(num_envs=n, seed=880301, **env_options(config, threads, banned))
    packet = env.reset_fixed([g['seed'] for g in games], [g['stake'] for g in games], [g['deck'] for g in games],
                             public_seeds=[g['public_seed'] for g in games])
    finished = np.zeros(n, bool)
    rows = [None] * n
    counts = np.zeros(n, np.int64)
    blinds = [[] for _ in range(n)]
    current = [None] * n
    played = [{} for _ in range(n)]          # the engine's count of hands played, at the last decision
    pending = [None] * n                     # the hand type the candidate row gave for a play just made
    differs = np.zeros(n, np.int64)
    seen = [([], []) for _ in range(n)]      # jokers and editions as last seen face up
    offered = [{} for _ in range(n)]         # cards shown in shop slots and opened packs: id -> key
    offers = [[] for _ in range(n)]
    holding = [{} for _ in range(n)]         # jokers in the hand: id -> key (None while never seen face up)
    events = [[] for _ in range(n)]
    unnamed = [{} for _ in range(n)]         # events of jokers gained face down, to be named when seen
    log = {k: [] for k in ('game', 'ante', 'phase', 'kind', 'win_logit', 'value')}
    started = time.perf_counter()
    limit = 2 * int(config.get('max_steps', 1500)) + 2
    for _ in range(limit):
        if finished.all():
            break
        live = ~finished
        yield_if_memory_is_short()
        logits, value, win = policy(packet, np.flatnonzero(live))
        # The same choice as the scorer's greedy play (planner_eval.play without a planner).
        actions = np.where(live, np.where(np.isfinite(logits).any(1), logits.argmax(1), 0), 0)
        actions[~live] = np.asarray(packet['mask'], bool)[~live].argmax(1)
        candidates, meta = np.asarray(packet['candidates']), np.asarray(packet['meta'])
        for i in np.flatnonzero(live):
            phase, chosen = int(meta[i, 0]), candidates[i, actions[i]]
            kind = int(chosen[0])
            view = env.inspect(int(i))['view']
            count = {k: h['played'] for k, h in view['hands'].items() if h['played']}
            if pending[i] is not None:
                differs[i] += [k for k in count if count[k] > played[i].get(k, 0)] != [pending[i]]
            played[i] = count
            pending[i] = HAND_NAMES[12 - int(chosen[17])] if kind == PLAY and 1 <= int(chosen[17]) <= 12 else None
            keys = [j['key'] for j in view['jokers']]
            hidden = any(k is None for k in keys)
            if not hidden:
                seen[i] = (keys, [j.get('edition') for j in view['jokers']])
            at = [view['game']['ante'], view['game']['round']]
            for where, cards in (('shop', (view.get('shop') or {}).get('jokers') or ()),
                                 ('pack', (view.get('pack') or {}).get('cards') or ())):
                for card in cards:
                    key = card.get('key')
                    if key and key.startswith('j_') and card['id'] not in offered[i]:
                        offered[i][card['id']] = key
                        offers[i].append(at + [where, key, int(card.get('cost') or 0)])
            now = {j.get('id'): j['key'] for j in view['jokers']}
            if None not in now:
                for ident, key in now.items():
                    if ident not in holding[i]:
                        event = at + [view.get('phase'), 'gained', key, ident in offered[i]]
                        events[i].append(event)
                        holding[i][ident] = key
                        if key is None:
                            unnamed[i][ident] = event
                    elif key is not None and holding[i][ident] is None:
                        holding[i][ident] = key
                        unnamed[i].pop(ident)[4] = key
                for ident in [x for x in holding[i] if x not in now]:
                    events[i].append(at + [view.get('phase'), 'lost', holding[i].pop(ident), False])
            if phase == PHASE_BLIND:
                game, now = view['game'], view['current_round']
                key = (game['ante'], game['blind_on_deck'], game['round'])
                if key != current[i]:
                    current[i] = key
                    blind = view.get('blind') or {}
                    blinds[i].append(dict(
                        ante=game['ante'], slot=game['blind_on_deck'], round=game['round'], blind=blind.get('key'),
                        need=blind.get('chips'), jokers=list(seen[i][0]), editions=list(seen[i][1]), hidden=hidden,
                        money=game['dollars'], hands=now['hands_left'], discards=now['discards_left'],
                        levels={k: h['level'] for k, h in view['hands'].items() if h['level'] > 1},
                        vouchers=view.get('vouchers') or [], skips=game.get('skips', 0),
                        win_logit=float(win[i]), value=float(value[i])))
            log['game'].append(i)
            log['ante'].append(int(meta[i, 3]))
            log['phase'].append(phase)
            log['kind'].append(kind)
            log['win_logit'].append(float(win[i]))
            log['value'].append(float(value[i]))
        counts[live] += 1
        packet = env.step(np.asarray(actions).tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if finished[i]:
                continue
            finished[i] = True
            rows[i] = dict(episode, **games[i], decisions=int(counts[i]), blinds=blinds[i], plays=played[i],
                           final_jokers=list(seen[i][0]), hand_column_differs=int(differs[i]),
                           offers=offers[i], joker_events=events[i], banned=banned)
    if not finished.all():
        raise RuntimeError('a game did not finish')
    decisions = dict(game=np.asarray(log['game'], np.int32), ante=np.asarray(log['ante'], np.int16),
                     phase=np.asarray(log['phase'], np.int8), kind=np.asarray(log['kind'], np.int8),
                     win_logit=np.asarray(log['win_logit'], np.float32), value=np.asarray(log['value'], np.float32))
    return rows, decisions, time.perf_counter() - started


def joker_table(rows, antes=(2, 3, 4, 5, 6, 7, 8)):
    """Per ante N, over the games that entered a blind of ante N: for every joker, the games and wins
    with it and without it at the first blind entered in that ante, and the difference of win rates."""
    out = {}
    for ante in antes:
        reached = [(r, next(b for b in r['blinds'] if b['ante'] == ante)) for r in rows
                   if any(b['ante'] == ante for b in r['blinds'])]
        games, wins = len(reached), sum(bool(r['won']) for r, _ in reached)
        held = collections.defaultdict(lambda: [0, 0])
        for r, b in reached:
            for key in set(b['jokers']):
                held[key][0] += 1
                held[key][1] += int(bool(r['won']))
        jokers = {}
        for key, (with_games, with_wins) in held.items():
            without_games, without_wins = games - with_games, wins - with_wins
            jokers[key] = dict(with_games=with_games, with_wins=with_wins, without_games=without_games,
                               without_wins=without_wins,
                               difference=(with_wins / with_games - without_wins / without_games) if without_games else None)
        out[str(ante)] = dict(games=games, wins=wins, jokers=jokers)
    return out


def offer_table(rows, antes=(2, 3, 4, 5, 6)):
    """Per ante N, over the games that entered a blind of ante N: for every joker, the games and wins in
    which, before that first blind of ante N, it had been in the hand at some time (taken), had been
    shown in a shop slot or an opened pack but never held (offered_not_taken), or neither (never_offered)."""
    out = {}
    for ante in antes:
        reached = [(r, next(b for b in r['blinds'] if b['ante'] == ante)) for r in rows
                   if any(b['ante'] == ante for b in r['blinds'])]
        games, wins = len(reached), sum(bool(r['won']) for r, _ in reached)
        count = collections.defaultdict(lambda: dict(taken=[0, 0], offered_not_taken=[0, 0]))
        for r, b in reached:
            taken = {e[4] for e in r['joker_events'] if e[3] == 'gained' and e[1] < b['round'] and e[4]}
            passed = {o[3] for o in r['offers'] if o[1] < b['round']} - taken
            for name, keys in (('taken', taken), ('offered_not_taken', passed)):
                for key in keys:
                    count[key][name][0] += 1
                    count[key][name][1] += int(bool(r['won']))
        jokers = {}
        for key, c in count.items():
            groups = dict(c, never_offered=[games - c['taken'][0] - c['offered_not_taken'][0],
                                            wins - c['taken'][1] - c['offered_not_taken'][1]])
            jokers[key] = {name: dict(games=g, wins=w) for name, (g, w) in groups.items()}
        out[str(ante)] = dict(games=games, wins=wins, jokers=jokers)
    return out


def hand_routes(rows):
    """Games grouped by their most played hand, and by whether Pair is at least half of their plays."""
    by_main = collections.defaultdict(lambda: dict(games=0, wins=0))
    pair = dict(at_least_half=dict(games=0, wins=0), below_half=dict(games=0, wins=0))
    total = collections.Counter()
    empty = 0
    for r in rows:
        plays = {k: v for k, v in r['plays'].items() if v}
        if not plays:
            empty += 1
            continue
        total.update(plays)
        count = sum(plays.values())
        main = min(plays, key=lambda k: (-plays[k], HAND_NAMES.index(k)))     # ties go to the higher hand
        group = pair['at_least_half' if 2 * plays.get('Pair', 0) >= count else 'below_half']
        for target in (by_main[main], group):
            target['games'] += 1
            target['wins'] += int(bool(r['won']))
    plays_total = sum(total.values())
    return dict(by_main_hand=dict(by_main), pair_share=pair, games_without_plays=empty,
                plays_share={k: v / plays_total for k, v in total.items()} if plays_total else {})


def death_table(rows):
    """Where the lost games end: by ante and slot, by the blind's key, and by deck and ante."""
    lost = [r for r in rows if not r['won'] and r['blinds']]
    by_slot, by_blind = collections.Counter(), collections.Counter()
    by_deck = collections.defaultdict(collections.Counter)
    for r in lost:
        last = r['blinds'][-1]
        by_slot[f"{last['ante']}/{last['slot']}"] += 1
        by_blind[last['blind']] += 1
        by_deck[r['deck']][str(last['ante'])] += 1
    return dict(lost=len(lost), by_ante_slot=dict(by_slot), by_blind=dict(by_blind),
                by_deck_ante={d: dict(c) for d, c in by_deck.items()})


def banned_seen(rows):
    """Offers and gains of jokers that the game's own ban should have kept out."""
    return sum(o[3] in r['banned'] for r in rows for o in r['offers']) + sum(
        e[3] == 'gained' and e[4] in r['banned'] for r in rows for e in r['joker_events'])


def read_run(folder):
    """All rows of a recorded run (one folder per deck) and its decisions with a run-wide game number."""
    rows, parts, offset = [], collections.defaultdict(list), 0
    for path in sorted(Path(folder).glob('*/games.*.jsonl')):
        chunk = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        data = np.load(path.with_name(path.name.replace('games.', 'decisions.').replace('.jsonl', '.npz')))
        for key in data.files:
            parts[key].append(data[key] + offset if key == 'game' else data[key])
        rows += chunk
        offset += len(chunk)
    return rows, {k: np.concatenate(v) for k, v in parts.items()}


def report(folder, compare_rows=None, expect=None):
    from balatro_ai.experiments.outcome_calibration import analyse
    from balatro_ai.experiments.planner_eval import differences, stored_rows

    rows, decisions = read_run(folder)
    keys = [r['index_key'] for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit('a game is recorded twice')
    if expect and len(rows) != expect:
        raise SystemExit(f'the run holds {len(rows)} games, not {expect}: it is not complete')
    if {r.get('split') for r in rows} != {'validation'}:
        raise SystemExit('the run holds games that are not validation games')
    wins = sum(bool(r['won']) for r in rows)
    out = dict(games=len(rows), wins=wins, decks=sorted({r['deck'] for r in rows}),
               mean_blinds=float(np.mean([r['furthest_cleared'] for r in rows])),
               plays=int(sum(sum(r['plays'].values()) for r in rows)),
               hand_column_differs=int(sum(r['hand_column_differs'] for r in rows)))
    if compare_rows:
        differ = differences(rows, stored_rows(compare_rows))
        out['differs_from_stored'] = dict(games=len(rows), different=len(differ), keys=differ[:50])
    out['jokers'] = joker_table(rows)
    if not all('offers' in r and 'joker_events' in r for r in rows):
        raise SystemExit('the run was recorded before the offer log existed: record it again in a new folder')
    out['offers'] = offer_table(rows)
    bans = {tuple(r.get('banned') or ()) for r in rows}
    if len(bans) != 1:
        raise SystemExit('the run holds games recorded under different bans')
    out['banned'] = list(bans.pop())
    out['banned_seen'] = banned_seen(rows) if out['banned'] else 0
    final = collections.Counter(j for r in rows if r['won'] for j in set(r['final_jokers']))
    out['final_jokers_in_wins'] = dict(wins=wins, held={k: v for k, v in final.most_common()})
    out['hands'] = hand_routes(rows)
    out['deaths'] = death_table(rows)
    out['calibration'] = analyse(decisions['game'], decisions['win_logit'], decisions['ante'], decisions['kind'],
                                 np.array([bool(r['won']) for r in rows]))
    entries = [(b['ante'], b['win_logit'], bool(r['won'])) for r in rows for b in r['blinds']]
    at_entry = {}
    for ante in sorted({a for a, _, _ in entries}):
        logit = np.array([x for a, x, _ in entries if a == ante], float)
        won = np.array([w for a, _, w in entries if a == ante], float)
        at_entry[str(ante)] = dict(blinds=int(len(logit)), predicted=float((1 / (1 + np.exp(-logit))).mean()),
                                   actual=float(won.mean()))
    out['win_head_at_blind_entry'] = at_entry
    return out


def show(out):
    print(f"{out['games']} validation games, {out['wins']} won ({100 * out['wins'] / max(out['games'], 1):.2f}%), "
          f"{out['mean_blinds']:.2f} blinds; the candidate row's hand type was not the hand the engine counted in "
          f"{out['hand_column_differs']} of {out['plays']} plays")
    if out['banned']:
        print(f"jokers banned from every pool: {', '.join(out['banned'])}; offers and gains of them all the same: {out['banned_seen']}")
    if 'differs_from_stored' in out:
        print(f"games that differ from the stored scoring: {out['differs_from_stored']['different']} of {out['games']}"
              + (' (a record with a ban equals only a scoring played under the same ban)' if out['banned'] else ''))
    for ante in ('2', '4', '6'):
        table = out['jokers'].get(ante)
        if not table or not table['games']:
            continue
        print(f"jokers held at the start of ante {ante} ({table['games']} games reached it, {table['wins']} won); "
              'with: games, win %; without: win %; difference in points (association only)')
        common = sorted((j for j in table['jokers'].items() if j[1]['with_games'] >= 50 and j[1]['without_games']),
                        key=lambda j: -j[1]['difference'])
        for key, j in common[:12] + common[-5:]:
            print(f"   {key:22s} {j['with_games']:5d} {100 * j['with_wins'] / j['with_games']:5.1f} | "
                  f"{100 * j['without_wins'] / j['without_games']:5.1f} | {100 * j['difference']:+6.1f}")
    held = out['final_jokers_in_wins']
    print('jokers in the final build of won games (share of wins): ' + ', '.join(
        f"{k} {100 * v / max(held['wins'], 1):.0f}%" for k, v in list(held['held'].items())[:12]))
    for ante in ('3', '5'):
        table = out['offers'].get(ante)
        if not table or not table['games']:
            continue
        print(f"before the first blind of ante {ante} ({table['games']} games reached it, "
              f"{100 * table['wins'] / table['games']:.1f}% won): games and win % when the joker was never offered | "
              'offered, never held | held at some time (association only)')
        for key in list(held['held'])[:10]:
            j = table['jokers'].get(key)
            if j:
                print(f"   {key:22s} " + ' | '.join(
                    f"{j[g]['games']:5d} {100 * j[g]['wins'] / max(j[g]['games'], 1):5.1f}"
                    for g in ('never_offered', 'offered_not_taken', 'taken')))
    hands = out['hands']
    print('games by most played hand (games, win %): ' + '; '.join(
        f"{k} {v['games']} {100 * v['wins'] / v['games']:.1f}" for k, v in sorted(hands['by_main_hand'].items(), key=lambda kv: -kv[1]['games'])))
    for name, label in (('at_least_half', 'Pair at least half of the plays'), ('below_half', 'Pair under half')):
        g = hands['pair_share'][name]
        print(f"   {label}: {g['games']} games, {100 * g['wins'] / max(g['games'], 1):.1f}% won")
    deaths = out['deaths']
    print(f"lost games: {deaths['lost']}; ended in (ante/slot): " + ', '.join(
        f'{k} {v}' for k, v in sorted(deaths['by_ante_slot'].items(), key=lambda kv: -kv[1])[:12]))
    print('   by blind: ' + ', '.join(f'{k} {v}' for k, v in sorted(deaths['by_blind'].items(), key=lambda kv: -kv[1])[:12]))
    cal = out['calibration']
    overall = cal['overall']
    print(f"win head over all decisions: says {100 * overall['mean_predicted']:.1f}%, happens {100 * overall['actual']:.1f}%; "
          f"AUC {overall['auc'] if overall['auc'] is None else round(overall['auc'], 3)}; calibration gap {100 * overall['calibration_gap']:.2f} points; Brier {overall['brier']:.4f}")
    print('   by ante (decisions: says %, happens %): ' + '; '.join(
        f"{a} {100 * v['predicted']:.1f} {100 * v['actual']:.1f}" for a, v in cal['by_ante'].items()))
    if 'refit' in cal:
        print(f"   two-number refit on half of the games, checked on the other half: gap "
              f"{100 * cal['refit']['held_out_before']['calibration_gap']:.2f} -> {100 * cal['refit']['held_out_after']['calibration_gap']:.2f} points")


def main(argv=None):
    from balatro_ai.experiments.planner_eval import check_split, identities

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', help='weights exported by planning.numpy_policy')
    parser.add_argument('--out', help='output folder of this process (one per deck)')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--games-per-deck', type=int, default=600)
    parser.add_argument('--chunk', type=int, default=100, help='identities per deck played at once')
    parser.add_argument('--decks', nargs='*')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--forward-chunk', type=int, default=64, help='network rows per forward pass (memory)')
    parser.add_argument('--min-free-gb', type=float, default=3.)
    parser.add_argument('--ban', nargs='*', default=[], help='joker keys kept out of every pool of these games')
    parser.add_argument('--report', help='a recorded run (the folder above the deck folders): print and save its tables')
    parser.add_argument('--compare-rows', help='with --report: a stored scoring file of the same games')
    parser.add_argument('--expect', type=int, help='with --report: the number of games a complete run holds')
    parser.add_argument('--save', help='with --report: where the tables go as JSON')
    args = parser.parse_args(argv)
    if args.report:
        out = report(args.report, args.compare_rows, args.expect)
        show(out)
        if args.save:
            Path(args.save).write_text(json.dumps(out, indent=1), encoding='utf-8')
        return 0
    if not args.weights or not args.out:
        parser.error('give --weights and --out (or --report)')
    refusal = check_split('validation', False, args.index_start, args.games_per_deck)
    if refusal:
        parser.error(refusal)
    banned = sorted(set(args.ban))
    if any(not key.startswith('j_') for key in banned):
        parser.error('--ban takes joker keys (j_...)')
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.planning.courtesy import below_normal
    from balatro_ai.planning.numpy_policy import NumpyPolicy
    from balatro_ai.planning.worlds import free_commit_gb

    free = free_commit_gb()
    if free is not None and free < args.min_free_gb:
        raise SystemExit(f'only {free:.1f} GB of commit memory free (need {args.min_free_gb}): not starting')
    below_normal()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = NumpyPolicy.load(args.weights, chunk=args.forward_chunk)
    decks = args.decks or list(DECKS)
    done = wins = 0
    for start in range(0, args.games_per_deck, args.chunk):
        games = identities(min(args.chunk, args.games_per_deck - start), args.index_start + start, decks)
        tag = f'{args.index_start + start}-{len(games) // len(decks)}'
        path = out / f'games.{tag}.jsonl'
        if path.exists():
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            if any((r.get('banned') or []) != banned for r in rows):
                raise SystemExit(f'{path} was recorded under another ban: use a folder of its own')
        else:
            rows, decisions, took = record(policy, policy.config, games, threads=args.threads, banned=banned)
            np.savez_compressed(out / f'decisions.{tag}.npz', **decisions)
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')     # written last: it marks the chunk done
            print(f'{tag}: {len(rows)} games in {took:.0f} s', flush=True)
        done += len(rows)
        wins += sum(bool(r['won']) for r in rows)
    print(f'{done} games recorded, {wins} won', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
