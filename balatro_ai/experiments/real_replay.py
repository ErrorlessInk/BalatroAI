"""Watch our model play in the real Balatro: play runs on the engine with a checkpoint (greedy, public
information only, the trained native options) and write each as a replay for the in-game Replay Viewer
(the Steamodded mod in Forkei/BalatroAI's ``replay_mod``, format ``balatro-replay/2``).

    python -m balatro_ai.experiments.real_replay --checkpoint ck.pt --seeds QW3RTY12 --stake 8 [--install]

How a run becomes a replay:

* The native module records every engine action applied to the real run (``set_tape``, native-v8n or
  later): the model's own decisions and the automatic ones (the joker order's drags).
* The actions are replayed on the upstream Jackdaw engine (the ``jackdaw`` package, unpatched), which
  turns each into its BalatroBot request (``Game.bot_request``): ``select``, ``play {cards}``, ``buy
  {card}``, ``rearrange {jokers}`` ... the vocabulary the mod applies through the game's own functions.
  The replayed run must end as the native one did, or no replay is written.
* One move per decision. The joker drags (the automatic joker order after a decision, the order set right
  before a play, a Ceremonial Dagger set-up) open the NEXT move, as ``rearrange`` calls before its own
  call. The mod applies a move's calls in one frame and waits for the game only between moves, so a
  re-order written behind a buy, a pack pick or a sale reached the joker row before the game had moved the
  card ("rearrange: a permutation of 5 for 4 cards": the viewer paused there), and one behind a play or a
  discard re-ordered the jokers before the game scored it. In front of the next move the game has settled.
* ``check_moves`` then plays the moves as the mod applies them on Jackdaw's port of BalatroBot (each
  move's calls in order; what the bot refuses and vanilla allows, such as ``use`` inside a pack, as its
  engine action), and the run must end as the native one did.
* No position fingerprints and no snapshots are written: the mod then plays the run forward from the
  header's seed, deck and stake, and pauses only if the game refuses a move. That holds as long as the
  real game (with Steamodded) deals what Jackdaw deals; Jackdaw lists where Steamodded differs from the
  vanilla game (vendor/jackdaw/docs/live.md), and ``check_moves`` names the first move at which each of
  those differences can change this run (``live_risks`` in the header, printed). From such a move the real
  game may deal or score otherwise and the viewer may pause later on.
* S08 (Sigil, Grim, Familiar and Incantation roll suits in Steamodded's order, and Familiar and Incantation draw
  the suit before the rank) is not a risk when both engines can play it Steamodded's way: the native module
  (native-v8p6 or later, ``set_smods_s08``) and the jackdaw package (our build, ``runtime/jackdaw-s08`` on
  PYTHONPATH, ``Game.smods_s08``). Then both deal the real game's cards, the header says
  ``rules: {"S08": "steamodded"}`` and S08 is no longer listed. With only one of them it stays off on both, as
  before (``--vanilla-rolls`` turns it off too). The policy's inputs are the same either way.
* The header asks the mod for a profile with every joker and voucher unlocked (``unlock_mode: full``), the
  pools Jackdaw deals from; without it the mod keeps the player's own unlocks.
* Each decision carries the model's win probability (its win head, not calibrated) as the "AI value
  estimate" the mod shows on screen.

``--install`` copies the replay folders into the game's save folder (%AppData%/Balatro/BalatroReplays),
where the mod's list (F8 on the main menu) finds them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

SCHEMA = "balatro-replay/2"
STAKE_NAMES = ["WHITE", "RED", "GREEN", "BLACK", "BLUE", "PURPLE", "ORANGE", "GOLD"]
SUITS = {"H": "h", "D": "d", "S": "s", "C": "c"}  # ASCII: the game's pixel font has no suit glyphs
# Engine actions the BalatroBot port does not translate (sim-only there); the mod has calls for them.
SIM_ONLY = {"BuyAndUse": lambda a: ("buy_and_use", {"card": a[1]}), "RerollBoss": lambda a: ("reroll_boss", {})}


def card_name(c):
    """'H_K' -> 'Kh' (a playing card of the bot view), else the card's label."""
    key = c.get("key") or ""
    if len(key) >= 3 and key[1] == "_" and key[0] in SUITS:
        rank = key[2:].replace("T", "10")
        return rank + SUITS[key[0]]
    return c.get("label") or key


def area(view, name):
    a = view.get(name) or {}
    return a.get("cards") or [] if isinstance(a, dict) else a or []


def describe(action, view):
    """The move in words, from the bot view before it (English: the game's font has no CJK glyphs)."""
    kind = action[0]
    hand = area(view, "hand")
    if kind in ("PlayHand", "Discard"):
        cards = " ".join(card_name(hand[i]) for i in action[1] if i < len(hand))
        return ("plays " if kind == "PlayHand" else "discards ") + cards
    if kind == "SelectBlind":
        blinds = view.get("blinds") or {}
        cur = next((b for b in blinds.values() if b.get("status") in ("CURRENT", "SELECT")), None)
        return f"plays the {cur['name']} (needs {cur['score']:,})" if cur else "selects the blind"
    if kind == "SkipBlind":
        blinds = view.get("blinds") or {}
        cur = next((b for b in blinds.values() if b.get("status") in ("CURRENT", "SELECT")), None)
        return f"skips the blind for the {cur['tag_name']}" if cur else "skips the blind"
    if kind in ("BuyCard", "BuyAndUse"):
        shop = area(view, "shop")
        c = shop[action[1]] if action[1] < len(shop) else {}
        return ("buys and uses " if kind == "BuyAndUse" else "buys ") + f"{c.get('label', 'a card')} (${(c.get('cost') or {}).get('buy', '?')})"
    if kind == "RedeemVoucher":
        v = area(view, "vouchers")
        return f"redeems {v[action[1]].get('label', 'a voucher')}" if action[1] < len(v) else "redeems a voucher"
    if kind == "OpenBooster":
        p = area(view, "packs")
        return f"opens {p[action[1]].get('label', 'a pack')}" if action[1] < len(p) else "opens a pack"
    if kind == "SellCard":
        a = area(view, action[1])
        return f"sells {a[action[2]].get('label', 'a card')}" if action[2] < len(a) else "sells a card"
    if kind == "UseConsumable":
        a = area(view, "consumables")
        return f"uses {a[action[1]].get('label', 'a consumable')}" if action[1] < len(a) else "uses a consumable"
    if kind == "PickPackCard":
        a = area(view, "pack")
        return f"takes {a[action[1]].get('label', 'a card')} from the pack" if action[1] < len(a) else "takes a pack card"
    return {"SkipPack": "skips the pack", "CashOut": "cashes out", "NextRound": "leaves the shop",
            "Reroll": "rerolls the shop", "RerollBoss": "rerolls the boss",
            "SwapJokersLeft": "orders the jokers", "SwapJokersRight": "orders the jokers",
            "SwapHandLeft": "orders the hand", "SwapHandRight": "orders the hand",
            "SortHand": "sorts the hand"}.get(kind, kind)


KIND = {"SelectBlind": "select", "SkipBlind": "skip", "PlayHand": "play", "Discard": "discard", "BuyCard": "buy",
        "BuyAndUse": "buy_use", "RedeemVoucher": "buy", "OpenBooster": "open_pack", "SellCard": "sell",
        "UseConsumable": "use", "PickPackCard": "pick", "SkipPack": "skip_pack", "CashOut": "cash_out",
        "NextRound": "end_shop", "Reroll": "reroll", "RerollBoss": "reroll_boss", "SortHand": "rearrange",
        "SwapJokersLeft": "rearrange", "SwapJokersRight": "rearrange", "SwapHandLeft": "rearrange",
        "SwapHandRight": "rearrange"}


def upstream_won(view, win_ante=8):
    """Did the run end won, from the bot view? Like the game, Jackdaw sets ``won`` at the end of the
    final ante's boss round before it tests for game over, so a run lost to that boss reads won=True
    with state GAME_OVER (jackdaw-env's ``run_won`` makes the same correction)."""
    return bool(view.get('won')) and not (view.get('state') == 'GAME_OVER' and int(view.get('ante_num') or 0) == win_ante)


def is_drag(action):
    return action[0].startswith("Swap") or action[0] == "SortHand"


JOKER_DRAGS = ("SwapJokersLeft", "SwapJokersRight")


def is_joker_order(call):
    return call[0] == "rearrange" and "jokers" in (call[1] or {})


def smods_support():
    """(native module, jackdaw package): can each play S08 Steamodded's way?"""
    from jackdaw import _core

    from balatro_ai.env import NativeEnv

    return NativeEnv.has_smods_s08(), hasattr(_core.Game, 'smods_s08')


def choose_smods(native_ok, jackdaw_ok, vanilla=False):
    """S08 Steamodded's way only when both engines can (else they would deal different cards) and not refused."""
    return bool(native_ok and jackdaw_ok and not vanilla)


def require_mode(report, smods):
    """The tape must be replayed under the rolls it was played with."""
    played = bool(report.get('smods_s08'))
    if played != bool(smods):
        raise ValueError(f"the run was played with smods_s08={played}, the replay would use smods_s08={bool(smods)}")


def new_game(deck, stake, seed, smods=False):
    """A fresh run on the jackdaw package, S08 Steamodded's way when ``smods``."""
    from jackdaw.core.game import Game

    g = Game.new(deck, int(stake), seed)
    if smods:
        g._g.smods_s08 = True
    return g


def to_moves(seed, deck, stake, tape, values, smods=False):
    """Replay a tape on the upstream engine; returns (moves, end state, decisions) with each move's bot requests.
    Joker drags wait for the next move and go in front of its own call (the module docstring says why); joker drags
    after the last decision make a move of their own. A hand drag is a move of its own, as before. ``smods``: the
    run was played with S08 Steamodded's way (our jackdaw build)."""
    g = new_game(deck, stake, seed, smods)
    moves, decisions, pending = [], 0, []
    value = None
    for action in tape:
        text = json.dumps(action)
        view = g.bot_view()
        req = g._g.bot_translate(text)
        if req is None:
            if action[0] not in SIM_ONLY:
                raise ValueError(f"no request for {action}")
            method, params = SIM_ONLY[action[0]](action)
        else:
            method, params = req[0], (json.loads(req[1]) or {})
        ante = int(view.get("ante_num") or 0)
        blind = None
        if action[0] == "PlayHand":
            rnd = view.get("round") or {}
            blinds = view.get("blinds") or {}
            blind = next((b for b in blinds.values() if b.get("status") == "CURRENT"), None)
        g._g.step(text)
        after = g.bot_view()
        if action[0] in JOKER_DRAGS:
            pending.append([method, params])
            last_drag = action
            continue
        if not is_drag(action):
            value = values[decisions] if values is not None and decisions < len(values) else None
            decisions += 1
        else:
            value = None
        mv = {"i": len(moves) + 1, "kind": KIND.get(action[0], action[0]), "words": describe(action, view),
              "rpc": pending + [[method, params]], "ante": ante, "ante_after": int(after.get("ante_num") or 0),
              "money": int(view.get("money") or 0), "engine": action}
        pending = []
        if value is not None:
            mv["value"] = round(float(value), 4)
        if action[0] == "SelectBlind":
            cur = next((b for b in (view.get("blinds") or {}).values() if b.get("status") in ("CURRENT", "SELECT")), None)
            if cur:
                mv["ev"] = {"t": "blind_start", "name": cur["name"], "req": cur["score"], "boss": cur.get("type") == "BOSS"}
        if action[0] == "PlayHand" and blind is not None:
            last = g.last_play() if callable(getattr(g, "last_play", None)) else None
            score = (after.get("round") or {}).get("chips", 0) - (rnd.get("chips") or 0)
            cleared = after.get("state") in ("ROUND_EVAL", "SHOP") or int(after.get("ante_num") or 0) > ante
            hand_name = None
            if isinstance(last, dict):
                hand_name = last.get("hand") or last.get("name")
            mv.update(blind=blind["name"], boss=blind.get("type") == "BOSS", req=blind["score"],
                      score_after=(after.get("round") or {}).get("chips", 0), cleared=bool(cleared),
                      hands_left=(rnd.get("hands_left") or 1) - 1)
            if score > 0:
                mv["play"] = {"hand": hand_name or "hand", "chips": 0, "mult": 0, "score": int(score)}
                mv["result"] = f"{int(score):,}"
        if action[0] == "CashOut":
            mv["payout"] = int(after.get("money") or 0) - int(view.get("money") or 0)
        moves.append(mv)
    end = g.bot_view()
    if pending:
        ante = int(end.get("ante_num") or 0)
        moves.append({"i": len(moves) + 1, "kind": "rearrange", "words": "orders the jokers", "rpc": pending,
                      "ante": ante, "ante_after": ante, "money": int(end.get("money") or 0), "engine": last_drag})
    return moves, end, decisions


# Where the real game (Steamodded) can play a run otherwise than Jackdaw (vendor/jackdaw/docs/live.md). The catalog's
# own triggers where they are as narrow as the difference; S04, S09 and S10 narrowed here to the cases that change
# the run (the lockstep's triggers for them fire wherever the fields may differ: any round end with a perishable joker).
CATALOG_TRIGGERS = ("S01", "S02", "S03", "S05", "S06", "S08")
CATALOG_VETOES = ("S07", "S13")


def _cards(view, name):
    return area(view or {}, name)


def _current_blind(view):
    return next((b for b in ((view or {}).get("blinds") or {}).values() if b.get("status") == "CURRENT"), None) or {}


def _is_manacle(blind):
    return blind.get("name") == "The Manacle" or blind.get("key") == "bl_manacle"


def s04_risk(pre, post):
    """A hand-size change (S04): vanilla draws the increase, Steamodded fills the hand to the new limit, so they
    differ when the hand was short of its old limit; disabling The Manacle draws twice in vanilla and once live; a
    joker's cut at a blind select (Madness or the Dagger destroying a Juggler, a Turtle Bean ...) applies before
    the deal live and after it in vanilla, which deals to the old limit. A rise at a select (Riff-raff making a
    Juggler) deals the same cards both ways (vanilla draws the rise after the deal), and The Manacle's own -1 is
    queued before the deal in vanilla too."""
    if post is None or (pre or {}).get("state") not in ("SELECTING_HAND", "BLIND_SELECT"):
        return False
    old, new = ((pre.get("hand") or {}).get("limit"), (post.get("hand") or {}).get("limit"))
    if old is None or new is None or old == new:
        return False
    if pre["state"] == "BLIND_SELECT":
        return post.get("state") == "SELECTING_HAND" and new - old < (-1 if _is_manacle(_current_blind(post)) else 0)
    if post.get("state") != "SELECTING_HAND" or new < old:
        return False
    return _is_manacle(_current_blind(pre)) or (len(_cards(pre, "hand")) < old and len(_cards(pre, "cards")) > 0)


# Jokers with an effect of their own at the end of a round (Jackdaw's plain end_of_round branches, and Mime's
# end-of-round retriggers); Mr. Bones' only when it saves the round.
END_OF_ROUND_JOKERS = frozenset({"j_gros_michel", "j_cavendish", "j_popcorn", "j_mime", "j_todo_list", "j_hit_the_road",
                                 "j_egg", "j_gift", "j_rocket", "j_turtle_bean", "j_invisible", "j_campfire"})


def s09_risk(pre, post):
    """A round's end with a perishable joker (S09) that is debuffed (Steamodded does not tick it: it lasts a round
    longer live) or expires now and has an end-of-round effect (Steamodded ticks before the effect, so live the
    effect does not happen). The view's ``perishable`` is the rounds left."""
    if (pre or {}).get("state") != "SELECTING_HAND" or (post or {}).get("state") not in ("ROUND_EVAL", "GAME_OVER"):
        return False
    req = _current_blind(pre).get("score")
    chips = ((post.get("round") or {}).get("chips"))
    saved = req is not None and chips is not None and post.get("state") == "ROUND_EVAL" and float(chips) < float(req)
    for c in _cards(pre, "jokers"):
        left = (c.get("modifier") or {}).get("perishable")
        if not left:
            continue
        if (c.get("state") or {}).get("debuff"):
            return True
        if left == 1 and (c.get("key") in END_OF_ROUND_JOKERS or (c.get("key") == "j_mr_bones" and saved)):
            return True
    return False


def s10_risk(pre, post):
    """A play that ends within a chip of the blind's score (S10: Steamodded's xMult arithmetic differs in the last
    bit, by a chip in about 0.45% of chains): whether the blind is beaten may differ."""
    req = _current_blind(pre).get("score")
    chips = ((post or {}).get("round") or {}).get("chips")
    return req is not None and chips is not None and abs(float(chips) - float(req)) <= 1.0


def risks_at(ctx, entries, smods=False):
    """The ids of the Steamodded differences that can change the run at this request (S08 not when both engines
    roll those cards Steamodded's way, ``smods``)."""
    out = [i for i in CATALOG_TRIGGERS if not (smods and i == "S08") and entries[i].active(ctx)]
    for i in CATALOG_VETOES:
        try:
            if entries[i].veto(ctx):
                out.append(i)
        except (KeyError, IndexError, TypeError, ValueError, AssertionError):
            pass
    if s04_risk(ctx.pre_view, ctx.post_view):
        out.append("S04")
    if s09_risk(ctx.pre_view, ctx.post_view):
        out.append("S09")
    if ctx.method == "play" and s10_risk(ctx.pre_view, ctx.post_view):
        out.append("S10")
    return out


def check_moves(seed, deck, stake, moves, smods=False):
    """Play the moves as the mod applies them, on Jackdaw's port of BalatroBot: each move's calls in order, joker
    re-orders only in front of the move's own call (raises ValueError otherwise: the mod would apply a call behind
    it before the game had carried out the first). A call the bot refuses that vanilla allows (the sim-only moves,
    ``use`` or ``sell`` inside a pack or at the round evaluation) is taken as the move's engine action.

    Returns (the end view, risks): for each Steamodded difference that can change this run, the first move at which
    it can, as ``{"move", "id", "what"}``, in move order. ``smods``: S08 Steamodded's way (the session's run carries
    the mode, as do its copies)."""
    from jackdaw import _core
    from jackdaw.bridge.deviations import CATALOG, RunMemory, StepContext, update_memory
    from jackdaw.core.game import Game

    entries = {d.id: d for d in CATALOG}
    memory = RunMemory()
    session = _core.BotSession.from_game(new_game(deck, stake, seed, smods)._g)
    view = json.loads(session.view())
    first = {}
    for mv in moves:
        calls = mv["rpc"]
        if not calls or not all(is_joker_order(c) for c in calls[:-1]):
            raise ValueError(f"move {mv['i']} ({mv['words']}): calls behind the move's own call: {calls}")
        for j, (method, params) in enumerate(calls):
            pre = Game(session.game())
            ok, text = (False, "sim-only") if method in ("buy_and_use", "reroll_boss") else \
                session.call(method, json.dumps(params))
            if ok:
                post_view = json.loads(text)
            elif j == len(calls) - 1 and not is_joker_order(calls[j]):
                g = Game(session.game())
                try:
                    g._g.step(json.dumps(mv["engine"]))
                except Exception as e:  # noqa: BLE001 - the engine's refusal, reported as the move's
                    raise ValueError(f"move {mv['i']} ({mv['words']}): {method} {params} refused: {text}; "
                                     f"the engine action too: {e}") from e
                session = _core.BotSession.from_game(g._g)
                post_view = json.loads(session.view())
            else:
                raise ValueError(f"move {mv['i']} ({mv['words']}): the bot refused {method} {params}: {text}")
            ctx = StepContext(method, params or {}, pre=pre, pre_view=view, post=Game(session.game()),
                              post_view=post_view, memory=memory)
            for rid in risks_at(ctx, entries, smods):
                first.setdefault(rid, mv["i"])
            update_memory(ctx, CATALOG)
            view = post_view
    risks = [{"move": k, "id": rid, "what": entries[rid].title} for rid, k in sorted(first.items(), key=lambda x: x[1])]
    return view, risks


def write_replay(out_root, seed, deck, stake, checkpoint, report, moves, risks, smods=False):
    """Write one replay folder (``<time>_<seed>_ours/replay.json``) under out_root; returns its path."""
    header = {
        'seed': seed, 'deck': deck[2:].upper(), 'deck_key': deck,
        'stake': STAKE_NAMES[stake - 1], 'stake_n': stake,
        'recorded': time.strftime('%Y-%m-%d %H:%M:%S'),
        'player': {'kind': 'net', 'ckpt': Path(checkpoint).name,
                   'note': 'BalatroAI (ours), greedy; value = the win head\'s probability'},
        'result': {'outcome': 'won' if report['won'] else 'lost', 'moves': len(moves), 'ante': int(report['ante']),
                   'blinds_cleared': int(report['furthest_cleared'])},
        # the pools Jackdaw deals from: every joker and voucher unlocked (the mod's profile.apply)
        'profile': {'unlock_mode': 'full'},
        'source': 'engine (jackdaw), replayed on the upstream jackdaw package; no fingerprints',
        'live_risks': list(risks),
    }
    if smods:
        # both engines rolled Sigil, Grim, Familiar and Incantation as Steamodded does
        header['rules'] = {'S08': 'steamodded'}
        header['source'] = ('engine (jackdaw, S08 rolled as Steamodded does), replayed on our jackdaw build with the '
                            'same mode; no fingerprints')
    d = Path(out_root) / f"{time.strftime('%Y%m%d-%H%M%S')}_{seed}_ours"
    d.mkdir(parents=True, exist_ok=True)
    (d / 'replay.json').write_text(json.dumps({'schema': SCHEMA, 'header': header, 'start': {}, 'moves': moves,
                                               'snapshots': {}}, ensure_ascii=False, indent=1), encoding='utf-8')
    return d


def play(checkpoint, seeds, deck, stake, device, threads, max_steps, smods=False):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors

    model, state = load_model_checkpoint(checkpoint, device)
    model.eval()
    n = len(seeds)
    env = NativeEnv(num_envs=n, num_threads=max(1, min(threads, n)), seed=880302, stakes=[stake], decks=[deck],
                    max_steps=max_steps, candidates=int(state['config']['candidates']),
                    preview_budget=int(state['config']['preview_budget']), **native_options(state['config']))
    env.set_tape(True)
    if smods:
        env.set_smods_s08(True)
    p = env.reset_fixed(list(seeds), [stake] * n, [deck] * n)
    finished = {}
    values = [[] for _ in range(n)]
    for _ in range(max_steps + 2):
        if len(finished) == n:
            break
        obs = to_tensors(p, device)
        with torch.inference_mode():
            out = model(legacy_inputs(model, obs))
            logits = out[0].float().masked_fill(~obs['mask'], -torch.inf)
            a = logits.argmax(-1).cpu().numpy()
            win = torch.sigmoid(out[2].float()).reshape(n).cpu().numpy() if len(out) > 2 else None
        for i in range(n):
            if i not in finished and win is not None:
                values[i].append(float(win[i]))
        p = env.step(a.tolist())
        for e in p['episodes']:
            i = int(e['env'])
            if i not in finished:
                finished[i] = e
    return [(seeds[i], finished.get(i), values[i]) for i in range(n)], state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seeds', nargs='+', required=True, help='game seeds, as typed in the game (8 characters)')
    parser.add_argument('--deck', default='b_red')
    parser.add_argument('--stake', type=int, default=8)
    parser.add_argument('--out', default='runs/real-replays')
    parser.add_argument('--install', action='store_true', help='copy into %%AppData%%/Balatro/BalatroReplays')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--max-steps', type=int, default=1500)
    parser.add_argument('--vanilla-rolls', action='store_true',
                        help='keep vanilla S08 rolls even where both engines can roll as Steamodded does')
    args = parser.parse_args(argv)
    native_ok, jackdaw_ok = smods_support()
    smods = choose_smods(native_ok, jackdaw_ok, args.vanilla_rolls)
    print(f"S08 rolls: {'Steamodded' if smods else 'vanilla'} (native module {'can' if native_ok else 'cannot'}, "
          f"jackdaw package {'can' if jackdaw_ok else 'cannot'}{', --vanilla-rolls' if args.vanilla_rolls else ''})")
    runs, state = play(args.checkpoint, [s.upper() for s in args.seeds], args.deck, args.stake, args.device,
                       args.threads, args.max_steps, smods)
    out_root = Path(args.out)
    written = []
    for seed, report, values in runs:
        if report is None or 'tape' not in report:
            print(f"{seed}: the run did not finish (or this native module has no tape): no replay")
            continue
        try:
            require_mode(report, smods)
        except ValueError as e:
            print(f"{seed}: {e}: no replay")
            continue
        moves, end, decisions = to_moves(seed, args.deck, args.stake, report['tape'], values, smods)
        same = upstream_won(end) == bool(report['won']) and int(end.get('ante_num') or 0) == int(report['ante'])
        if not same:
            print(f"{seed}: the upstream engine ended at ante {end.get('ante_num')} won={end.get('won')}, "
                  f"the native run at ante {report['ante']} won={report['won']}: no replay")
            continue
        try:
            walked, risks = check_moves(seed, args.deck, args.stake, moves, smods)
        except ValueError as e:
            print(f"{seed}: the moves do not play as the mod applies them ({e}): no replay")
            continue
        if upstream_won(walked) != bool(report['won']) or int(walked.get('ante_num') or 0) != int(report['ante']):
            print(f"{seed}: the moves, played as the mod applies them, end at ante {walked.get('ante_num')} "
                  f"won={walked.get('won')}, the native run at ante {report['ante']} won={report['won']}: no replay")
            continue
        if decisions != len(values):
            for mv in moves:
                mv.pop('value', None)
        d = write_replay(out_root, seed, args.deck, args.stake, args.checkpoint, report, moves, risks, smods)
        print(f"{seed}: {'won' if report['won'] else 'lost'} at ante {report['ante']}, {report['furthest_cleared']} "
              f"blinds, {len(moves)} moves ({decisions} decisions) -> {d}")
        for r in risks:
            print(f"    from move {r['move']} the real game may differ: {r['id']} {r['what']}")
        written.append(d)
    if args.install and written:
        target = Path(os.environ['APPDATA']) / 'Balatro' / 'BalatroReplays'
        target.mkdir(parents=True, exist_ok=True)
        for d in written:
            shutil.copytree(d, target / d.name, dirs_exist_ok=True)
        print(f"installed {len(written)} replay(s) in {target}")


if __name__ == '__main__':
    main()
