"""Experiment 1: paired public mechanics, candidate retention and preview coverage.

Run against the frozen baseline extension before rebuilding, then against the new
extension with identical fixture/public seeds. No true future deck/RNG is queried.
This is a coverage experiment; the score oracle is not a whole-run value label.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import gzip
from itertools import combinations, product
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
from jackdaw.core import Game, GameBuilder
from balatro_ai.env import encode_public

FIXTURES = Path(__file__).with_name("fixtures") / "candidate_cases.json"


def build_view(case):
    builder = GameBuilder(back=case["back"], seed=case["seed"])
    if case.get("boss"):
        builder.boss(case["boss"])
    for joker in case.get("jokers", []):
        builder.joker(joker)
    if case["kind"] == "start":
        return builder.build().player_view(98431)
    builder.select_blind()
    if case["kind"] == "uncertain":
        return builder.build().player_view(98431)
    for card in case["cards"]:
        builder.card(card) if isinstance(card, str) else builder.card(**card)
    snap = builder.build().to_dict()
    count = len(case["cards"])
    snap["areas"]["deck"].extend(snap["areas"]["hand"][:-count])
    snap["areas"]["hand"] = snap["areas"]["hand"][-count:]
    view = Game.from_dict(snap).player_view(98431)
    if case.get("remaining_target") is not None:
        view["game"]["chips"] = view["blind"]["chips"] - case["remaining_target"]
    if case.get("forced_index") is not None:
        for i, card in enumerate(view["hand"]):
            card["forced"] = i == case["forced_index"]
    return view


def public_oracle(view):
    """Enumerate immediate plays only; independent reconstruction, no real seed."""
    if any(c.get("face_down") for c in view["hand"] + view["jokers"]):
        return None, "hidden cards: no exhaustive score oracle"
    game = Game.from_player_view(view, seed="EXPERIMENT1_ORACLE_INDEPENDENT")
    forced = {i for i, c in enumerate(view["hand"]) if c.get("forced")}
    oracle = {}
    for n in range(1, min(5, len(view["hand"])) + 1):
        for selected in combinations(range(len(view["hand"])), n):
            if not forced.issubset(selected):
                continue
            low = game.preview_play(selected, rolls="low").total
            high = game.preview_play(selected, rolls="high").total
            if not np.isclose(low, high, rtol=1e-12, atol=0):
                return None, "chance-dependent score: bounds not an exhaustive world oracle"
            oracle[selected] = float(low)
    return oracle, "all-public deterministic immediate score"


def counterfactuals():
    base = GameBuilder(back="b_anaglyph").ante(3).consumable("c_fool").build().player_view(32)
    pairs = []
    for name in ("fool", "tag_count", "tag_order", "orbital", "garbage", "handy", "last_hand", "most_hand"):
        a, b = deepcopy(base), deepcopy(base)
        if name == "fool":
            a["game"]["last_tarot_planet"], b["game"]["last_tarot_planet"] = "c_death", "c_wheel_of_fortune"
        elif name == "tag_count":
            a["tags"], b["tags"] = ["tag_double"], ["tag_double"] * 5
        elif name == "tag_order":
            a["tags"], b["tags"] = ["tag_foil", "tag_negative"], ["tag_negative", "tag_foil"]
        elif name == "orbital":
            for v, hand in ((a, "High Card"), (b, "Flush")):
                v["blinds"]["Small"].update(tag="tag_orbital", orbital_hand=hand)
        elif name == "garbage":
            for v, count in ((a, 1), (b, 30)):
                v["game"]["unused_discards"] = count
                v["blinds"]["Small"]["tag"] = "tag_garbage"
        elif name == "handy":
            a["game"]["hands_played"], b["game"]["hands_played"] = 2, 30
        elif name == "last_hand":
            a["game"]["last_hand_played"], b["game"]["last_hand_played"] = "Pair", "Flush"
        else:
            a["game"]["most_played_hand"], b["game"]["most_played_hand"] = "Pair", "Flush"
        p, q = [encode_public(v, preview_budget=0, seed="COUNTERFACTUAL") for v in (a, b)]
        pairs.append({"name": name, "observably_different": any(
            not np.array_equal(p[k], q[k]) for k in ("global", "entities"))})
    return pairs


def metrics(packet, view, oracle):
    choices = packet["choices"]
    plays = [c for c in choices if c["action_type"] == 0]
    previewed = [c for c in plays if c["preview_valid"]]
    result = {
        "candidates_retained": len(choices), "plays_retained": len(plays),
        "plays_previewed": len(previewed), "preview_calls": packet["stats"]["preview_calls"],
        "pruned": packet["stats"]["candidate_pruned"],
        "action_types": sorted({c["action_type"] for c in choices}),
        "entity_targets": sorted({(c["action_type"], c["entity_target"]) for c in choices if c["entity_target"] is not None}),
        "preview_mismatches": 0,
    }
    if not oracle:
        return result
    best = max(oracle.values())
    retained = [oracle[tuple(c["card_target"])] for c in plays]
    shown = [oracle[tuple(c["card_target"])] for c in previewed]
    best_retained, best_shown = max(retained, default=0), max(shown, default=0)
    threshold = max(1, view["blind"]["chips"] - view["game"]["chips"])
    can_clear = best >= threshold
    for c in previewed:
        exact_log = np.log1p(oracle[tuple(c["card_target"])])
        result["preview_mismatches"] += int(not (
            np.isclose(c["log_score_low"], exact_log, rtol=2e-6, atol=1e-6)
            and np.isclose(c["log_score_high"], exact_log, rtol=2e-6, atol=1e-6)))
    resources = {i for i, c in enumerate(view["hand"]) if c.get("seal") == "Blue" or c.get("key") == "m_gold"}
    resource_wins = {s for s, score in oracle.items() if score >= threshold and resources.isdisjoint(s)} if resources else set()
    result.update(
        oracle_best=best, retained_best=best_retained, preview_best=best_shown,
        optimal_retained=bool(np.isclose(best_retained, best)),
        optimal_previewed=bool(np.isclose(best_shown, best)),
        retained_ratio=best_retained / best if best else 1.,
        preview_ratio=best_shown / best if best else 1.,
        one_play_clear_possible=can_clear,
        clear_retained=best_retained >= threshold if can_clear else None,
        clear_previewed=best_shown >= threshold if can_clear else None,
        resource_preserving_clear_possible=bool(resource_wins),
        resource_clear_retained=any(tuple(c["card_target"]) in resource_wins for c in plays) if resource_wins else None,
        resource_clear_previewed=any(tuple(c["card_target"]) in resource_wins for c in previewed) if resource_wins else None,
    )
    return result


def aggregate(records):
    out = []
    for k, budget in sorted({(r["k"], r["budget"]) for r in records}):
        rs = [r for r in records if (r["k"], r["budget"]) == (k, budget) and "optimal_retained" in r]
        clear = [r for r in rs if r["one_play_clear_possible"]]
        resource = [r for r in rs if r["resource_preserving_clear_possible"]]
        timing = [t for r in records if (r["k"], r["budget"]) == (k, budget) for t in r["encode_ms"]]
        out.append(dict(k=k, budget=budget, scored_cases=len(rs),
                        optimal_retained=sum(r["optimal_retained"] for r in rs),
                        optimal_previewed=sum(r["optimal_previewed"] for r in rs),
                        mean_retained_ratio=statistics.mean(r["retained_ratio"] for r in rs),
                        mean_preview_ratio=statistics.mean(r["preview_ratio"] for r in rs),
                        clear_cases=len(clear), clear_retained=sum(r["clear_retained"] for r in clear),
                        clear_previewed=sum(r["clear_previewed"] for r in clear),
                        resource_clear_cases=len(resource),
                        resource_clear_retained=sum(r["resource_clear_retained"] for r in resource),
                        resource_clear_previewed=sum(r["resource_clear_previewed"] for r in resource),
                        preview_mismatches=sum(r["preview_mismatches"] for r in rs),
                        median_encode_ms=statistics.median(timing)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    args = parser.parse_args()
    source = args.fixtures.read_bytes()
    fixture_set = json.loads(source)
    import balatro_native
    # Maturin may expose a Python package wrapper, or a directly loaded .so/.pyd.
    binary = Path(sys.modules.get("balatro_native.balatro_native", balatro_native).__file__)
    binary_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    records, cases = [], []
    started = time.time()
    spec = None
    for case in fixture_set["cases"]:
        view = build_view(case)
        oracle, certainty = public_oracle(view) if case["kind"] == "score" else (None, "not an immediate score oracle case")
        cases.append(dict(**case, view=view, certainty=certainty,
                          oracle=[{"cards": cards, "score": score} for cards, score in (oracle or {}).items()]))
        # The paired seed depends on case identity, never on K, budget or fixture true seed.
        public_seed = f"PAIR_EXPERIMENT1_{case['id']}"
        for k, budget in product(args.ks, args.budgets):
            encode_public(view, candidates=k, preview_budget=budget, seed=public_seed)  # warm-up
            times = []
            for _ in range(args.repeats):
                before = time.perf_counter()
                packet = encode_public(view, candidates=k, preview_budget=budget, seed=public_seed)
                times.append((time.perf_counter() - before) * 1000)
            spec = packet["spec"]
            records.append(dict(case=case["id"], family=case["family"], k=k, budget=budget,
                                encode_ms=times, certainty=certainty, choices=packet["choices"],
                                **metrics(packet, view, oracle)))
    result = dict(label=args.label, fixture_version=fixture_set["fixture_version"],
                  fixture_sha256=hashlib.sha256(source).hexdigest(),
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  native_binary_sha256=binary_sha,
                  platform=platform.platform(), schema=spec, duration_seconds=time.time()-started,
                  limitations=["Synthetic public mechanics positions, not independent natural games.",
                               "Four seeded permutations per family are paired correlated variants, not statistical replicates.",
                               "Only deterministic immediate score is exhaustively enumerated; no true future state is an oracle.",
                               "Python encode timing includes JSON and packet decode, not batched Rust collection/PPO throughput.",
                               "A retained higher score need not maximize long-term return; resource-preserving clears are separate."],
                  counterfactuals=counterfactuals(), cases=cases, records=records, summary=aggregate(records))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output.suffix == ".gz":
        with gzip.GzipFile(filename=str(args.output), mode="wb", mtime=0) as stream:
            stream.write(payload.encode())
    else:
        args.output.write_text(payload)
    print(json.dumps({"output": str(args.output), "schema": spec, "summary": result["summary"],
                      "counterfactuals": result["counterfactuals"]}, indent=2))


if __name__ == "__main__":
    main()
