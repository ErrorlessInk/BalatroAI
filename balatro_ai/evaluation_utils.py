"""Frozen evaluation seed protocol and uncertainty, independent of the learner."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

DECKS = (
    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula",
    "b_ghost", "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph",
    "b_plasma", "b_erratic",
)
STAKE_NAMES = ("白注", "红注", "绿注", "黑注", "蓝注", "紫注", "橙注", "金注")
SEED_SCHEMA = "balatroai-eval-v1"


def seed_for(split: str, deck: str, stake: int, index: int) -> str:
    if split not in {"validation", "test"}:
        raise ValueError("evaluation seeds are only for validation or test")
    if deck not in DECKS or not 1 <= stake <= 8 or index < 0:
        raise ValueError("invalid evaluation cell/index")
    text = f"{SEED_SCHEMA}/{split}/{deck}/{stake}/{index}"
    # Never hand this value to the policy. Prefixes are outside the training namespace.
    return f"EVAL_{split.upper()}_{hashlib.sha256(text.encode()).hexdigest()[:20].upper()}"


def public_seed_for(split: str, deck: str, stake: int, index: int) -> int:
    # Separate stream, keyed by trial identity rather than its lane or hidden game seed.
    seed_for(split, deck, stake, index)  # validate the protocol inputs
    text = f"PUBLIC_SAMPLER_V1/{split}/{deck}/{stake}/{index}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def wilson_interval(wins: int, episodes: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if episodes <= 0 or not 0 <= wins <= episodes:
        raise ValueError("need 0 <= wins <= episodes and episodes > 0")
    p = wins / episodes
    denominator = 1 + z * z / episodes
    center = (p + z * z / (2 * episodes)) / denominator
    radius = z * math.sqrt(p * (1 - p) / episodes + z * z / (4 * episodes**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def summarize_cell(deck: str, stake: int, rows: Iterable[dict]) -> dict:
    rows = list(rows)
    if not rows:
        raise ValueError("empty evaluation cell")
    natural = [r for r in rows if r.get("reason") in {"win", "loss", "won", "lost"}
               and not r.get("truncated")]
    wins = sum(bool(r.get("won")) for r in natural)
    low, high = wilson_interval(wins, len(natural)) if natural else (None, None)
    censored = len(rows) - len(natural)
    maxima = [float(r.get('max_ante', r.get('ante', 1))) for r in natural]
    return {
        "deck": deck, "stake": stake, "wins": wins, "episodes": len(natural),
        "attempts": len(rows), "censored": censored, "quality_valid": censored == 0,
        "win_rate": wins / len(natural) if natural else None,
        "conservative_win_rate": wins / len(rows), "ci_low": low, "ci_high": high,
        "mean_ante": sum(float(r.get("ante", 1)) for r in rows) / len(rows),
        "mean_rounds": sum(float(r.get("rounds", 0)) for r in rows) / len(rows),
        "mean_max_ante": sum(maxima) / len(maxima) if maxima else None,
        "reach_ante2": sum(a >= 2 for a in maxima) / len(maxima) if maxima else None,
        "reach_ante4": sum(a >= 4 for a in maxima) / len(maxima) if maxima else None,
        "reach_ante8": sum(a >= 8 for a in maxima) / len(maxima) if maxima else None,
        "reach_uses_legacy_terminal_ante": any('max_ante' not in r for r in natural),
        "truncations": sum(bool(r.get("truncated")) or r.get("reason") in
                           {"max_steps", "step_limit", "timeout", "refused", "overflow", "not_ported", "public_rebuild", "stuck"} for r in rows),
        "refusals": sum("refus" in str(r.get("reason", "")) for r in rows),
        "rebuild_errors": sum(r.get("reason") == "public_rebuild" for r in rows),
    }
