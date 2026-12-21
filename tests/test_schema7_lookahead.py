"""Schema 7: optional native arithmetic keeps the schema-6 table, and what-ifs are sane.

Needs the schema-7 native module on PYTHONPATH (spec()['schema_version'] == 7).
"""
import numpy as np
import pytest

from balatro_ai.env import NativeEnv
from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for

pytestmark = pytest.mark.skipif(NativeEnv(num_envs=1, num_threads=1).spec()['schema_version'] < 7,
                                reason='schema-7 native module is not installed')


def fixed(n=30, **options):
    ids = [(DECKS[i % len(DECKS)], 70000 + i) for i in range(n)]
    env = NativeEnv(num_envs=n, num_threads=2, seed=880301, stakes=[1], decks=list(DECKS), max_steps=1500,
                    candidates=64, preview_budget=16, **options)
    packet = env.reset_fixed([seed_for('validation', d, 1, i) for d, i in ids], [1] * n, [d for d, _ in ids],
                             public_seeds=[public_seed_for('validation', d, 1, i) for d, i in ids])
    return env, packet


def greedy(packet, rng):
    """Best previewed play when one exists, otherwise a random legal non-free action."""
    cand, mask = packet['candidates'], packet['mask'].astype(bool)
    actions = np.zeros(len(mask), np.int64)
    for i in range(len(mask)):
        legal = np.flatnonzero(mask[i])
        kinds = cand[i, legal, 0]
        shown = legal[(kinds == 0) & (cand[i, legal, 7] > 0)]
        if len(shown):
            actions[i] = shown[np.argmax(cand[i, shown, 8])]
        else:
            plain = legal[(kinds < 15) | (kinds > 20)]
            actions[i] = rng.choice(plain if len(plain) else legal)
    return actions


def test_default_options_do_not_touch_new_columns():
    env, packet = fixed()
    rng = np.random.default_rng(3)
    # 48 candidate columns up to native-v7z4; 52 with the money columns (native-v8a on).
    assert env.spec()['candidate_dim'] in (48, 52) and env.spec()['global_dim'] == 1178
    for _ in range(120):
        assert not packet['candidates'][:, :, 40:].any()
        assert not packet['global'][:, 1171:].any()
        packet = env.step(greedy(packet, rng))


def test_free_moves_can_be_removed_natively():
    env, packet = fixed(free_moves=False)
    rng = np.random.default_rng(4)
    for _ in range(150):
        kinds = packet['candidates'][:, :, 0]
        offered = packet['mask'].astype(bool)
        assert not (offered & (kinds >= 15) & (kinds <= 20)).any()
        packet = env.step(greedy(packet, rng))
    assert packet['stats']['refusals'] == 0


def test_exhaustive_preview_scores_every_offered_play():
    env, packet = fixed(free_moves=False, exhaustive_preview=True)
    reference, other = fixed(free_moves=False)
    rng = np.random.default_rng(5)
    improved = states = 0
    for _ in range(40):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        plays = mask & (cand[:, :, 0] == 0)
        assert (cand[:, :, 7][plays] > 0).all(), 'an offered play has no engine score'
        assert (cand[:, :, 46][plays] == 1).all()
        top = np.where(plays, cand[:, :, 45], 0).max(1)
        assert np.allclose(top[plays.any(1)], 1.), 'the best enumerated play must be offered'
        if np.array_equal(packet['meta'], other['meta']):
            a = np.where(plays, cand[:, :, 8], -1).max(1)
            b_plays = other['mask'].astype(bool) & (other['candidates'][:, :, 0] == 0) & (other['candidates'][:, :, 7] > 0)
            b = np.where(b_plays, other['candidates'][:, :, 8], -1).max(1)
            both = plays.any(1) & b_plays.any(1)
            assert (a[both] >= b[both] - 1e-5).all(), 'exhaustive best is below the budgeted best'
            improved += int((a[both] > b[both] + 1e-4).sum())
            states += int(both.sum())
        # Drive both batches with the same engine action (first legal SelectBlind / best play).
        action = greedy(packet, rng)
        keys = cand[np.arange(len(action)), action, :7]
        match = (other['candidates'][:, :, :7] == keys[:, None]).all(-1) & other['mask'].astype(bool)
        if not match.any(1).all():
            break
        packet = env.step(action)
        other = reference.step(match.argmax(1))
    assert states > 0


def test_what_if_columns_are_bounded_and_directional():
    env, packet = fixed(n=60, free_moves=False, exhaustive_preview=True, lookahead_samples=4)
    rng = np.random.default_rng(6)
    seen = {8: [], 9: [], 11: []}
    strength_seen = 0
    for _ in range(400):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        valid = mask & (cand[:, :, 40] > 0)
        assert np.isfinite(cand[:, :, 40:]).all() and np.isfinite(packet['global'][:, 1171:]).all()
        assert (np.abs(cand[:, :, 41]) <= 4).all() and (cand[:, :, 44] >= 0).all() and (cand[:, :, 44] <= 1).all()
        for kind in seen:
            seen[kind].extend(cand[:, :, 41][valid & (cand[:, :, 0] == kind)].tolist())
        strength_seen += int((packet['global'][:, 1171] > 0).sum())
        packet = env.step(greedy(packet, rng))
    assert strength_seen > 0, 'no state reported a build strength'
    assert len(seen[8]) > 20 and len(seen[9]) > 5
    # Buying never lowers the measured next-hand strength on average; selling a joker never raises it.
    assert np.mean(seen[8]) >= -1e-3
    assert np.mean(seen[9]) <= 1e-3
    assert np.max(seen[8]) > 0.05, 'no purchase changed the measured strength'
