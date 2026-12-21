"""Digest of the inherited observation columns over a fixed rollout, to compare native builds.

Run once per native module (PYTHONPATH decides which one is imported) and compare the
printed digests: equal digests mean the schema-6 part of the table is bit-identical.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np

from balatro_ai.env import NativeEnv
from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for


def rollout(steps=300, n=60, threads=4, full=False, stake=1, every_column=False, **options):
    """``full`` digests every observation column up to the schema-7 consequence columns (the
    first 48 candidate columns), so that a module with more columns can be compared;
    ``every_column`` digests all of them (for two modules with the same schema, e.g. a
    speed-only change). ``stake`` is the stake the runs are played on."""
    ids = [(DECKS[i % len(DECKS)], 71000 + i) for i in range(n)]
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[stake], decks=list(DECKS), max_steps=1500,
                    candidates=64, preview_budget=16, **options)
    packet = env.reset_fixed([seed_for('validation', d, stake, i) for d, i in ids], [stake] * n, [d for d, _ in ids],
                             public_seeds=[public_seed_for('validation', d, stake, i) for d, i in ids])
    rng = np.random.default_rng(11)
    digest = hashlib.sha256()
    decisions = 0
    started = time.perf_counter()
    for _ in range(steps):
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        shown = (packet['global'], cand) if every_column else (
            (packet['global'], cand[:, :, :48]) if full else (packet['global'][:, :1171], cand[:, :, :40]))
        for part in shown + (
                     packet['entities'], packet['inventory'],
                     packet['mask'], packet['meta'], packet['rewards']):
            digest.update(np.ascontiguousarray(part).tobytes())
        actions = np.zeros(n, np.int64)
        for i in range(n):
            legal = np.flatnonzero(mask[i])
            kinds = cand[i, legal, 0]
            shown = legal[(kinds == 0) & (cand[i, legal, 7] > 0)]
            actions[i] = shown[np.argmax(cand[i, shown, 8])] if len(shown) else rng.choice(legal)
        packet = env.step(actions)
        decisions += n
    return dict(schema=env.spec()['schema_version'], digest=digest.hexdigest(), decisions=decisions,
                seconds=time.perf_counter() - started)


if __name__ == '__main__':
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(rollout(**options)))
