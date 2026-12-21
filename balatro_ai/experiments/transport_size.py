"""How many bytes per decision would a remote actor have to ship? (lossless zlib-1, measured)

Collects real observations with a simple public policy and reports the compressed size of a
rollout payload. Used to decide whether a learner-plus-remote-actors layout fits a link.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from balatro_ai.env import NativeEnv
from balatro_ai.model import OBS_KEYS
from balatro_ai.performance import measure_transport
from balatro_ai.train import ALL_DECKS


def main(lanes=128, steps=32, link_mbytes_per_second=3.7, **options):
    env = NativeEnv(num_envs=lanes, num_threads=4, seed=31, stakes=[1], decks=ALL_DECKS, **options)
    packet = env.reset()
    rng = np.random.default_rng(1)
    for _ in range(60):   # move past the opening screens so the sample has shops and hands
        packet = env.step([int(rng.choice(np.flatnonzero(m))) for m in packet['mask']])
    frames = []
    for _ in range(steps):
        frames.append({k: packet[k] for k in OBS_KEYS if k in packet})
        cand, mask = packet['candidates'], packet['mask'].astype(bool)
        actions = []
        for i in range(lanes):
            legal = np.flatnonzero(mask[i])
            shown = legal[(cand[i, legal, 0] == 0) & (cand[i, legal, 7] > 0)]
            actions.append(int(shown[np.argmax(cand[i, shown, 8])]) if len(shown) else int(rng.choice(legal)))
        packet = env.step(actions)
    obs = {k: torch.from_numpy(np.concatenate([f[k] for f in frames])) for k in frames[0]}
    n = len(obs['global'])
    extra = dict(actions=torch.zeros(n, dtype=torch.int16), old_logp=torch.zeros(n), values=torch.zeros(n),
                 rewards=torch.zeros(n), flags=torch.zeros(n, dtype=torch.uint8))
    result = measure_transport(obs, extra, repeats=2)
    per = result['compressed_bytes_per_decision']
    summary = dict(decisions=n, raw_bytes_per_decision=result['raw_bytes_per_decision'],
                   compressed_bytes_per_decision=per, encode_decisions_per_second=result['encode_dps'],
                   link_mbytes_per_second=link_mbytes_per_second,
                   decisions_per_second_the_link_carries=link_mbytes_per_second * 1e6 / per)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main(**(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}))
