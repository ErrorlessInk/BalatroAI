"""Shop-aligned rollout search: decision-time policy improvement for a frozen policy.

At a searched decision the policy's top candidates are each played in the same imagined worlds
(``worlds.WorldPool``; every hidden thing re-drawn from public information), the frozen policy
plays on greedily, and the rollout stops at a *shop entry*: the state right after a cash-out. A
world's score is the training objective's rewards on the way plus the value head at the stop
(``leaf='value'``), the win head's probability there (``leaf='win'``), or simply whether the blind
was beaten (``leaf='clear'``); a game that ended on the way scores its real result. Shop entries
are where this game's value is easiest to read: the luck of the blind just played has landed and
shows on the screen, and every candidate is read at the same kind of state.

The policy's own move is kept unless another candidate beats it by a margin its own noise
justifies: the mean paired difference over the worlds must exceed ``z`` standard errors. Worlds are
spent in rounds (``rounds``): after each round the challengers that are behind are dropped and the
search of a decision ends as soon as no challenger is left.

Which decisions are searched is the ``Gate``: build decisions (shop, pack, blind choice) and round
decisions (play, discard) have their own settings. A decision is searched when the policy is not
sure (top probability under ``p_top``), within the ante range, and the kind of its move passes.
A class may have several gates (a list): the first one that takes the decision is used, so the
early and the late antes can be searched in different ways.
With ``risk_worlds`` the policy's own move is first played alone in that many worlds, and the
search goes on only if it failed to beat the blind in one of them (a risk gate; the challengers
then meet the same worlds). With ``leaf='clear'`` a challenger is played only if it beats the blind
in strictly more worlds than the policy's move (a safety search: it needs no value estimate).

Information boundary: everything here reads the playing env only through ``imagine_from`` (public
state) and the packets the policy itself sees; the salts are made of the search seed, a public key
of the game and the count of its decisions. ``tests/test_planner.py`` checks that the choice does
not change when the hidden state of the playing game is replaced.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from balatro_ai.planning.worlds import BUILD_KINDS, HAND_KINDS, Job, salt, top_probability

# A lead must exceed this to count as positive. Two candidates often reach the very same state (moves
# that commute), and the network's output for one state differs in its last bits with the batch it is
# computed in: without the floor such ties are decided by rounding noise and a run is not repeatable.
EPS = 1e-4


@dataclass
class Gate:
    """When to search one class of decisions and how."""
    on: bool = True
    p_top: float = 0.9             # search when the policy's top probability is below this
    p_min: float = 0.02            # challengers need at least this probability
    top_k: int = 3
    shops: int = 1                 # stop rollouts at this many shop entries (0: play to the end)
    depth: int = 0                 # or after this many moves (0: no limit)
    leaf: str = 'value'            # 'value', 'win', 'clear' or (rollouts to the end only) 'stage'
    tie: str = 'order'             # leaf 'clear': challengers level with each other are separated by the policy's
                                   # order, or with 'value' by the value reading at the stop
    rounds: tuple = (2, 2)         # worlds added per round
    z: float = 0.                  # standard errors a challenger must lead by to be played
    keep_z: float = 0.             # a challenger less than this many standard errors ahead after a round is dropped
    drop: bool = True              # False: no challenger is dropped between rounds (all play every world)
    risk_worlds: int = 0           # play the policy's move alone in this many worlds first; search only if it fails one
    kinds: tuple = ()              # only when the policy's move is one of these kinds (empty: any)
    skip_kinds: tuple = ()         # never when the policy's move is one of these kinds
    min_ante: int = 1
    max_ante: int = 8


@dataclass
class Settings:
    build: Gate | tuple = field(default_factory=Gate)                  # one gate, or several (first match)
    round: Gate | tuple = field(default_factory=lambda: Gate(on=False))
    seed: int = 0

    def gates(self, cls):
        g = getattr(self, cls)
        return (g,) if isinstance(g, Gate) else tuple(g)


@dataclass
class Stats:
    decisions: int = 0
    gated: dict = field(default_factory=lambda: dict(build=0, round=0))       # decisions that passed the gate
    searched: dict = field(default_factory=lambda: dict(build=0, round=0))    # ... and whose challengers were played
    changed: dict = field(default_factory=lambda: dict(build=0, round=0))
    jobs: int = 0
    refused: int = 0
    by_kind: dict = field(default_factory=dict)        # changed decisions: "policy kind -> played kind"


def decision_class(kinds, legal):
    k = {int(x) for x in kinds[legal]}
    if len(k) == 0 or int(legal.sum()) < 2:
        return None
    if k & set(HAND_KINDS):
        return 'round'
    return 'build' if k <= set(BUILD_KINDS) else None


def lead_of(scores, challenger):
    """Mean and standard error of a challenger's paired difference to the policy's move (candidate 0)
    over the worlds both have played."""
    worlds = sorted(set(scores[challenger]) & set(scores[0]))
    d = np.array([scores[challenger][w] - scores[0][w] for w in worlds])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.
    return float(d.mean()), float(se)


class Planner:
    """The search for the lanes of one playing env. ``pool`` is a ``WorldPool`` or ``PoolSet``."""

    def __init__(self, pool, settings=None):
        self.pool = pool
        self.settings = settings or Settings()
        self.stats = Stats()

    def candidates(self, packet, logits, lanes=None):
        """Per searched lane: (class, gate, candidate indices best first). The policy's move is first."""
        probs, order = top_probability(logits)
        legal = np.asarray(packet['mask'], bool)
        cand, meta = packet['candidates'], packet['meta']
        out = {}
        for i in (range(len(legal)) if lanes is None else lanes):
            cls = decision_class(cand[i, :, 0], legal[i])
            if cls is None:
                continue
            kind = int(cand[i, order[i, 0], 0])
            count = int(legal[i].sum())
            for gate in self.settings.gates(cls):
                if not gate.on or probs[i, 0] >= gate.p_top or not gate.min_ante <= int(meta[i, 3]) <= gate.max_ante:
                    continue
                if (gate.kinds and kind not in gate.kinds) or kind in gate.skip_kinds:
                    continue
                k = 1 + int((probs[i, 1:min(gate.top_k, count)] >= gate.p_min).sum())    # legal moves only
                if k >= 2:
                    out[int(i)] = (cls, gate, [int(a) for a in order[i, :k]])
                break
        return out

    def act(self, env, packet, logits, keys, counts, live=None):
        """The moves to play in ``env``: the search's choice where it searched, else the policy's.

        ``keys[i]`` is a public key of lane i's game and ``counts[i]`` the number of decisions it
        has made: with the search seed they name the worlds, so a decision's worlds do not depend
        on which lane or batch it is played in. Returns (actions, details of the gated lanes)."""
        actions = logits.argmax(1)
        lanes = np.arange(len(actions)) if live is None else np.flatnonzero(live)
        self.stats.decisions += len(lanes)
        todo = self.candidates(packet, logits, lanes)
        state = {i: dict(cls=cls, gate=gate, cands=list(cands), alive=list(range(len(cands))),
                         scores=[{} for _ in cands], second=[{} for _ in cands], cleared={}, used=0, round=0,
                         stage='risk' if gate.risk_worlds else 'rounds', lead={}, searched=not gate.risk_worlds)
                 for i, (cls, gate, cands) in todo.items()}
        active = set(state)
        while active:
            jobs = []
            for i in sorted(active):
                s = state[i]
                g = s['gate']
                if s['stage'] == 'risk':
                    worlds, cands = range(g.risk_worlds), [0]
                elif s['stage'] == 'catchup':
                    worlds, cands = range(g.risk_worlds), s['alive'][1:]
                else:
                    worlds, cands = range(s['used'], s['used'] + g.rounds[s['round']]), s['alive']
                for w in worlds:
                    world = salt(self.settings.seed, 'PLAN', keys[i], int(counts[i]), w)
                    for c in cands:
                        jobs.append(Job(source=i, action=s['cands'][c], salt=world, stop_shops=g.shops,
                                        stop_depth=g.depth, tag=(i, c, w)))
            traces = self.pool.run(env, jobs)
            self.stats.jobs += len(jobs)
            broken = set()
            for j, t in zip(jobs, traces):
                i, c, w = j.tag
                g = state[i]['gate']
                if t.refused:
                    broken.add(i)
                    continue
                beaten = bool(t.won) or (not t.ended) or t.shop[0, 3] == 1
                if g.leaf == 'clear':
                    x = float(beaten)
                elif g.shops or g.depth:
                    x = t.leaf(shops=g.shops, depth=g.depth, head=g.leaf)
                elif g.leaf == 'stage':
                    x = float(t.stage)
                else:
                    x = float(t.won) if g.leaf == 'win' else t.reward
                if np.isnan(x):
                    broken.add(i)
                    continue
                state[i]['scores'][c][w] = x
                if g.leaf == 'clear' and g.tie == 'value':
                    state[i]['second'][c][w] = t.leaf(shops=g.shops, depth=g.depth) if g.shops or g.depth else t.reward
                if c == 0:
                    state[i]['cleared'][w] = beaten
            for i in sorted(active):
                s = state[i]
                g = s['gate']
                if i in broken:                       # a world could not be built: play the policy's move
                    self.stats.refused += 1
                    s['alive'] = [0]
                    active.discard(i)
                    continue
                if s['stage'] == 'risk':
                    if all(s['cleared'].values()):    # the policy's move beat the blind in every world
                        s['alive'] = [0]
                        active.discard(i)
                    else:
                        s['stage'], s['searched'] = 'catchup', True
                    continue
                if s['stage'] == 'catchup':
                    s['used'], s['stage'] = g.risk_worlds, 'rounds'
                else:
                    s['used'] += g.rounds[s['round']]
                    s['round'] += 1
                s['lead'] = {c: lead_of(s['scores'], c) for c in s['alive'][1:]}
                s['alive'] = [0] + [c for c in s['alive'][1:]
                                    if not g.drop or s['lead'][c][0] - EPS > g.keep_z * s['lead'][c][1]]
                if s['round'] >= len(g.rounds) or len(s['alive']) == 1:
                    active.discard(i)
        details = {}
        for i, s in state.items():
            g = s['gate']
            self.stats.gated[s['cls']] += 1
            self.stats.searched[s['cls']] += int(s['searched'])
            best, margin, second = 0, 0., -np.inf
            for c in s['alive'][1:]:
                mean, se = s['lead'][c]
                if not (mean > g.z * se and mean > EPS):
                    continue
                level = float(np.mean(list(s['second'][c].values()))) if s['second'][c] else -np.inf
                if mean > margin + EPS or (abs(mean - margin) <= EPS and level > second + EPS):
                    best, margin, second = c, mean, level
            details[i] = dict(cls=s['cls'], cands=s['cands'], worlds=s['used'], lead=s['lead'], pick=best,
                              searched=s['searched'])
            if best:
                actions[i] = s['cands'][best]
                self.stats.changed[s['cls']] += 1
                kinds = packet['candidates'][i, :, 0]
                key = f"{int(kinds[s['cands'][0]])}->{int(kinds[s['cands'][best]])}"
                self.stats.by_kind[key] = self.stats.by_kind.get(key, 0) + 1
        return actions, details
