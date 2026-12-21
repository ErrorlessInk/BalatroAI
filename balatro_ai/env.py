"""Packed native simulation, decoded as immutable NumPy observations."""

import json
import numpy as np


FREE_MOVE_TYPES = (15, 20)  # SwapJokersLeft .. SortHandSuit, the engine's zero-cost reorders
# Optional schema-7 native arithmetic. A key absent from a config keeps the engine default,
# so schema-6 configs (and the schema-6 native module, which rejects these names) still work.
NATIVE_OPTION_KEYS = ('free_moves', 'exhaustive_preview', 'exact_top', 'intended_discards', 'lookahead_samples', 'discard_samples', 'must_use',
                      'auto_order', 'order_choices', 'sell_what_if_shop_only',
                      'no_sales_between_rounds', 'money_columns', 'sell_what_if_boss_only', 'card_order',
                      'special_witnesses')


def native_options(config):
    """The native candidate options a training config names; they define the observation."""
    return {key: config[key] for key in NATIVE_OPTION_KEYS if key in config}


# Options of the training collector only. Evaluation never passes them: a frozen checkpoint is
# always scored on full runs from their first blind, and `hidden_draws` (rows of the real run
# for a separate critic, never read by the policy) has no use outside training.
CURRICULUM_OPTION_KEYS = ('practice_fraction', 'practice_min_ante', 'hidden_draws', 'hidden_blind',
                          'replay_fraction', 'replay_wins', 'special_start_fraction', 'special_start_pool')
# Columns of one hidden row (native simulation::HIDDEN_COLS) and of the next-blind summary
# (native simulation::HIDDEN_BLIND_COLS).
HIDDEN_COLS = 8
HIDDEN_BLIND_COLS = 6


def curriculum_options(config):
    # Switched-off hidden and replay options are left out, so a native module older than them
    # still starts.
    # Special-joker starts (12-03, native-v8p5): only when the share is above zero.
    replay_on = bool(config.get('replay_fraction'))
    special_on = bool(config.get('special_start_fraction'))
    return {key: config[key] for key in CURRICULUM_OPTION_KEYS
            if key in config and not (key.startswith('hidden_') and not config[key])
            and not (key.startswith('replay_') and not replay_on)
            and not (key.startswith('special_start_') and not special_on)}


def _without_free_moves(result):
    """Remove free reorder rows from the offered support, never leaving a state empty.

    The candidate table and its indices are unchanged: only the legality mask narrows, so
    collection, PPO recomputation and evaluation all see the same reduced support.
    """
    kinds = result["candidates"][..., 0]
    free = (kinds >= FREE_MOVE_TYPES[0]) & (kinds <= FREE_MOVE_TYPES[1])
    legal = result["mask"].astype(bool)
    kept = legal & ~free
    kept = np.where(kept.any(-1, keepdims=True), kept, legal)
    result["mask"] = kept.astype(np.uint8)


def _decode(packet, spec, n, mask_free_moves=False):
    shapes = {
        "global": (spec["global_dim"],),
        "entities": (spec["entity_count"], spec["entity_dim"]),
        "candidates": (spec["candidates"], spec["candidate_dim"]),
        "mask": (spec["candidates"],),
        "meta": (8,),
    }
    if ('inventory_count' in spec or 'inventory_dim' in spec or spec.get('schema_version', 0) >= 4):
        if (spec.get('inventory_count'), spec.get('inventory_dim')) != (128, 8):
            raise ValueError('unsupported inventory schema: expected inventory_count=128, inventory_dim=8')
        shapes['inventory'] = (128, 8)

    def arrays(raw, prefix):
        result = dict(raw)
        for name, shape in shapes.items():
            result[name] = np.frombuffer(raw[name], np.uint8 if name == "mask" else np.float32).reshape(*prefix, *shape)
        if "hidden" in raw:
            result["hidden"] = np.frombuffer(raw["hidden"], np.float32).reshape(*prefix, -1, HIDDEN_COLS)
        if "hidden_blind" in raw:
            result["hidden_blind"] = np.frombuffer(raw["hidden_blind"], np.float32).reshape(*prefix, HIDDEN_BLIND_COLS)
        return result

    result = arrays(packet, (n,))
    result["final_observations"] = {i: arrays(row, ()) for i, row in packet["final_observations"].items()}
    if mask_free_moves:
        _without_free_moves(result)
        for row in result["final_observations"].values():
            _without_free_moves(row)
    for name, dtype in (("terminated", np.bool_), ("truncated", np.bool_), ("rewards", np.float32)):
        result[name] = np.frombuffer(packet[name], dtype).reshape(n)
    return result


class NativeEnv:
    """Each step consumes one index into each row's own candidate table.

    ``mask_free_moves`` is a Python-side action-support option, recorded in the training
    config: the engine still accepts every index, the policy is simply never offered the
    free reorder rows. It must be the same in collection, optimization and evaluation.
    """

    def __init__(self, mask_free_moves=False, **config):
        from balatro_native import NativeBatch

        self._native = NativeBatch(**config)
        self.num_envs = config.get("num_envs", 128)
        self._spec = self._native.spec()
        self.mask_free_moves = bool(mask_free_moves)

    def spec(self):
        return dict(self._spec)

    def reset(self):
        return _decode(self._native.reset(), self._spec, self.num_envs, self.mask_free_moves)

    def reset_fixed(self, seeds, stakes, decks, public_seeds=None):
        """Load exactly the requested game seeds. Subsequent automatic resets use the curriculum."""
        raw = self._native.reset_fixed(list(map(str, seeds)), list(stakes), list(decks),
                                       None if public_seeds is None else list(map(int, public_seeds)))
        return _decode(raw, self._spec, self.num_envs, self.mask_free_moves)

    def step(self, actions):
        data = self._native.step(actions.tolist() if isinstance(actions, np.ndarray) else list(actions))
        return _decode(data, self._spec, self.num_envs, self.mask_free_moves)

    def set_curriculum(self, stakes, decks):
        self._native.set_curriculum(list(stakes), list(decks))

    def inspect(self, index):
        return json.loads(self._native.inspect(index))

    def set_tape(self, on=True):
        """Record every engine action applied to the real runs; each finished episode's report
        then carries them as "tape", with its seed (native-v8n or later). Only for exporting a
        run to the real game (experiments/real_replay.py); training never sets it."""
        self._native.set_tape(bool(on))

    def set_smods_s08(self, on=True):
        """Real runs started after this (call it before the reset) roll Sigil, Grim, Familiar and
        Incantation as Steamodded does (vendor/jackdaw/docs/live.md, S08; native-v8p6 or later),
        so a replay of them stays in step with the real game. Only for exporting a run
        (experiments/real_replay.py); training never sets it. The policy's inputs are unchanged."""
        self._native.set_smods_s08(bool(on))

    @staticmethod
    def has_smods_s08():
        """Does the native module on the path have ``set_smods_s08``?"""
        from balatro_native import NativeBatch

        return hasattr(NativeBatch, 'set_smods_s08')

    def reseed(self, index, salt):
        """Fresh luck for lane ``index`` from here on: the same visible state, another hidden
        future (native-v8k or later). Only for counterfactual tests (experiments/twin_probe.py)."""
        self._native.reseed(int(index), int(salt))

    def scout_many(self, jobs):
        """For each (source, target, salt or None): lane target becomes a scout of lane source,
        rebuilt from its public view, with fresh luck and a reshuffled draw pile when a salt is
        given (native-v8l or later). Only for luck estimates (experiments/luck_probe.py)."""
        self._native.scout_many([(int(s), int(d), None if x is None else int(x)) for s, d, x in jobs])

    def imagine_from(self, source, jobs):
        """Test-time search: for each (source lane, target lane, salt), the target lane of this
        env becomes an imagined lane of that lane of ``source`` (another NativeEnv with the same
        options): a world its player could be in, built only from what the player knows, its
        hidden parts drawn from the salt. It shows the source lane's frame and offers its moves
        in the same order (native-v8o or later; balatro_ai/search_native.py)."""
        self._native.imagine_from(source._native, [(int(s), int(d), int(x)) for s, d, x in jobs])

    def observe(self):
        """The current frames as a packet, without a step (after ``scout_many``)."""
        return _decode(self._native.observe(), self._spec, self.num_envs, self.mask_free_moves)


# Per-lane fields of a decoded packet: joined by putting the halves' rows side by side.
LANE_ARRAYS = ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta', 'hidden', 'hidden_blind', 'rewards',
               'terminated', 'truncated')
# Per-packet integer counts (native `stats`): joined by adding.
PACKET_KEYS = set(LANE_ARRAYS) | {'episodes', 'final_observations', 'stats'}


def join_packets(first, second, split):
    """One packet of the whole batch from the packets of its two halves (lanes 0..split-1 and
    split..n-1): rows side by side, the second half's lane numbers moved up by `split`."""
    unknown = (set(first) | set(second)) - PACKET_KEYS
    if unknown:
        raise ValueError(f'cannot join unknown packet fields {sorted(unknown)}')
    out = {k: np.concatenate((first[k], second[k])) for k in LANE_ARRAYS if k in first}
    out['episodes'] = list(first['episodes']) + [dict(row, env=int(row['env']) + split) for row in second['episodes']]
    out['final_observations'] = {**first['final_observations'],
                                 **{int(i) + split: row for i, row in second['final_observations'].items()}}
    out['stats'] = {k: first['stats'].get(k, 0) + second['stats'].get(k, 0)
                    for k in set(first['stats']) | set(second['stats'])}
    return out


def split_packet(packet, split):
    """The packets of the two halves of a whole-batch packet (rows are views, not copies)."""
    halves = []
    for low, high in ((0, split), (split, None)):
        part = {k: packet[k][low:high] for k in LANE_ARRAYS if k in packet}
        size = len(part['mask'])
        start = low
        part['episodes'] = [dict(row, env=int(row['env']) - start) for row in packet['episodes']
                            if start <= int(row['env']) < start + size]
        part['final_observations'] = {int(i) - start: row for i, row in packet['final_observations'].items()
                                      if start <= int(i) < start + size}
        part['stats'] = {}
        halves.append(part)
    return halves


class SplitEnv:
    """One batch of `num_envs` lanes run as two native batches, lanes 0..h-1 and h..n-1.

    The second half is built with ``lane_offset`` h, so each lane is seeded exactly as in a
    single batch of the same seed and size: given the same actions, the two halves' frames,
    rewards and episodes side by side are the single batch's (tests/test_split_collect.py).
    The halves exist so that collection can step one while the policy runs on the other
    (train.collect_split); `step` here steps both, one after the other, for everything else.
    The whole-batch `stats` of a split packet are not kept: they are counted per step.
    """

    def __init__(self, mask_free_moves=False, **config):
        n = int(config.get('num_envs', 128))
        if n < 2:
            raise ValueError('a split batch needs at least two lanes')
        base = int(config.pop('lane_offset', 0))
        self.num_envs, self.split = n, n // 2
        self.mask_free_moves = bool(mask_free_moves)
        self.halves = (NativeEnv(mask_free_moves, **dict(config, num_envs=self.split, lane_offset=base)),
                       NativeEnv(mask_free_moves, **dict(config, num_envs=n - self.split, lane_offset=base + self.split)))

    def spec(self):
        return self.halves[0].spec()

    def reset(self):
        return join_packets(self.halves[0].reset(), self.halves[1].reset(), self.split)

    def reset_fixed(self, seeds, stakes, decks, public_seeds=None):
        h = self.split
        parts = [env.reset_fixed(seeds[low:high], stakes[low:high], decks[low:high],
                                 None if public_seeds is None else public_seeds[low:high])
                 for env, (low, high) in zip(self.halves, ((0, h), (h, None)))]
        return join_packets(*parts, h)

    def step(self, actions):
        actions = list(actions.tolist() if isinstance(actions, np.ndarray) else actions)
        return join_packets(self.halves[0].step(actions[:self.split]), self.halves[1].step(actions[self.split:]),
                            self.split)

    def set_curriculum(self, stakes, decks):
        for env in self.halves:
            env.set_curriculum(stakes, decks)

    def inspect(self, index):
        return (self.halves[0].inspect(index) if index < self.split
                else self.halves[1].inspect(index - self.split))


def sanitize_public_view(view):
    """Copy an external player view through the same public boundary as native actors."""
    from balatro_native import sanitize_public_view as native_sanitize
    return json.loads(native_sanitize(json.dumps(view, separators=(",", ":"), allow_nan=False)))


def encode_public(view, seed="SEARCH", candidates=64, preview_budget=16, rounds_beaten=0, free_moves=0,
                  **options):
    """Candidate tapes and policy inputs for an independently reconstructed public search node.

    ``options`` are the schema-7 native switches (offer_free_moves, exhaustive_preview,
    lookahead_samples); the schema-6 native module accepts none of them.
    """
    from balatro_native import encode_public as native_encode

    packet = native_encode(json.dumps(view, separators=(",", ":"), allow_nan=False),
                           str(seed), candidates, preview_budget, rounds_beaten, free_moves, **options)
    return _decode(packet, packet["spec"], 1)


class PublicObserver:
    """Public-action history for search leaves, independent of every rollout world.

    Feed each observed public view and each executed engine action. There is no
    snapshot-import API. A fork can rekey an otherwise identical public root to a
    simulated world's opaque IDs without copying that world's hidden state.
    """
    def __init__(self, seed="PUBLIC_OBSERVER"):
        from balatro_native import PublicObserver as NativePublicObserver
        self._native = NativePublicObserver(str(seed))

    def reset(self):
        self._native.reset()

    def update(self, view):
        self._native.update(json.dumps(view, separators=(",", ":"), allow_nan=False))

    def step(self, action):
        from jackdaw.core.game import encode_action
        if isinstance(action, dict):
            action = action.get("engine_action", action.get("tape"))
            if action is None:
                raise ValueError("PublicObserver.step needs an engine action tape")
        return self._native.step(json.dumps(encode_action(action), separators=(",", ":"), allow_nan=False))

    def fork(self, view=None, seed=None):
        child = object.__new__(type(self))
        child._native = self._native.fork(
            None if view is None else json.dumps(view, separators=(",", ":"), allow_nan=False),
            None if seed is None else str(seed))
        return child

    def encode(self, seed="SEARCH", candidates=64, preview_budget=16, rounds_beaten=0, free_moves=0):
        packet = self._native.encode(str(seed), candidates, preview_budget, rounds_beaten, free_moves)
        return _decode(packet, packet["spec"], 1)
