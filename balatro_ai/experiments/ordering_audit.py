"""Offline Joker-order recommendations from public information only.

The algorithm accepts a sanitized player view, never a live Game or snapshot.
It scores one explicitly synthetic Low-chance world, not an expectation or a
bound over hidden states. Fixture construction and hidden-state perturbation
are confined to the benchmark harness below. Nothing changes production actions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np

from balatro_ai.env import sanitize_public_view


# Conservative mechanics whitelist, not a universal score-certification engine.
DETERMINISTIC_JOKERS = {
    'j_joker', 'j_ramen', 'j_jolly', 'j_zany', 'j_abstract', 'j_half',
    'j_blueprint', 'j_brainstorm', 'j_shoot_the_moon', 'j_baron', 'j_mime',
    'j_photograph', 'j_hanging_chad', 'j_fibonacci', 'j_onyx_agate', 'j_arrowhead',
    'j_duo', 'j_trio', 'j_order', 'j_hiker', 'j_vampire', 'j_midas_mask',
    'j_bull', 'j_bootstraps', 'j_rough_gem', 'j_golden_ticket', 'j_dna',
    'j_even_steven', 'j_odd_todd', 'j_baseball', 'j_raised_fist',
}
STATEFUL_JOKERS = {'j_hiker', 'j_vampire', 'j_midas_mask', 'j_dna',
                   'j_rough_gem', 'j_golden_ticket'}
CHANCE_JOKERS = {'j_misprint', 'j_bloodstone', 'j_space', 'j_business',
                 'j_reserved_parking', 'j_8_ball', 'j_lucky_cat',
                 'j_gros_michel', 'j_cavendish', 'j_hallucination'}
DETERMINISTIC_CARDS = {'c_base', 'm_bonus', 'm_mult', 'm_steel', 'm_gold', 'm_wild'}
ENGINE_REFERENCE = '0d81301187756917ea4a140a9ccf2531b2974480'


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def classify_public_view(view):
    """Fail closed outside the deliberately small, public mechanics contract.

    Eligibility concerns immediate score only; it never certifies optimal play
    or interchangeable persistent outcomes. Equality of two previews is unused.
    """
    view = sanitize_public_view(view)
    reasons = []
    if view.get('phase') != 'selecting_hand':
        reasons.append('not_selecting_hand')
    for area in ('hand', 'jokers', 'consumables'):
        if any(c.get('face_down') for c in view.get(area, [])):
            reasons.append(f'concealed_{area}_identity')
    for card in view.get('hand', []):
        key = card.get('key')
        if key not in DETERMINISTIC_CARDS:
            reasons.append('concealed_stone_identity' if key == 'm_stone'
                           else f'chance_or_unsupported_card:{key}')
    keys = [c.get('key') for c in view.get('jokers', [])]
    for key in keys:
        if key in CHANCE_JOKERS:
            reasons.append(f'chance_joker:{key}')
        elif key not in DETERMINISTIC_JOKERS:
            reasons.append(f'unsupported_joker:{key}')
    blind = view.get('blind') or {}
    if blind.get('boss') and not blind.get('disabled') and blind.get('key') != 'bl_flint':
        reasons.append(f'boss_outside_exactness_contract:{blind.get("key")}')
    if (view.get('run') or {}).get('challenge'):
        reasons.append('challenge_outside_exactness_contract')
    # Future extensions must audit voucher/history effects before widening this.
    if view.get('vouchers') or view.get('consumables'):
        reasons.append('vouchers_or_consumables_outside_exactness_contract')
    stateful = sorted(set(keys) & STATEFUL_JOKERS)
    stickers = any((c.get('stickers') or {}).get(k)
                   for c in view.get('jokers', []) for k in ('perishable', 'rental'))
    return dict(eligible=not reasons, uncertainties=sorted(set(reasons)),
                scope='immediate_score_in_supported_public_mechanics',
                persistent_side_effects_possible=bool(stateful or stickers),
                stateful_jokers=stateful, global_value_dominance_claimed=False)


def adjacent_swap_plan(order):
    """Minimum adjacent swaps from identity to this permutation (inversions)."""
    order = list(order)
    if any(type(i) is not int for i in order) or sorted(order) != list(range(len(order))):
        raise ValueError('order must contain every original position exactly once')
    current = list(range(len(order)))
    actions = []
    for destination, original in enumerate(order):
        index = current.index(original)
        while index > destination:
            actions.append(['SwapJokersLeft', index])
            current[index - 1], current[index] = current[index], current[index - 1]
            index -= 1
    return actions


def _blocks(view):
    blocks, active = [], []
    for i, card in enumerate(view['jokers']):
        if (card.get('stickers') or {}).get('pinned'):
            if active:
                blocks.append(active)
                active = []
            blocks.append([i])
        else:
            active.append(i)
    if active:
        blocks.append(active)
    return blocks


def _orders(view, budget, seed, exhaustive):
    """Identity, segment reversal, rotations, swaps, insertions, seeded fills.

    Fixed positions/blocks are never crossed. Repeated equal-looking Jokers keep
    separate positional identities. Exhaustive enumeration is capped at six.
    """
    n = len(view['jokers'])
    blocks = _blocks(view)
    total = math.prod(math.factorial(len(b)) for b in blocks)
    limit = total if exhaustive else min(budget, total)
    identity = tuple(range(n))
    seen = {identity}
    yield identity
    if limit == 1:
        return

    def variants():
        if exhaustive:
            for parts in product(*(permutations(block) for block in blocks)):
                yield tuple(i for part in parts for i in part)
            return
        yield tuple(i for block in blocks for i in reversed(block))
        for block in blocks:
            for shift in range(1, len(block)):
                order = list(identity)
                order[block[0]:block[-1]+1] = block[shift:] + block[:shift]
                yield tuple(order)
            for left, right in combinations(block, 2):
                order = list(identity)
                order[left], order[right] = order[right], order[left]
                yield tuple(order)
            for src in block:
                for dst in block:
                    order = list(identity)
                    order.insert(dst, order.pop(src))
                    yield tuple(order)
        rng = random.Random(f'ORDER_CANDIDATES_ONLY:{seed}')
        for _ in range(16 * limit):
            order = []
            for block in blocks:
                shuffled = list(block)
                rng.shuffle(shuffled)
                order.extend(shuffled)
            yield tuple(order)
        # Fills very small spaces without an unbounded rejection-sampling loop.
        for parts in product(*(permutations(block) for block in blocks)):
            yield tuple(i for part in parts for i in part)

    for order in variants():
        if order not in seen:
            seen.add(order)
            yield order
            if len(seen) == limit:
                return


def _inventory(view):
    # Public deck multiset, excluding locations/remaining status and opaque ids.
    fields = ('key', 'front', 'suit', 'rank', 'edition', 'seal', 'perma_bonus')
    return Counter(_json({key: c.get(key) for key in fields}) for c in view.get('deck', []))


def _joker_inventory(view):
    fields = ('key', 'edition', 'ability', 'stickers')
    return Counter(_json({key: c.get(key) for key in fields}) for c in view.get('jokers', []))


def _difference(counter):
    return [dict(card=json.loads(key), count=count) for key, count in sorted(counter.items())]


def _side_effects(before, after, score):
    cards0, cards1 = _inventory(before), _inventory(after)
    jokers0, jokers1 = _joker_inventory(before), _joker_inventory(after)
    hands0, hands1 = before.get('hands', {}), after.get('hands', {})
    hand_changes = {key: dict(before=value.get('level'), after=hands1.get(key, {}).get('level'))
                    for key, value in hands0.items()
                    if value.get('level') != hands1.get(key, {}).get('level')}
    return dict(
        money_delta=after['game']['dollars'] - before['game']['dollars'],
        score_dollars=score.dollars,
        playing_cards_removed=_difference(cards0-cards1),
        playing_cards_added=_difference(cards1-cards0),
        jokers_changed=(dict(removed=_difference(jokers0-jokers1),
                            added=_difference(jokers1-jokers0)) if jokers0 != jokers1 else {}),
        hand_levels_changed=hand_changes,
        round_ended=after['phase'] in ('round_eval', 'game_over'),
        # A synthetic post-play draw is deliberately not reported as known future.
        synthetic_future_cards_reported=False,
    )


def recommend_order(view, selected, *, budget=64, seed=20261124, exhaustive=False):
    """Return an offline recommendation without mutating any caller state.

    Each evaluated permutation executes exactly one scoring call on a clone of
    an independent public reconstruction. No true state, history shadow, RNG or
    snapshot is accepted. The supplied selection is a set of positions; Jackdaw
    plays those cards in hand-position order, not selection-index order.
    """
    from jackdaw.core import Game

    started = perf_counter()
    clean = sanitize_public_view(view)
    n = len(clean['jokers'])
    if exhaustive and n > 6:
        raise ValueError('exhaustive audit supports at most six Jokers')
    if n > 8:
        raise ValueError('this constrained fixture audit supports at most eight Jokers')
    if type(budget) is not int or budget < 1:
        raise ValueError('budget must be a positive number of scoring calls')
    selected = list(selected)
    if (not 1 <= len(selected) <= 5 or len(set(selected)) != len(selected)
            or any(type(i) is not int or not 0 <= i < len(clean['hand']) for i in selected)):
        raise ValueError('select one to five distinct valid hand positions')
    if any(card.get('forced') and i not in selected for i, card in enumerate(clean['hand'])):
        raise ValueError('selection omits a publicly forced card')
    selected.sort()
    exactness = classify_public_view(clean)
    # This string is unrelated to the true game seed. Both candidate generation
    # and all synthetic worlds use only the explicitly independent audit seed.
    world = Game.from_player_view(clean, seed=f'ORDER_WORLD_ONLY:{seed}')
    # Comparing to this public reconstruction avoids treating reconstruction
    # normalization as a side effect of reordering or of playing the hand.
    before = sanitize_public_view(world.player_view(0x0A11D17))
    evaluations = []
    for order in _orders(clean, budget, seed, exhaustive):
        call_started = perf_counter()
        trial = world.clone()
        actions = adjacent_swap_plan(order)
        for action in actions:
            trial.step(action)
        trial.roll_bound = 'low'
        trial.step(['PlayHand', selected])  # exactly one score call per permutation
        score = trial.last_score
        if score is None or not math.isfinite(score.total):
            raise ValueError('audit requires a finite recorded immediate score')
        after = sanitize_public_view(trial.player_view(0x0A11D17))
        evaluations.append(dict(order=list(order), score=float(score.total),
                                minimum_adjacent_swaps=len(actions), swap_actions=actions,
                                exceeds_six_swap_cap=len(actions) > 6,
                                side_effects=_side_effects(before, after, score),
                                scoring_latency_ms=1000 * (perf_counter()-call_started)))
    # Identity has zero swaps and wins exact score ties; otherwise prefer fewer
    # swaps, then the first evaluated candidate. No hidden-id tie breaker.
    chosen = max(evaluations, key=lambda row: (row['score'], -row['minimum_adjacent_swaps']))
    effects = {_json(row['side_effects']) for row in evaluations}
    return dict(
        mode='offline_joker_order_recommendation', scenario='low_chance_scenario',
        claims_expectation=False, claims_global_bounds=False, production_actions_modified=False,
        public_view_sha256=hashlib.sha256(_json(clean).encode()).hexdigest(),
        independent_seed=seed, optimized_axes=['joker_order'],
        played_card_positions=selected, held_card_order_optimized=False,
        exactness=exactness, exhaustive=exhaustive, requested_budget=None if exhaustive else budget,
        score_calls=len(evaluations), baseline_score=evaluations[0]['score'],
        chosen=chosen, evaluations=evaluations,
        has_distinct_persistent_outcomes=len(effects) > 1,
        latency_ms=1000 * (perf_counter()-started),
    )


# ---------------------------- offline benchmark harness -----------------------
def _fixture_game(jokers, cards, *, editions=None, boss=None):
    """Construct synthetic mechanics fixtures, not organically reached boards."""
    from jackdaw.core import Game, GameBuilder
    builder = GameBuilder(seed='ORDER_FIXTURE_HARNESS_ONLY')
    if boss:
        builder.boss(boss)
    builder.select_blind()
    for i, key in enumerate(jokers):
        # Extra negative Jokers make 6-8-Joker boards feasible without removing
        # positional distinctions. They do not add a scoring modifier.
        edition = editions[i] if editions else ('negative' if i >= 5 else None)
        builder.joker(key, edition=edition)
    for card in cards:
        if isinstance(card, str):
            builder.card(card)
        else:
            builder.card(card[0], enhancement=card[1], seal=card[2])
    state = builder.build().to_dict()
    state['areas']['deck'].extend(state['areas']['hand'][:-len(cards)])
    state['areas']['hand'] = state['areas']['hand'][-len(cards):]
    # Keep scoring and permanent changes separate from end-of-round rewards.
    state['blind']['chips'] = 1e12
    return Game.from_dict(state)


def _fixtures():
    base = ['j_ramen', 'j_joker', 'j_blueprint', 'j_brainstorm',
            'j_jolly', 'j_half', 'j_abstract', 'j_duo']
    cards = ['S_2', 'H_2', 'D_5', 'C_4']
    for n in range(2, 9):
        if n == 5:
            yield ('five_joker_reversal', _fixture_game(
                ['j_joker', 'j_jolly', 'j_zany', 'j_abstract', 'j_half'],
                ['S_2', 'H_2', 'D_2', 'C_3'], editions=['polychrome']*5), [0, 1, 2],
                'Unique immediate-score optimum reverses five mixed additive/edition effects.')
        else:
            yield (f'copies_and_mult_{n}', _fixture_game(base[:n], cards), [0, 1],
                   'Fixed selected pair; only Joker positions are searched.')
    held_jokers = ['j_baron', 'j_mime', 'j_shoot_the_moon', 'j_blueprint']
    yield ('held_queen_before_king', _fixture_game(held_jokers,
           ['S_Q', ('H_K', 'm_steel', 'Red'), 'C_2']), [2],
           'Held order is fixed: Queen then Steel/Red King.')
    yield ('held_king_before_queen', _fixture_game(held_jokers,
           [('H_K', 'm_steel', 'Red'), 'S_Q', 'C_2']), [2],
           'Separate counterfixture; optimizer does not silently reorder held cards.')
    yield ('midas_vampire_tradeoff', _fixture_game(['j_vampire', 'j_midas_mask'],
           ['S_K', 'H_3']), [0], 'Higher immediate score consumes a retained Gold enhancement.')
    yield ('hiker_retrigger_growth', _fixture_game(['j_hiker', 'j_hanging_chad', 'j_blueprint'],
           ['S_2', 'H_3']), [0], 'Copied Hiker and copied retriggers change permanent card chips.')
    yield ('money_buffer', _fixture_game(['j_rough_gem', 'j_bull', 'j_bootstraps', 'j_blueprint'],
           ['D_2', 'H_3']), [0], 'Current-hand money participates in Bull/Bootstraps scoring.')
    yield ('chance_bloodstone', _fixture_game(['j_bloodstone', 'j_blueprint'],
           ['H_2', 'C_3']), [0], 'Low-chance diagnostic; no expectation or oracle regret claim.')
    yield ('hook_held_uncertainty', _fixture_game(['j_baron', 'j_mime'],
           ['C_2', 'H_K', 'S_K', 'D_3'], boss='bl_hook'), [0],
           'Synthetic random discard selection is not an exact public forecast.')


def _perturbed_hidden(game):
    """Harness only: alter private state without changing the public root."""
    from jackdaw.core import Game
    state = game.to_dict()
    state['areas']['deck'].reverse()
    state['rng'] = Game.new('b_red', seed='UNRELATED_HIDDEN_AUDIT_ONLY').to_dict()['rng']
    state['run']['seed'] = state['rng']['seed']
    return Game.from_dict(state)


def _semantic_result(result):
    return [(row['order'], row['score'], row['side_effects']) for row in result['evaluations']]


def run_benchmark(*, repeats=5, seed=20261124):
    """Current, 16/64 calls, exhaustive <=6; timings include public rebuilds."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be positive')
    rows, invariance = [], []
    for name, game, selected, notes in _fixtures():
        before_hash = game.state_hash()
        view = game.player_view(0x09184)
        definitions = [('current', 1, False), ('bounded_16', 16, False), ('bounded_64', 64, False)]
        if len(view['jokers']) <= 6:
            definitions.append(('exhaustive', 1, True))
        methods = {}
        for method, budget, exhaustive in definitions:
            results = [recommend_order(view, selected, budget=budget, seed=seed, exhaustive=exhaustive)
                       for _ in range(repeats)]
            result = results[0]
            if not all(_semantic_result(r) == _semantic_result(result) for r in results[1:]):
                raise AssertionError(f'non-reproducible recommendation: {name}/{method}')
            durations = [r['latency_ms'] for r in results]
            result['latency_ms'] = dict(p50=float(np.percentile(durations, 50)),
                                        p95=float(np.percentile(durations, 95)), samples=durations)
            result['latency_scope'] = 'sanitization, independent public rebuild, all candidates, public side effects'
            methods[method] = result
        oracle = methods.get('exhaustive')
        comparable = oracle is not None and oracle['exactness']['eligible']
        for result in methods.values():
            result['oracle_immediate_score_regret'] = (
                oracle['chosen']['score']-result['chosen']['score'] if comparable else None)
            result['oracle_is_global_value_oracle'] = False
        hidden_other = _perturbed_hidden(game)
        other_view = hidden_other.player_view(0x09184)
        public_equal = sanitize_public_view(view) == sanitize_public_view(other_view)
        other = recommend_order(other_view, selected, budget=16, seed=seed)
        semantic_equal = _semantic_result(other) == _semantic_result(methods['bounded_16'])
        unchanged = game.state_hash() == before_hash
        check = dict(fixture=name, public_views_equal=public_equal,
                     recommendations_equal=semantic_equal, original_game_unchanged=unchanged)
        invariance.append(check)
        if not (public_equal and semantic_equal and unchanged):
            raise AssertionError(f'public boundary audit failed: {check}')
        rows.append(dict(name=name, joker_count=len(view['jokers']), notes=notes,
                         initial_jokers=[c['key'] for c in view['jokers']],
                         input_public_view=sanitize_public_view(view), methods=methods))
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    import balatro_native
    import jackdaw
    summary = dict(fixtures=len(rows), deterministic_oracle_fixtures=sum(
        'exhaustive' in row['methods'] and row['methods']['exhaustive']['exactness']['eligible'] for row in rows),
        bounded_16_score_improvements=sum(row['methods']['bounded_16']['chosen']['score'] >
            row['methods']['current']['chosen']['score'] for row in rows),
        bounded_64_score_improvements=sum(row['methods']['bounded_64']['chosen']['score'] >
            row['methods']['current']['chosen']['score'] for row in rows),
        stateful_tradeoff_fixtures=[row['name'] for row in rows
            if row['methods'].get('exhaustive', row['methods']['bounded_64'])['has_distinct_persistent_outcomes']])
    return dict(format='balatroai_ordering_audit_v1', source_revision=revision,
                source_file_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                engine_reference_commit=ENGINE_REFERENCE, jackdaw_path=jackdaw.__file__,
                native_sanitizer_path=balatro_native.__file__, independent_seed=seed,
                repetitions=repeats, scenario='low_chance_scenario', summary=summary,
                fixture_scope='constructed mechanics boards; not organic run or mastery evidence',
                timing_scope='repeated same-seed offline recommendations; no GPU or production training',
                invariance=dict(passed=True, perturbations=['hidden_rng', 'hidden_deck_order'], checks=invariance),
                limitations=['No expectation, uncertainty bound, run-value optimum or original-game parity claim.',
                             'Search only Joker order; selected subset and both playing-card orders stay fixed.',
                             'Exactness eligibility is conservative and specific to the supported mechanics.',
                             'Persistent consequences are synthetic Low-scenario public state differences.',
                             'The first timing sample is not discarded; fixed call budgets include identity.'],
                fixtures=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='runtime/ordering-audit.json')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261124)
    args = parser.parse_args()
    report = run_benchmark(repeats=args.repeats, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(output=str(output), **report['summary']), sort_keys=True))


if __name__ == '__main__':
    main()
