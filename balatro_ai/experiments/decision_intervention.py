"""Paired frozen-policy prior/reorder interventions on fresh validation games.

No optimizer, candidate-generation change, simulator helper action, or hidden
state is used. Removed reorder choices affect only the final policy mask.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, model_from_config
from balatro_ai.env import NativeEnv
from balatro_ai.evaluate import atomic_json
from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, public_seed_for, seed_for
from balatro_ai.experiments.information_intervention import (
    QualityError, _check_packet, _distribution, _snapshot_sources, _source_paths,
    _verify_sources, _weight_hash, outcome_metrics,
)
from balatro_ai.model import to_tensors
from balatro_ai.public_calculators import PUBLIC_ARITHMETIC_NAMES, public_action_arithmetic

PROTOCOL = 'frozen-prior-reorder-intervention-v1'
MODES = ('baseline', 'prior_off', 'no_free', 'both')


def free_reorders(candidates):
    kind = candidates[..., 0]
    return ((kind >= 15) & (kind <= 20) & (kind == np.rint(kind)) &
            (candidates[..., 15] > 0))


def intervene_logits(logits, candidates, mask, mode, score_prior):
    """Return copied logits, effective mask and all-free fallback flags."""
    if mode not in MODES:
        raise ValueError(f'unknown decision intervention mode: {mode}')
    legal = np.asarray(mask, bool)
    changed = np.asarray(logits).copy()
    if changed.shape != legal.shape or not legal.any(axis=1).all():
        raise ValueError('policy needs matching logits/masks and at least one legal action')
    c = np.where(legal[..., None], np.asarray(candidates), 0.)
    if c.shape[:2] != legal.shape or c.shape[-1] != 40:
        raise ValueError('decision intervention requires the public candidate layout')
    if mode in ('prior_off', 'both'):
        changed -= float(score_prior) * c[..., 7] * np.clip(c[..., 10], 0., 1.)
    effective = legal.copy()
    fallback = np.zeros(len(legal), dtype=bool)
    if mode in ('no_free', 'both'):
        effective &= ~free_reorders(c)
        fallback = ~effective.any(axis=1)
        effective[fallback] = legal[fallback]
    changed[~effective] = -np.inf
    if not np.isfinite(changed[effective]).all():
        raise ValueError('policy has nonfinite legal logits')
    return changed, effective, fallback


def trial_plan(episodes=32, index_start=40000, decks=DECKS):
    if episodes < 1 or index_start < 0 or not decks or len(set(decks)) != len(decks):
        raise ValueError('positive episodes, nonnegative indices and unique decks are required')
    return [dict(deck=deck, stake=1, split='validation', index=index,
                 seed=seed_for('validation', deck, 1, index),
                 public_sampler_seed=str(public_seed_for('validation', deck, 1, index)))
            for deck in decks for index in range(index_start, index_start + episodes)]


def _merge(total, values):
    for key, value in values.items():
        if isinstance(value, dict):
            _merge(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value


def _decision_counts(packet, actions, effective, fallback):
    c = packet['candidates']
    legal = np.asarray(packet['mask'], bool)
    chosen = c[np.arange(len(c)), actions]
    free = free_reorders(chosen)
    offered_free = free_reorders(c)
    preview = (chosen[:, 0] == 0) & (chosen[:, 7] > 0)
    certified = preview & (chosen[:, 19] > 0)
    return dict(raw_decisions=np.ones(len(c), bool),
                meaningful_decisions=~free & ((legal & ~offered_free).sum(1) >= 2),
                free_reorders=free, nonfree_decisions=~free,
                tactical_decisions=packet['meta'][:, 0] == 1,
                original_multiple_choices=legal.sum(1) > 1,
                effective_multiple_choices=effective.sum(1) > 1,
                free_cap_states=packet['global'][:, 1110] >= 1.,
                no_free_fallbacks=fallback, chosen_play_previews=preview,
                chosen_preview_certified=certified,
                chosen_preview_conditional=preview & (chosen[:, 12] > 0),
                chosen_preview_chance_varies=preview & (chosen[:, 13] > 0),
                chosen_preview_low_reaches_target=preview & (chosen[:, 10] >= 1),
                chosen_certified_preview_reaches_target=certified & (chosen[:, 10] >= 1))


def _arithmetic_counts(obs, packet, actions, active):
    features = public_action_arithmetic(obs).float().cpu().numpy()
    legal = np.asarray(packet['mask'], bool) & active[:, None]
    if not np.isfinite(features[legal]).all():
        raise QualityError('nonfinite public arithmetic', {})
    selected = features[np.arange(len(features)), actions]
    columns = {name:i for i, name in enumerate(PUBLIC_ARITHMETIC_NAMES)}
    known = features[..., columns['quoted_cash_known']] > 0
    chosen_known = selected[:, columns['quoted_cash_known']] > 0
    interest_delta = selected[:, columns['quoted_interest_delta']]
    quoted_log = selected[:, columns['quoted_cash_delta_log']]
    cash_delta = np.sign(quoted_log) * np.expm1(np.abs(quoted_log)*4)
    kinds = packet['candidates'][np.arange(len(features)), actions, 0]
    return dict(states=int(active.sum()), legal_candidate_rows=int(legal.sum()),
                multiple_choice_states=int((active & (legal.sum(1) > 1)).sum()),
                states_with_quotes=int((active & (known & legal).any(1)).sum()),
                known_cash_candidate_rows=int((known & legal).sum()),
                chosen_quotes=int((active & chosen_known).sum()),
                chosen_quoted_purchases=int((active & chosen_known & np.isin(kinds, (8, 12, 13, 22))).sum()),
                chosen_quoted_sales=int((active & chosen_known & np.isin(kinds, (9, 10))).sum()),
                chosen_quoted_rerolls=int((active & chosen_known & (kinds == 5)).sum()),
                chosen_interest_decreases=int((active & chosen_known & (interest_delta < 0)).sum()),
                chosen_interest_increases=int((active & chosen_known & (interest_delta > 0)).sum()),
                quoted_cash_delta_sum=float(cash_delta[active & chosen_known].sum(dtype=np.float64)),
                feature_presence={name:dict(candidate_nonzero=int(((features[..., i] != 0) & legal).sum()),
                                                   chosen_nonzero=int(((selected[:, i] != 0) & active).sum()))
                                  for i, name in enumerate(PUBLIC_ARITHMETIC_NAMES)})


def _metrics(rows, trials):
    metrics = outcome_metrics(rows, trials)
    metrics['reach_ante6'] = sum(row['max_ante'] >= 6 for row in rows)/len(rows)
    for cell in metrics['cells']:
        group = [row for row in rows if row['deck'] == cell['deck']]
        cell['reach_ante6'] = sum(row['max_ante'] >= 6 for row in group)/len(group)
        cell['mean_furthest_cleared'] = sum(row['furthest_cleared'] for row in group)/len(group)
    return metrics


@torch.inference_mode()
def evaluate_mode(model, schema, config, trials, mode, *, device='cuda', num_envs=64,
                  threads=4, on_chunk=None):
    if mode not in MODES or min(num_envs, threads) < 1 or not trials or model.training:
        raise ValueError('evaluation needs valid mode/counts/trials and an eval model')
    if schema.get('schema_version') != 6:
        raise ValueError('decision intervention requires a schema6 checkpoint')
    nested = config.get('env', {})
    native = {key:int(nested.get(key, config.get(key, default))) for key, default in
              (('candidates', 64), ('preview_budget', 16), ('max_steps', 1500))}
    result = dict(status='running', episodes=[], behavior={}, action_types={}, same_state={}, arithmetic={})
    if mode == 'baseline':
        result['same_state'] = {key:dict(states=0, action_disagreements=0, no_free_fallbacks=0)
                                for key in MODES if key != 'baseline'}
    started = time.perf_counter()
    for offset in range(0, len(trials), num_envs):
        chunk = trials[offset:offset+num_envs]
        n = len(chunk)
        env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[1],
                        decks=list(dict.fromkeys(row['deck'] for row in chunk)), **native)
        if any(schema.get(key) != env.spec().get(key) for key in SCHEMA_KEYS):
            raise ValueError('checkpoint schema differs from installed native engine')
        packet = env.reset_fixed([row['seed'] for row in chunk], [row['stake'] for row in chunk],
                                 [row['deck'] for row in chunk],
                                 public_seeds=[int(row['public_sampler_seed']) for row in chunk])
        _check_packet(packet, mode, chunk, 0)
        finished = np.zeros(n, bool)
        lane_counts = [{} for _ in chunk]
        lane_types = [{} for _ in chunk]
        previews = [[] for _ in chunk]
        step = 0
        while not finished.all():
            step += 1
            if step > native['max_steps'] + 1:
                raise QualityError('native environment exceeded its step limit', dict(mode=mode, trials=chunk))
            active = ~finished
            obs = to_tensors(packet, device)
            original = model(obs)[0].float().cpu().numpy()
            logits, effective, fallback = intervene_logits(original, packet['candidates'], packet['mask'],
                                                           mode, model.score_prior)
            actions, _ = _distribution(logits, effective)
            counts = _decision_counts(packet, actions, effective, fallback)
            following = env.step(actions)
            # Finished autoreset lanes are excluded from all reported denominators;
            # any engine fault in those lanes still invalidates the experiment.
            _check_packet(following, mode, chunk, step)
            for key, values in counts.items():
                result['behavior'][key] = result['behavior'].get(key, 0) + int(values[active].sum())
            if mode == 'baseline':
                for other_mode, comparison in result['same_state'].items():
                    other, support, other_fallback = intervene_logits(
                        original, packet['candidates'], packet['mask'], other_mode, model.score_prior)
                    other_actions, _ = _distribution(other, support)
                    _merge(comparison, dict(states=int(active.sum()),
                                           action_disagreements=int((actions[active] != other_actions[active]).sum()),
                                           no_free_fallbacks=int(other_fallback[active].sum())))
                _merge(result['arithmetic'], _arithmetic_counts(obs, packet, actions, active))
            selected = packet['candidates'][np.arange(n), actions]
            for lane in np.flatnonzero(active):
                _merge(lane_counts[lane], {key:int(values[lane]) for key, values in counts.items()})
                kind = str(int(selected[lane, 0]))
                _merge(lane_types[lane], {kind:1})
                _merge(result['action_types'], {kind:1})
                if counts['chosen_play_previews'][lane]:
                    row = selected[lane]
                    previews[lane].append(dict(step=step, candidate_index=int(actions[lane]),
                                               certified_public_score=bool(row[19] > 0),
                                               conditional_on_hidden_world=bool(row[12] > 0),
                                               chance_varies=bool(row[13] > 0),
                                               log_score_low=float(row[8]), log_score_high=float(row[9]),
                                               low_score_remaining_ratio=float(row[10])))
            for episode in following['episodes']:
                lane = int(episode['env'])
                if not finished[lane]:
                    if episode['deck'] != chunk[lane]['deck'] or episode['stake'] != chunk[lane]['stake']:
                        raise QualityError('native episode deck/stake changed', dict(episode=episode, trial=chunk[lane]))
                    result['episodes'].append(dict(episode, **chunk[lane], mode=mode,
                                                   decision_diagnostics=lane_counts[lane],
                                                   action_types=lane_types[lane], chosen_successful_previews=previews[lane]))
                    finished[lane] = True
            packet = following
        result['seconds'] = time.perf_counter()-started
        if on_chunk is not None:
            on_chunk(result)
        del env
    result['metrics'] = _metrics(result['episodes'], trials)
    total = result['behavior']['raw_decisions']
    result['behavior']['free_reorder_share'] = result['behavior']['free_reorders']/total
    result['behavior']['free_cap_state_share'] = result['behavior']['free_cap_states']/total
    for comparison in result['same_state'].values():
        comparison['action_disagreement_rate'] = comparison['action_disagreements']/comparison['states']
    result['status'] = 'completed'
    return result


def paired_outcomes(by_mode, trials):
    for rows in by_mode.values():
        _metrics(rows, trials)
    if 'baseline' not in by_mode:
        return {}
    identity = lambda row:(row['deck'], row['stake'], row['index'])
    base = {identity(row):row for row in by_mode['baseline']}
    result = {}
    for mode, rows in by_mode.items():
        if mode == 'baseline':
            continue
        pairs = [(base[identity(row)], row) for row in rows]
        n = len(pairs)
        result[mode] = dict(pairs=n,
            baseline_wins_alternative_loses=sum(bool(a['won']) and not b['won'] for a,b in pairs),
            baseline_loses_alternative_wins=sum(not a['won'] and bool(b['won']) for a,b in pairs),
            alternative_minus_baseline_win_rate=sum(int(b['won'])-int(a['won']) for a,b in pairs)/n,
            **{f'alternative_minus_baseline_mean_{key}':sum(b[key]-a[key] for a,b in pairs)/n
               for key in ('max_ante', 'rounds', 'furthest_cleared')},
            **{f'alternative_minus_baseline_reach_ante{ante}':sum(int(b['max_ante'] >= ante)-int(a['max_ante'] >= ante)
                                                               for a,b in pairs)/n for ante in (2,4,6,8)})
    return result


def run(args):
    if min(args.num_envs, args.threads, args.torch_threads) < 1:
        raise ValueError('positive batch/thread counts are required')
    modes = tuple(getattr(args, 'modes', MODES))
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError('unique supported intervention modes are required')
    trials = trial_plan(args.episodes, args.index_start, getattr(args, 'decks', DECKS))
    checkpoint, output = Path(args.checkpoint).resolve(), Path(args.output).resolve()
    artifacts = output.with_name(output.stem+'-artifacts')
    progress_path = output.with_name(output.stem+'-progress.json')
    if output.exists() or artifacts.exists() or progress_path.exists():
        raise ValueError('intervention output or artifact directory already exists; use a new output name')
    torch.set_num_threads(args.torch_threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    contents = checkpoint.read_bytes()
    state = torch.load(io.BytesIO(contents), map_location='cpu', weights_only=False)
    schema, config = state.get('schema', {}), state.get('config', {})
    if state.get('format_version') != 1 or schema.get('schema_version') != 6 or schema.get('action_version') != 3:
        raise ValueError('decision intervention requires a schema6/action3 checkpoint')
    model = model_from_config(schema, config)
    model.load_state_dict(state['model'])
    model.to(device).eval().requires_grad_(False)
    before_weights = _weight_hash(model)
    artifacts.mkdir(parents=True, exist_ok=False)
    (artifacts/'checkpoint.pt').write_bytes(contents)
    paths = _source_paths()
    source = _snapshot_sources(paths, artifacts/'sources')
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    report = dict(protocol=PROTOCOL, status='running', quality_valid=False, seed_schema=SEED_SCHEMA,
                  checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(contents).hexdigest(),
                  config=config, config_sha256=config_hash, schema=schema,
                  checkpoint_progress=state.get('progress', {}), model_state_sha256=before_weights,
                  source=source, artifacts_directory=artifacts.name, device=device,
                  native_threads=args.threads, torch_threads=args.torch_threads, num_envs=args.num_envs,
                  training_updates=0, action_selection='greedy', precision='fp32', trials=trials,
                  modes_requested=list(modes), expected_episodes_per_mode=len(trials), modes={},
                  episodes_per_deck=args.episodes, validation_index_start=args.index_start,
                  validation_index_stop_exclusive=args.index_start+args.episodes,
                  started_at=time.time(), limitations=[
                      'These are frozen-policy interventions; they do not measure retrained feature importance.',
                      'Prior-off subtracts only the existing additive score prior; preview observations remain visible.',
                      'No-free changes only the final policy mask; the candidate table, pruning and six-action budget are unchanged.',
                      'If every legal action is a free reorder, no-free restores the original mask and reports that fallback.',
                      'Low/high preview endpoints are conditional scenarios, not global score bounds or win probabilities.',
                      'Arithmetic quotes hold current interest rules fixed and do not predict transaction triggers or future income.',
                      'Any engine fault, including an already-finished autoreset lane, invalidates the experiment.',
                      'Baseline wall time includes same-state and arithmetic diagnostics; mode wall times are not throughput comparisons.',
                  ])
    atomic_json(output, report)
    atomic_json(progress_path, dict(status='running', mode=None, completed=0, expected=len(trials), heartbeat=time.time()))
    started = time.perf_counter()
    results = {}
    current_mode = None
    try:
        for mode in modes:
            current_mode = mode
            json_path, lines_path = artifacts/(mode+'.json'), artifacts/(mode+'.jsonl')
            lines_path.touch(exist_ok=False)
            written = 0
            def save_partial(partial):
                nonlocal written
                with lines_path.open('a', encoding='utf-8') as stream:
                    for row in partial['episodes'][written:]:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                written = len(partial['episodes'])
                summary = {key:value for key,value in partial.items() if key != 'episodes'}
                summary.update(completed_episodes=written, episode_records=lines_path.name)
                atomic_json(json_path, summary)
                report['modes'][mode] = dict(summary, result_file=json_path.name)
                atomic_json(output, report)
                atomic_json(progress_path, dict(status='running', mode=mode, completed=written,
                                                expected=len(trials), heartbeat=time.time(),
                                                seconds=time.perf_counter()-started))
                print(json.dumps(dict(mode=mode, completed=written, expected=len(trials),
                                      seconds=time.perf_counter()-started)), flush=True)
            results[mode] = evaluate_mode(model, schema, config, trials, mode, device=device,
                                          num_envs=args.num_envs, threads=args.threads, on_chunk=save_partial)
            save_partial(results[mode])
            if _weight_hash(model) != before_weights:
                raise ValueError('model weights changed during the frozen decision intervention')
        report['paired'] = paired_outcomes({mode:value['episodes'] for mode,value in results.items()}, trials)
        _verify_sources(paths, source)
        report.update(status='completed', quality_valid=True, model_weights_unchanged=True,
                      seconds=time.perf_counter()-started, completed_at=time.time())
        atomic_json(output, report)
        atomic_json(progress_path, dict(status='completed', mode=current_mode, completed=len(trials),
                                        expected=len(trials), heartbeat=time.time(), seconds=report['seconds']))
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc), evidence=getattr(exc, 'evidence', None))
        report.update(status='failed', quality_valid=False, seconds=time.perf_counter()-started, error=error)
        atomic_json(output, report)
        if current_mode is not None:
            partial = report['modes'].get(current_mode, {})
            atomic_json(artifacts/(current_mode+'.json'), dict(partial, status='failed', quality_valid=False, error=error))
        atomic_json(progress_path, dict(status='failed', mode=current_mode, heartbeat=time.time(), error=error))
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cuda')
    parser.add_argument('--episodes', type=int, default=32, help='Episodes per deck at White Stake')
    parser.add_argument('--index-start', type=int, default=40000)
    parser.add_argument('--decks', nargs='+', choices=DECKS, default=list(DECKS))
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--num-envs', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--torch-threads', type=int, default=1)
    report = run(parser.parse_args(argv))
    print(json.dumps(dict(status=report['status'], quality_valid=report['quality_valid'],
                          modes={mode:result['metrics'] for mode,result in report['modes'].items()})), flush=True)


if __name__ == '__main__':
    main()
