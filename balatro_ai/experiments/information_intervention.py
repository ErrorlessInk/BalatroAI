"""Frozen schema-4/5/6 input interventions on 480 reserved White validation trials.

Run full, mask_deck and mask_history with identical game/public seeds at indices
10000..10031 for every standard deck. No optimizer or training updates are used.
The full trajectory additionally evaluates both masks at each identical state.
This is an input intervention: the unmodified candidate generator still uses
draw information, and zeroed inputs can be outside the training distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import io
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, _revision, model_from_config
from balatro_ai.env import NativeEnv
from balatro_ai.evaluate import atomic_json
from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, public_seed_for, seed_for, summarize_cell, wilson_interval
from balatro_ai.model import to_tensors

PROTOCOL = 'frozen-public-information-intervention-v1'
GLOBAL_WIDTHS = {4: 1112, 5: 1171, 6: 1171}
MODES = ('full', 'mask_deck', 'mask_history')
START_INDEX = 10000
EPISODES_PER_DECK = 32
FAULT_KEYS = ('refusals', 'rebuild_errors', 'overflows')
NATURAL = {'win', 'loss', 'won', 'lost'}
TRIAL_KEYS = ('deck', 'stake', 'split', 'index', 'seed', 'public_sampler_seed')


def mask_observation(packet, mode):
    """Copy only changed arrays; never change engine state, candidate support or tapes."""
    if mode not in MODES:
        raise ValueError(f'unknown information intervention mode: {mode}')
    if (packet['global'].shape[-1] not in GLOBAL_WIDTHS.values() or packet['entities'].shape[-1] != 57
            or packet['candidates'].shape[-1] != 40 or packet['inventory'].shape[-2:] != (128, 8)):
        raise ValueError('information intervention requires a supported schema-4/5/6 observation layout')
    masked = dict(packet)
    if mode == 'mask_deck':
        masked['global'] = packet['global'].copy()
        for start, stop in ((230, 232), (256, 984), (1104, 1110)):
            masked['global'][:, start:stop] = 0
        # The old block already includes Red-Seal Steel at606:620 and970:984.
        masked['inventory'] = np.zeros_like(packet['inventory'])
        masked['candidates'] = packet['candidates'].copy()
        masked['candidates'][:, :, 32:40] = 0
    elif mode == 'mask_history':
        masked['global'] = packet['global'].copy()
        masked['global'][:, 1092:1104] = 0
        masked['global'][:, 1112:] = 0
        masked['entities'] = packet['entities'].copy()
        masked['entities'][:, :, 56] = 0
    return masked


def trial_plan():
    return [dict(deck=deck, stake=1, split='validation', index=index,
                 seed=seed_for('validation', deck, 1, index),
                 public_sampler_seed=str(public_seed_for('validation', deck, 1, index)))
            for deck in DECKS for index in range(START_INDEX, START_INDEX + EPISODES_PER_DECK)]


def _distribution(logits, legal):
    x, legal = np.asarray(logits, np.float64), np.asarray(legal, bool)
    if x.ndim != 2 or x.shape != legal.shape or not legal.any(axis=1).all():
        raise ValueError('policy requires matching logits/masks and at least one legal action per state')
    if not np.isfinite(x[legal]).all():
        raise ValueError('policy has nonfinite legal logits')
    x = np.where(legal, x, -np.inf)
    actions = x.argmax(axis=1)
    shifted = x - x.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return actions, logp


def policy_comparison(reference, alternative, legal, active):
    """KL(full || masked), in nats, on exactly the same legal candidate table."""
    legal, active = np.asarray(legal, bool), np.asarray(active, bool)
    a, p = _distribution(reference, legal)
    b, q = _distribution(alternative, legal)
    delta = np.zeros_like(p)
    np.subtract(p, q, out=delta, where=legal)  # Do not subtract -inf padding.
    kl = np.maximum(0., (np.exp(p) * delta).sum(axis=1))[active]
    return dict(states=int(active.sum()), action_disagreements=int((a[active] != b[active]).sum()),
                kl_sum=float(kl.sum()), max_kl=float(kl.max()) if len(kl) else 0.)


def behavior_counts(packet, logits, active):
    """Describe greedy actions and conditional preview events, never claim certified wins."""
    legal, active = np.asarray(packet['mask'], bool), np.asarray(active, bool)
    actions, logp = _distribution(logits, legal)
    c = packet['candidates']
    tactical = active & (packet['meta'][:, 0] == 1)
    chosen = c[np.arange(len(c)), actions]
    free = (chosen[:, 15] > 0) & np.isin(chosen[:, 0], (15, 16, 17, 18, 19, 20))
    # Native features.rs:7=preview present;10=low score/remaining target;0=action type.
    clear = legal & (c[:, :, 0] == 0) & (c[:, :, 7] > 0) & (c[:, :, 10] >= 1)
    opportunities = tactical & clear.any(axis=1)
    chosen_clear = clear[np.arange(len(c)), actions]
    mass = (np.exp(logp) * clear).sum(axis=1)
    return dict(decisions=int(active.sum()), tactical_decisions=int(tactical.sum()),
                tactical_free_reorders=int((tactical & free).sum()),
                preview_low_clear_opportunities=int(opportunities.sum()),
                preview_low_clear_chosen=int((opportunities & chosen_clear).sum()),
                preview_low_clear_probability_sum=float(mass[opportunities].sum()))


def _merge(total, counts):
    for key, value in counts.items():
        total[key] = max(total.get(key, 0), value) if key == 'max_kl' else total.get(key, 0) + value


def summarize_behavior(counts):
    tactical = counts.get('tactical_decisions', 0)
    opportunities = counts.get('preview_low_clear_opportunities', 0)
    return dict(counts,
                tactical_free_reorder_share=counts.get('tactical_free_reorders', 0)/tactical if tactical else None,
                preview_low_clear_availability_rate=opportunities/tactical if tactical else None,
                preview_low_clear_chosen_rate=counts.get('preview_low_clear_chosen', 0)/opportunities if opportunities else None,
                preview_low_clear_probability_mean=counts.get('preview_low_clear_probability_sum', 0.)/opportunities if opportunities else None)


def _identity(row):
    return row['deck'], row['stake'], row['index']


def outcome_metrics(rows, trials):
    expected = {_identity(row):row for row in trials}
    if (not trials or len(expected) != len(trials) or len(rows) != len(trials)
            or len({_identity(row) for row in rows}) != len(rows)):
        raise ValueError('quality failure: incomplete or duplicate intervention trials')
    for row in rows:
        trial = expected.get(_identity(row))
        if trial is None or any(row.get(key) != trial[key] for key in TRIAL_KEYS):
            raise ValueError('quality failure: intervention trial identity or seed changed')
        if (row.get('reason') not in NATURAL or row.get('truncated', False)
                or bool(row.get('won')) != (row.get('reason') in {'win', 'won'})):
            raise ValueError('quality failure: intervention trial was censored or mislabeled')
        for key in ('ante', 'max_ante', 'rounds', 'furthest_cleared', 'steps'):
            if key not in row or not math.isfinite(float(row[key])) or float(row[key]) < 0:
                raise ValueError(f'quality failure: invalid or missing episode {key}')
        if row['max_ante'] < row['ante'] or row['furthest_cleared'] > 24:
            raise ValueError('quality failure: inconsistent episode history')
    n, wins = len(rows), sum(bool(row['won']) for row in rows)
    low, high = wilson_interval(wins, n)
    cells = [summarize_cell(deck, 1, [r for r in rows if r['deck'] == deck])
             for deck in DECKS if any(r['deck'] == deck for r in rows)]
    return dict(quality_valid=True, attempts=n, episodes=n, censored=0, wins=wins,
                win_rate=wins/n, ci_low=low, ci_high=high,
                mean_ante=sum(r['ante'] for r in rows)/n,
                mean_max_ante=sum(r['max_ante'] for r in rows)/n,
                mean_rounds=sum(r['rounds'] for r in rows)/n,
                mean_furthest_cleared=sum(r['furthest_cleared'] for r in rows)/n,
                **{f'reach_ante{a}':sum(r['max_ante'] >= a for r in rows)/n for a in (2, 4, 8)},
                reach_uses_legacy_terminal_ante=False, cells=cells)


def paired_outcomes(by_mode, trials):
    if set(by_mode) != set(MODES):
        raise ValueError('paired outcomes require all three intervention modes')
    indexed = {}
    for mode, rows in by_mode.items():
        outcome_metrics(rows, trials)
        indexed[mode] = {_identity(row):row for row in rows}
    episodes = [dict(trial, outcomes={mode:indexed[mode][_identity(trial)] for mode in MODES})
                for trial in trials]
    comparisons = {}
    for mode in MODES[1:]:
        pairs = [(row['outcomes']['full'], row['outcomes'][mode]) for row in episodes]
        n = len(pairs)
        comparisons[mode] = dict(
            pairs=n,
            full_wins_mask_loses=sum(bool(a['won']) and not b['won'] for a, b in pairs),
            full_loses_mask_wins=sum(not a['won'] and bool(b['won']) for a, b in pairs),
            full_minus_mask_win_rate=sum(int(a['won'])-int(b['won']) for a, b in pairs)/n,
            **{f'full_minus_mask_mean_{key}':sum(a[key]-b[key] for a, b in pairs)/n
               for key in ('max_ante', 'rounds', 'furthest_cleared')},
            **{f'full_minus_mask_reach_ante{ante}':sum(int(a['max_ante'] >= ante)-int(b['max_ante'] >= ante)
                                                    for a, b in pairs)/n for ante in (2, 4, 8)})
    return dict(episodes=episodes, comparisons=comparisons)


class QualityError(ValueError):
    def __init__(self, message, evidence):
        super().__init__('quality failure: '+message)
        self.evidence = evidence


def _check_packet(packet, mode, chunk, step):
    faults = {key:int(packet['stats'].get(key, 0)) for key in FAULT_KEYS}
    bad_episode = any(row.get('reason') not in NATURAL or row.get('truncated', False)
                      for row in packet.get('episodes', []))
    if any(faults.values()) or bad_episode:
        raise QualityError('native faults or censored episodes',
                           dict(mode=mode, step=step, trials=chunk, faults=faults,
                                episodes=packet.get('episodes', [])))


@torch.inference_mode()
def evaluate_mode(model, schema, config, trials, mode, *, device='cpu', num_envs=32, threads=4,
                  on_chunk=None):
    """Independent greedy trajectories; masked-policy sensitivity uses full states only."""
    if mode not in MODES or num_envs < 1 or threads < 1 or not trials or model.training:
        raise ValueError('evaluation needs a valid mode, positive batch/thread counts and a frozen eval model')
    nested = config.get('env', {})
    native = {key:int(nested.get(key, config.get(key, default))) for key, default in
              (('candidates', 64), ('preview_budget', 16), ('max_steps', 1500))}
    result = dict(status='running', episodes=[], behavior={}, same_state={},
                  native_faults=dict.fromkeys(FAULT_KEYS, 0))
    if mode == 'full':
        result['same_state'] = {key:dict(behavior={}) for key in MODES[1:]}
    started = time.perf_counter()
    for offset in range(0, len(trials), num_envs):
        chunk = trials[offset:offset+num_envs]
        env = NativeEnv(num_envs=len(chunk), num_threads=threads, seed=880301, stakes=[1],
                        decks=list(dict.fromkeys(row['deck'] for row in chunk)), **native)
        if any(schema.get(key) != env.spec().get(key) for key in SCHEMA_KEYS):
            raise ValueError('checkpoint schema differs from installed native engine')
        packet = env.reset_fixed([r['seed'] for r in chunk], [r['stake'] for r in chunk],
                                 [r['deck'] for r in chunk],
                                 public_seeds=[int(r['public_sampler_seed']) for r in chunk])
        _check_packet(packet, mode, chunk, 0)
        finished = np.zeros(len(chunk), dtype=bool)
        step = 0
        while not finished.all():
            step += 1
            if step > native['max_steps'] + 1:
                raise QualityError('native environment exceeded its step limit', dict(mode=mode, trials=chunk))
            active = ~finished
            logits = model(to_tensors(mask_observation(packet, mode), device))[0].float().cpu().numpy()
            actions, _ = _distribution(logits, packet['mask'])
            _merge(result['behavior'], behavior_counts(packet, logits, active))
            if mode == 'full':
                for alternative in MODES[1:]:
                    other = model(to_tensors(mask_observation(packet, alternative), device))[0].float().cpu().numpy()
                    target = result['same_state'][alternative]
                    _merge(target, policy_comparison(logits, other, packet['mask'], active))
                    _merge(target['behavior'], behavior_counts(packet, other, active))
            packet = env.step(actions)
            # Conservative: faults even in already-finished automatic-reset lanes invalidate
            # the batch. Such lanes never enter outcome or policy-diagnostic denominators.
            _check_packet(packet, mode, chunk, step)
            for episode in packet['episodes']:
                lane = int(episode['env'])
                if not finished[lane]:
                    if episode['deck'] != chunk[lane]['deck'] or episode['stake'] != chunk[lane]['stake']:
                        raise QualityError('native episode deck/stake changed', dict(episode=episode, trial=chunk[lane]))
                    result['episodes'].append(dict(episode, **chunk[lane]))
                    finished[lane] = True
        result['seconds'] = time.perf_counter() - started
        if on_chunk is not None:
            on_chunk(result)
        del env
    result['metrics'] = outcome_metrics(result['episodes'], trials)
    result['behavior'] = summarize_behavior(result['behavior'])
    for row in result['same_state'].values():
        row['action_disagreement_rate'] = row['action_disagreements']/row['states'] if row['states'] else None
        row['kl_mean'] = row['kl_sum']/row['states'] if row['states'] else None
        row['behavior'] = summarize_behavior(row['behavior'])
    result['status'] = 'completed'
    return result


def _source_paths():
    """Complete source files, plus the installed native binary, rather than a git diff."""
    import balatro_native
    root = Path(__file__).resolve().parents[2]
    files = {}
    for directory, suffixes in [('balatro_ai', {'.py'}), ('tests', {'.py'}), ('native/src', {'.rs'}),
                                ('vendor/jackdaw/crates', {'.rs', '.toml'}),
                                ('vendor/jackdaw/xtask', {'.rs', '.toml'})]:
        for path in (root/directory).rglob('*'):
            if path.is_file() and path.suffix in suffixes:
                files[path.relative_to(root).as_posix()] = path
    for name in ('pyproject.toml', 'native/Cargo.toml', 'native/Cargo.lock', 'native/pyproject.toml',
                 'vendor/jackdaw/Cargo.toml', 'vendor/jackdaw/Cargo.lock'):
        path = root/name
        if path.is_file():
            files[name] = path
    module = Path(balatro_native.__file__).resolve()
    binary = lambda path: any(str(path).endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)
    binaries = [module] if binary(module) else [path for path in module.parent.iterdir() if binary(path)]
    if not binaries:
        raise ValueError('cannot identify the installed native binary for source provenance')
    for path in dict.fromkeys([module, *binaries]):
        files['native-runtime/'+path.name] = path
    return files


def _snapshot_sources(paths, destination):
    manifest = {}
    destination.mkdir(parents=True, exist_ok=False)
    for name, path in sorted(paths.items()):
        raw = path.read_bytes()
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        manifest[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(sha256=fingerprint, files=manifest,
                scope='Complete project Python/test files, native Rust, vendored Jackdaw Rust/workspace files, and installed native binary.')


def _verify_sources(paths, manifest):
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'][name]['sha256']:
            raise ValueError('source changed during the frozen intervention: '+name)


def _weight_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def run(args):
    if min(args.num_envs, args.threads, args.torch_threads) < 1:
        raise ValueError('batch size and thread counts must be positive')
    checkpoint, output = Path(args.checkpoint).resolve(), Path(args.output).resolve()
    artifacts = output.with_name(output.stem+'-artifacts')
    if output.exists() or artifacts.exists():
        raise ValueError('intervention output or artifact directory already exists; use a new output name')
    torch.set_num_threads(args.torch_threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    content = checkpoint.read_bytes()
    state = torch.load(io.BytesIO(content), map_location='cpu', weights_only=False)
    schema, config = state.get('schema', {}), state.get('config', {})
    version = schema.get('schema_version')
    required = dict(action_version=3, global_dim=GLOBAL_WIDTHS.get(version), entity_dim=57,
                    entity_count=96, candidate_dim=40, inventory_count=128, inventory_dim=8)
    if (state.get('format_version') != 1 or version not in GLOBAL_WIDTHS
            or any(schema.get(key) != value for key, value in required.items())):
        raise ValueError('information intervention requires a matching schema-4/5/6/action-3 checkpoint')
    model = model_from_config(schema, config)
    model.load_state_dict(state['model'])
    model.to(device).eval().requires_grad_(False)
    before_weights = _weight_hash(model)
    artifacts.mkdir(parents=True, exist_ok=False)
    (artifacts/'checkpoint.pt').write_bytes(content)
    paths = _source_paths()
    source = _snapshot_sources(paths, artifacts/'sources')
    trials = trial_plan()
    report = dict(protocol=PROTOCOL, status='running', quality_valid=False, seed_schema=SEED_SCHEMA,
                  started_at=time.time(), checkpoint=str(checkpoint),
                  checkpoint_sha256=hashlib.sha256(content).hexdigest(), schema=schema, config=config,
                  checkpoint_progress=state.get('progress', {}),
                  checkpoint_source_revision=state.get('source_revision'), source_revision=_revision(),
                  source=source, artifacts_directory=artifacts.name, model_state_sha256=before_weights,
                  device=device, native_threads=args.threads, torch_threads=args.torch_threads,
                  num_envs=args.num_envs, python=platform.python_version(), torch=str(torch.__version__),
                  numpy=np.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                  training_updates=0, action_selection='greedy', precision='fp32', trials=trials,
                  validation_index_start=START_INDEX, validation_index_stop_exclusive=START_INDEX+EPISODES_PER_DECK,
                  episodes_per_deck=EPISODES_PER_DECK, expected_episodes_per_mode=len(trials),
                  masks=dict(mask_deck=dict(global_slices=[[230,232],[256,984],[1104,1110]],
                                           red_seal_steel_slices_already_included=[[606,620],[970,984]],
                                           inventory='all zero', candidate_slice=[32,40]),
                             mask_history=dict(global_slice=[1092,1104],
                                               additional_global_slices=[[1112,1171]] if version in (5, 6) else [],
                                               entity_column=56)),
                  definitions=dict(same_state='KL(full || masked), nats; decision-weighted only on active full-trajectory states',
                                   tactical_free_reorder_share='chosen action15..20 with candidate15>0 / tactical decisions (meta0=1)',
                                   preview_low_clear='legal PlayHand (candidate0=0), preview present (candidate7>0), low-score/remaining-target >=1 (candidate10)',
                                   preview_low_clear_probability_mean='sum of softmax mass on preview-low-clear actions / tactical states with at least one such action'),
                  limitations=[
                      'Input intervention without retraining; zeroed inputs can be outside the training distribution.',
                      'mask_deck targets the listed inventory/outs/draw channels, not every deck-related clue: G27:29 draw/discard sizes, G159:211 discard suit/rank bitmap, and G227:229 current-hand draw proximity remain.',
                      'Candidate support, pruning, action tapes, score previews and score prior remain unmodified and can still carry draw information.',
                      'mask_history removes the listed round/Pillar cues and schema-5 public event counters. The original free-move budget, hand totals and cleared-stage history remain.',
                      'Preview-low-clear is conditional on the public reconstruction and its low-roll preview; it is not an unconditional safety guarantee.',
                      'Paired outcomes share game/public seeds but policies can visit different states; only same_state comparisons hold the state fixed.',
                      'Any native fault, including in an already-finished automatic-reset lane, invalidates the experiment.',
                      'Full-mode wall time includes two extra same-state policy evaluations per decision and is not comparable to masked-mode time as a throughput benchmark.',
                      'White Stake validation only; neither ordinary validation indices0..31 nor the test domain are evaluated.'
                  ], modes={})
    atomic_json(output, report)
    started = time.perf_counter()
    try:
        for mode in MODES:
            def progress(partial):
                report['modes'][mode] = partial
                atomic_json(output, report)
                print(json.dumps(dict(mode=mode, completed=len(partial['episodes']),
                                      expected=len(trials), seconds=partial['seconds'])), flush=True)
            report['modes'][mode] = evaluate_mode(model, schema, config, trials, mode, device=device,
                                                 num_envs=args.num_envs, threads=args.threads, on_chunk=progress)
            if _weight_hash(model) != before_weights:
                raise ValueError('model weights changed during a frozen input intervention')
            atomic_json(output, report)
        report['paired'] = paired_outcomes({mode:report['modes'][mode]['episodes'] for mode in MODES}, trials)
        _verify_sources(paths, source)
        report.update(status='completed', quality_valid=True, model_weights_unchanged=True,
                      seconds=time.perf_counter()-started, completed_at=time.time())
        atomic_json(output, report)
    except Exception as exc:
        report.update(status='failed', quality_valid=False, seconds=time.perf_counter()-started,
                      error=dict(type=type(exc).__name__, message=str(exc), evidence=getattr(exc, 'evidence', None)))
        atomic_json(output, report)
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu')
    parser.add_argument('--num-envs', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--torch-threads', type=int, default=1)
    args = parser.parse_args(argv)
    report = run(args)
    print(json.dumps(dict(status=report['status'], quality_valid=report['quality_valid'],
                          output=str(Path(args.output).resolve()),
                          metrics={mode:report['modes'][mode]['metrics'] for mode in MODES})), flush=True)


if __name__ == '__main__':
    main()
