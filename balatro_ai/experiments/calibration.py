"""Audit the win head on one initial public state per recorded validation run.

Example (CPU only, no games replayed):
    python -m balatro_ai.experiments.calibration --manifest runs/experiments/e2/manifest.json \
        --runs runs --output runs/experiments/e2/calibration.json

This independent audit never changes the frozen trainer, evaluator or experiment
manifest. It reads completed jobs only, and fails rather than dropping a job
whose checkpoint, natural outcomes, seed protocol or native engine does not match.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, model_from_config
from balatro_ai.env import NativeEnv
from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, public_seed_for
from balatro_ai.experiments.learning import PROTOCOL, source_identity, validate_evaluation
from balatro_ai.model import to_tensors
from balatro_ai.train import write_json


def calibration_metrics(probabilities, labels, bins=5, epsilon=1e-7):
    """Equal episode weights; prevalence baseline is a descriptive hindsight fit."""
    p, y = np.asarray(probabilities, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.shape != p.shape or not len(p):
        raise ValueError('calibration needs nonempty, matching one-dimensional predictions and labels')
    if not np.isfinite(p).all() or not np.isfinite(y).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('calibration probabilities must be finite and in [0,1]')
    if not np.isin(y, (0, 1)).all():
        raise ValueError('calibration labels must be binary completed outcomes')
    if not isinstance(bins, int) or bins < 1 or not 0 < epsilon < .5:
        raise ValueError('calibration needs positive bin count and 0 < epsilon < .5')

    def scores(values):
        clipped = np.clip(values, epsilon, 1-epsilon)
        return dict(brier=float(np.mean((values-y)**2)),
                    log_loss=float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))))

    prevalence = float(y.mean())
    always_loss = dict(probability=0., **scores(np.zeros_like(p)), ece=prevalence)
    prevalence_reference = dict(probability=prevalence, **scores(np.full_like(p, prevalence)), ece=0.)
    entries, ece = [], 0.
    assignments = np.minimum((p*bins).astype(np.int64), bins-1)
    for index in range(bins):
        selected = assignments == index
        count = int(selected.sum())
        predicted = float(p[selected].mean()) if count else None
        observed = float(y[selected].mean()) if count else None
        gap = abs(predicted-observed) if count else None
        if count:
            ece += count/len(p)*gap
        entries.append(dict(lower=index/bins, upper=(index+1)/bins, upper_inclusive=index == bins-1,
                            count=count, mean_probability=predicted, win_rate=observed, absolute_gap=gap))
    result = scores(p)
    reference = prevalence_reference['brier']
    return dict(episodes=len(p), wins=int(y.sum()), prevalence=prevalence,
                mean_probability=float(p.mean()), **result, ece=ece, bins=entries,
                binning='equal width; left closed, right open except the final bin',
                log_loss_epsilon=epsilon, log_loss_units='nats',
                baselines=dict(always_loss=always_loss, empirical_prevalence=prevalence_reference),
                brier_skill_vs_prevalence=1-result['brier']/reference if reference > 0 else None,
                label_support='all_losses' if not y.any() else 'all_wins' if y.all() else 'both_classes')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _name(value, description):
    if not isinstance(value, str) or not value or value in ('.', '..') or any(ch in value for ch in '/\\:'):
        raise ValueError(f'invalid calibration {description}')
    return value


def _bound_evaluation(directory, eval_id):
    current = directory/'evaluation.json'
    if current.exists():
        result = _read(current)
        if result.get('eval_id') == eval_id:
            return result
    history = directory/'evaluations.jsonl'
    matches = []
    if history.exists():
        matches = [row for line in history.read_text(encoding='utf-8').splitlines() if line
                   for row in [json.loads(line)] if row.get('eval_id') == eval_id]
    if len(matches) != 1:
        raise ValueError(f'calibration cannot find one bound validation record: {eval_id}')
    return matches[0]


def _checkpoint(path, job, device):
    # Hash and load the very same bytes, even if another process later replaces latest.pt.
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != job.get('checkpoint_sha256'):
        raise ValueError(f'calibration checkpoint does not match completed job: {job["run"]}')
    state = torch.load(io.BytesIO(content), map_location='cpu', weights_only=False)
    if state.get('format_version') != 1 or state.get('config') != job['config']:
        raise ValueError('calibration checkpoint format/configuration differs from the manifest')
    progress = state.get('progress', {})
    if progress.get('update') != job['updates'] or progress.get('steps') != job['decisions']:
        raise ValueError('calibration checkpoint decision budget differs from the completed job')
    cfg = state['config']
    if (cfg.get('seed') != job['seed'] or cfg.get('credit_assignment') != job['credit']
            or cfg.get('score_prior') != job['prior']):
        raise ValueError('calibration arm label differs from the checkpoint policy')
    model = model_from_config(state['schema'], cfg)
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state, digest


@torch.inference_mode()
def _initial_predictions(model, state, rows, batch_size, threads, device):
    cfg = state['config']
    nested = cfg.get('env', {})
    native = {key:int(nested.get(key, cfg.get(key, default))) for key, default in
              [('candidates', 64), ('preview_budget', 16), ('max_steps', 1500)]}
    predictions = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start+batch_size]
        seeds = [r['seed'] for r in chunk]
        stakes, decks = [r['stake'] for r in chunk], [r['deck'] for r in chunk]
        public_seeds = [public_seed_for('validation', r['deck'], r['stake'], r['index']) for r in chunk]
        env = NativeEnv(num_envs=len(chunk), num_threads=threads, seed=880301,
                        stakes=list(dict.fromkeys(stakes)), decks=list(dict.fromkeys(decks)), **native)
        if any(state['schema'].get(key) != env.spec().get(key) for key in SCHEMA_KEYS):
            raise ValueError('calibration checkpoint schema differs from installed native engine')
        packet = env.reset_fixed(seeds, stakes, decks, public_seeds=public_seeds)
        if any(packet['stats'].get(key, 0) for key in ('refusals', 'overflows', 'rebuild_errors')):
            raise ValueError('calibration initial public reconstruction failed')
        if not np.all(packet['meta'][:, 0] == 0):
            raise ValueError('calibration reset did not produce the initial blind-selection phase')
        # Only policy observation keys enter the network; neither seed is an input feature.
        logits = model.outcome_logits(to_tensors(packet, device)).float()
        if not torch.isfinite(logits).all():
            raise ValueError('calibration win-head logits are nonfinite')
        probabilities = logits.sigmoid().cpu().numpy()
        for index, (row, probability, public_seed) in enumerate(zip(chunk, probabilities, public_seeds)):
            public_hash = hashlib.sha256()
            for key in ('global', 'entities', 'meta'):
                public_hash.update(np.ascontiguousarray(packet[key][index]).tobytes())
            predictions.append(dict(deck=row['deck'], stake=row['stake'], index=row['index'],
                                    seed=row['seed'], public_sampler_seed=str(public_seed),
                                    initial_phase=int(packet['meta'][index, 0]),
                                    initial_public_sha256=public_hash.hexdigest(),
                                    won=bool(row['won']), win_probability=float(probability)))
        # No environment step or full-run simulation is part of this audit.
        del env
    return predictions


def _prediction_metrics(rows):
    return calibration_metrics([r['win_probability'] for r in rows], [r['won'] for r in rows])


def calibrate_manifest(manifest_path, runs='runs', *, device='cpu', batch_size=32, threads=1, torch_threads=1):
    if min(batch_size, threads, torch_threads) < 1:
        raise ValueError('calibration batch size and thread counts must be positive')
    torch.set_num_threads(torch_threads)
    manifest_path, runs = Path(manifest_path).resolve(), Path(runs).resolve()
    manifest = _read(manifest_path)
    if (manifest.get('protocol') != PROTOCOL or manifest.get('seed_schema') != SEED_SCHEMA
            or manifest.get('validation_split') != 'validation'):
        raise ValueError('calibration needs a bound E2 validation manifest')
    jobs = [job for job in manifest['jobs'] if job.get('status') == 'completed']
    if not jobs:
        raise ValueError('calibration manifest has no completed jobs')
    identities = [(job['seed'], job['credit'], job['prior']) for job in jobs]
    if len(set(identities)) != len(jobs) or len({job['run'] for job in jobs}) != len(jobs):
        raise ValueError('calibration manifest contains duplicate completed jobs')
    current_source = source_identity(jobs[0]['config'])
    if current_source != manifest.get('source'):
        raise ValueError('calibration native/source identity differs from the frozen experiment; use its original runtime')
    per_deck = manifest['validation_episodes_per_deck']
    if not isinstance(per_deck, int) or per_deck < 1:
        raise ValueError('calibration manifest has an invalid per-deck episode budget')
    report = dict(protocol='initial-win-head-calibration-v1', manifest=str(manifest_path),
                  manifest_fingerprint=manifest.get('fingerprint'), experiment_protocol=manifest['protocol'],
                  completed_jobs=len(jobs), skipped_jobs=len(manifest['jobs'])-len(jobs),
                  manifest_complete=len(jobs) == len(manifest['jobs']),
                  device=str(device), torch_threads=torch_threads, native_threads=threads, batch_size=batch_size,
                  target_policy='frozen_greedy_validation_policy',
                  sampling='one initial public state per natural completed episode; equal episode weights',
                  native_steps=0, source=current_source,
                  calibration_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  jobs=[], arms=[], limitations=[
                      'This is initial-state calibration for each frozen greedy validation policy. The head was trained on stochastic PPO outcomes, so the target-policy distribution differs.',
                      'Every episode contributes exactly one initial-state prediction; short runs and frequent decision phases receive no extra calibration weight.',
                      'All-loss samples permit an always-loss predictor with zero Brier score. Low Brier or log loss alone does not demonstrate winning ability.',
                      'The prevalence baseline is fitted to the audited labels. It is a descriptive hindsight reference, not a separately validated deployable predictor.',
                      'Five equal-width bins and ECE are descriptive and sample-dependent; empty bins have no estimated rate.',
                      'Arm pooling combines different training-seed models on paired evaluation seeds. These repeated seeds are not independent evidence or confidence intervals.',
                      'Only completed, uncensored E2 validation jobs are audited. Partial manifests do not constitute a complete factorial comparison.',
                  ])
    grouped = {}
    for job in jobs:
        directory = runs/_name(job['run'], 'run directory')
        eval_id = _name(job['eval_id'], 'evaluation ID')
        if job.get('metrics', {}).get('quality_valid') is not True:
            raise ValueError('calibration completed job failed experiment quality gates')
        model, state, digest = _checkpoint(directory/'checkpoints/latest.pt', job, device)
        evaluation = _bound_evaluation(directory, eval_id)
        episode_path = directory/f'{eval_id}-episodes.jsonl'
        episodes = [json.loads(line) for line in episode_path.read_text(encoding='utf-8').splitlines() if line]
        validate_evaluation(evaluation, episodes, job['updates'], per_deck, digest)
        episodes.sort(key=lambda row:(DECKS.index(row['deck']), row['index']))
        predictions = _initial_predictions(model, state, episodes, batch_size, threads, device)
        result = dict(run=job['run'], seed=job['seed'], credit=job['credit'], prior=job['prior'],
                      checkpoint_sha256=digest, checkpoint_update=job['updates'], eval_id=eval_id,
                      evaluation_sha256=hashlib.sha256(json.dumps(evaluation, sort_keys=True).encode()).hexdigest(),
                      episodes_sha256=hashlib.sha256(episode_path.read_bytes()).hexdigest(),
                      metrics=_prediction_metrics(predictions), predictions=predictions,
                      by_deck={deck:_prediction_metrics([r for r in predictions if r['deck'] == deck]) for deck in DECKS})
        report['jobs'].append(result)
        grouped.setdefault((job['credit'], job['prior']), []).append(result)
        del model, state
    for (credit, prior), members in sorted(grouped.items()):
        predictions = [p for member in members for p in member['predictions']]
        report['arms'].append(dict(credit=credit, prior=prior, runs=[m['run'] for m in members],
                                   training_seeds=[m['seed'] for m in members],
                                   metrics=_prediction_metrics(predictions),
                                   per_seed=[dict(seed=m['seed'], metrics=m['metrics']) for m in members]))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--runs', default='runs')
    parser.add_argument('--output', help='default: calibration.json next to the manifest')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--torch-threads', type=int, default=1)
    args = parser.parse_args(argv)
    manifest_path = Path(args.manifest).resolve()
    output = Path(args.output).resolve() if args.output else manifest_path.with_name('calibration.json')
    manifest = _read(manifest_path)
    inputs = {manifest_path}
    for job in manifest['jobs']:
        directory = Path(args.runs).resolve()/_name(job['run'], 'run directory')
        inputs.update(directory/name for name in ('checkpoints/latest.pt', 'evaluation.json', 'evaluations.jsonl',
                                                   'experiment-config.json', 'latest.json'))
        if job.get('eval_id'):
            inputs.add(directory/f'{_name(job["eval_id"], "evaluation ID")}-episodes.jsonl')
    if output in inputs:
        raise ValueError('calibration output must not overwrite an input artifact')
    report = calibrate_manifest(manifest_path, args.runs, device=args.device, batch_size=args.batch_size,
                                threads=args.threads, torch_threads=args.torch_threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    print(json.dumps(dict(output=str(output), completed_jobs=report['completed_jobs'],
                          skipped_jobs=report['skipped_jobs'], manifest_complete=report['manifest_complete'],
                          arms=[{k:v for k,v in arm.items() if k != 'per_seed'} for arm in report['arms']]),
                     ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
