"""Post-hoc diagnosis of E3 execution-path differences on one saved real rollout.

This preserves the original strict parameter gate. It measures same-path noise,
input identity and functional errors against separately prespecified thresholds;
it does not change training or automatically replace the E3 recommendation.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

from balatro_ai.checkpoint import SCHEMA_KEYS, _revision, model_from_config
from balatro_ai.credit import compute_advantages
from balatro_ai.experiments.performance import _env, _model, _seed, _state_agreement
from balatro_ai.performance import compact_observations, make_optimizer, policy_forward, stage_rollout
from balatro_ai.ppo import OutcomeReservoir, normalize_actor_advantages
from balatro_ai.train import collect, device_for, learn, training_decks, write_json


LIMITS = dict(mean_kl=1e-5, ratio_p99=.005, ratio_max=.01, value_max=.001, parameter_relative_l2=1e-5)


def hash_tree(value):
    """Hash complete array values, dtypes, shapes and structure, independent of device/layout."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous().numpy()
        if isinstance(item, np.ndarray):
            item = np.ascontiguousarray(item)
            digest.update(b'array')
            digest.update(json.dumps([item.dtype.str, list(item.shape)]).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item):
                visit(str(key)); visit(item[key])
            digest.update(b'enddict')
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            digest.update(str(len(item)).encode())
            for part in item:
                visit(part)
            digest.update(b'endsequence')
        else:
            digest.update(json.dumps(item, sort_keys=True, separators=(',', ':')).encode())
            digest.update(b';')
    visit(value)
    return digest.hexdigest()


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def parameter_comparison(reference, candidate):
    error2 = scale2 = maximum = 0.
    finite = True
    for name, expected in reference.items():
        actual = candidate[name].double()
        expected = expected.double()
        difference = actual-expected
        finite &= bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
        error2 += difference.square().sum().item()
        scale2 += expected.square().sum().item()
        maximum = max(maximum, difference.abs().max().item())
    return dict(finite=finite, parameter_max_abs=_number(maximum),
                parameter_relative_l2=_number(math.sqrt(error2/max(scale2, 1e-30))))


def output_comparison(reference, candidate, mask, actions):
    legal = mask.bool()
    finite = all(bool(torch.isfinite(row[key][legal] if key != 'values' else row[key]).all())
                 for row in (reference, candidate) for key in ('logits', 'logp', 'values'))
    # Distribution KL is accumulated in float64 from FP32 logits to resolve tiny
    # differences without subtracting two rounded FP32 normalization constants.
    p = reference['logits'].double().log_softmax(-1)
    q = candidate['logits'].double().log_softmax(-1)
    kl = (p.exp()*(p-q).masked_fill(~legal, 0.)).sum(-1)
    log_delta = candidate['logp'].double()-reference['logp'].double()
    action_delta = log_delta.gather(1, actions[:,None]).squeeze(1)
    ratios = action_delta.expm1().abs()
    return dict(finite=finite, mean_kl=_number(max(0., kl.mean().item())),
                ratio_p99=_number(torch.quantile(ratios, .99).item()), ratio_max=_number(ratios.max().item()),
                value_max=_number((candidate['values']-reference['values']).abs().max().item()),
                legal_logit_max=_number((candidate['logits']-reference['logits']).masked_fill(~legal, 0.).abs().max().item()),
                legal_logp_max=_number(log_delta.masked_fill(~legal, 0.).abs().max().item()),
                greedy_agreement=_number((reference['logits'].argmax(-1) == candidate['logits'].argmax(-1)).double().mean()))


def functional_guard(outputs, parameters, *, inputs_equal, steps_equal):
    if not (outputs['finite'] and parameters['finite'] and inputs_equal and steps_equal):
        return False
    combined = {**outputs, **parameters}
    return all(combined[key] is not None and combined[key] <= limit for key,limit in LIMITS.items())


def _prepared(batch, cfg, tactical_phase=1):
    advantage, returns = compute_advantages(batch, cfg)
    valid = batch['valid'].flatten()
    if not bool(valid.any()):
        raise ValueError('frozen rollout has no valid transitions')
    selected = slice(None) if bool(valid.all()) else valid
    obs = {k:v[selected] for k,v in batch['obs'].items()}
    actor = obs['mask'].sum(-1) > 1
    hand = obs['meta'][:, 0] == tactical_phase
    advantage = normalize_actor_advantages(advantage.flatten()[selected], actor, hand,
                                           cfg.get('phase_advantage_norm', False))
    targets = (batch['actions'][selected].long(), batch['old_logp'][selected].float(), advantage.float(),
               returns.flatten()[selected].float(), batch['outcomes'].flatten()[selected].float(), actor, hand)
    return obs, targets


@torch.no_grad()
def _inference(model, obs, order, bounds, minibatch):
    device = next(model.parameters()).device
    storage = obs['global'].device
    n, k = obs['mask'].shape
    output = dict(logits=torch.empty(n,k), logp=torch.empty(n,k), values=torch.empty(n))
    layouts = None
    for cpu_ids in order.split(minibatch):
        ids = cpu_ids.to(storage)
        bound = int(bounds[cpu_ids].max())
        batch = {key:(value[ids,:bound] if key == 'entities' else value[ids]).to(device)
                 for key,value in obs.items()}
        if layouts is None:
            layouts = {key:dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                                contiguous=value.is_contiguous()) for key,value in batch.items()}
        logits, values, _ = policy_forward(model, batch, 'fp32')
        output['logits'][cpu_ids] = logits.cpu()
        output['logp'][cpu_ids] = logits.log_softmax(-1).cpu()
        output['values'][cpu_ids] = values.cpu()
    return output, layouts


def _load_or_freeze(args, device):
    if args.bundle:
        bundle = torch.load(args.bundle, map_location='cpu', weights_only=False)
        if bundle.get('format') != 'balatroai_e3_numerical_v1':
            raise ValueError('unknown frozen diagnostic bundle')
        if hash_tree(bundle['batch']) != bundle['batch_sha256'] or hash_tree(bundle['initial']) != bundle['initial_sha256']:
            raise ValueError('frozen diagnostic bundle content hashes do not match')
        torch.set_num_threads(bundle['config'].get('torch_threads', 2))
        return bundle, Path(args.bundle)
    provenance = dict(original_e3_bytes_available=False,
                      scope='regenerated from the E3 collection protocol/declared seed; exact identity to the earlier unsaved E3 batch cannot be certified')
    source_checkpoint = None
    if args.performance_report:
        raw = Path(args.performance_report).read_bytes()
        source = json.loads(raw)
        cfg = dict(source['config'])  # The original fixed-data setup, not the online winner's grid point.
        seed = int(source['seed'])
        source_checkpoint = source.get('initial_checkpoint')
        provenance.update(performance_report=str(args.performance_report), report_sha256=hashlib.sha256(raw).hexdigest(),
                          original_parameter_gates={name:arm.get('equivalence')
                                                    for name,arm in source.get('paired_factorial', {}).items()})
    else:
        cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
        seed = int(cfg.get('seed', 473819))
        provenance['scope'] = 'new diagnostic rollout from the supplied configuration'
    cfg.setdefault('phase_advantage_norm', True)
    cfg.setdefault('credit_assignment', 'primitive')
    cfg['universal_decks'] = True
    cfg['decks'] = training_decks(cfg)
    torch.set_num_threads(cfg.get('torch_threads', 2))
    _seed(seed)
    env = _env(cfg, seed)
    schema = env.spec()
    model = model_from_config(schema, cfg).to(device).train()
    if source_checkpoint:
        checkpoint = torch.load(source_checkpoint, map_location='cpu', weights_only=False)
        if any(checkpoint['schema'].get(key) != schema.get(key) for key in SCHEMA_KEYS):
            raise ValueError('source E3 checkpoint no longer matches the native schema')
        model.load_state_dict(checkpoint['model'])
        provenance['initial_checkpoint'] = source_checkpoint
        provenance['current_checkpoint_sha256'] = hashlib.sha256(Path(source_checkpoint).read_bytes()).hexdigest()
    initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    reservoir = OutcomeReservoir(cfg['num_envs'], cfg.get('outcome_states_per_episode',4),
                                 cfg.get('outcome_samples_per_update',1024), seed+1)
    packet = env.reset()
    packet, _, _, _, _ = collect(env, packet, model, min(4,cfg['horizon']), device,
                                outcome_memory=reservoir, precision='fp32')
    _, batch, episodes, stats, _ = collect(env, packet, model, cfg['horizon'], device,
                                         outcome_memory=reservoir, precision='fp32')
    bundle = dict(format='balatroai_e3_numerical_v1', config=cfg, schema=schema, seed=seed,
                  initial=initial, batch=batch, batch_sha256=hash_tree(batch),
                  initial_sha256=hash_tree(initial), provenance=provenance,
                  collection_stats=stats, completed_episodes=len(episodes))
    path = Path(args.output).with_suffix('.rollout.pt')
    if path.exists():
        raise FileExistsError(f'preserving existing frozen evidence; reuse --bundle {path} or choose another output')
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix('.rollout.tmp')
    torch.save(bundle, staging)
    os.replace(staging, path)
    return bundle, path


def benchmark(args):
    if args.deterministic:
        # This affects only this separate diagnostic process, before CUDA initialization.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    device = device_for(args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    bundle, path = _load_or_freeze(args, device)
    cfg = {**bundle['config'], 'precision':'fp32'}
    obs, targets = _prepared(bundle['batch'], cfg, bundle['schema'].get('tactical_phase',1))
    actions = targets[0]
    canonical = compact_observations(obs)
    expected_hash = hash_tree((canonical, targets))
    present = obs['entities'][:,:,0] != 0
    bounds = (present*torch.arange(1,present.shape[1]+1)).amax(1).clamp_min(1)
    learn_seed = bundle['seed']+10
    generator = torch.Generator().manual_seed(learn_seed)
    orders, rng_states = [], [hash_tree(generator.get_state())]
    for _ in range(max(1,int(cfg.get('epochs',2)))):
        orders.append(torch.randperm(len(actions), generator=generator))
        rng_states.append(hash_tree(generator.get_state()))
    report = dict(experiment='3.numerical_paths', status='running', source_revision=_revision(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  device=device, torch=str(torch.__version__), schema=bundle['schema'], config=cfg,
                  frozen_bundle=str(path.resolve()), batch_sha256=bundle['batch_sha256'],
                  initial_sha256=bundle['initial_sha256'], prepared_input_sha256=expected_hash,
                  permutation_sha256_by_epoch=[hash_tree(order) for order in orders],
                  expected_cpu_rng_sha256_by_epoch=rng_states,
                  provenance=bundle['provenance'], collection_stats=bundle['collection_stats'],
                  thresholds=LIMITS, math_sdpa=args.math_sdpa, deterministic_algorithms=args.deterministic,
                  applied_to_production=False, recommendation_changed=False, paths=[],
                  limitations=[
                      'Post-hoc functional explanation; the original E3 strict guard and recommendation are unchanged.',
                      'The saved bundle proves identity across these diagnostic arms, not identity to an earlier unsaved rollout.',
                      'Pre-update hash/inference instrumentation changes allocation/warmup; no timing here is a performance result.',
                      'Optional math/deterministic settings affect this process only; compare a second run on the same saved bundle.',
                      'Small functional error does not establish equal long-run learning quality.',
                  ])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    arms = [('cpu_ordinary_a','cpu',False), ('cpu_ordinary_b','cpu',False)]
    if device == 'cuda':
        arms += [('cuda_ordinary','cuda',False), ('cpu_fused','cpu',True), ('cuda_fused','cuda',True)]
    remainder = arms[1:]
    random.Random(learn_seed+1).shuffle(remainder)
    arms = arms[:1]+remainder
    reference_pre = reference_post = reference_state = reference_losses = None
    if args.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        context = sdpa_kernel(SDPBackend.MATH)
    else:
        context = nullcontext()
    with context:
        for name, storage, fused in arms:
            print(json.dumps(dict(stage='numerical_path', path=name)), flush=True)
            arm_cfg = {**cfg, 'rollout_device':storage, 'fused_optimizer':fused}
            model = _model(bundle['schema'], arm_cfg, bundle['initial'], device)
            optimizer = make_optimizer(model, arm_cfg)
            staged_obs, staged_targets = stage_rollout(obs, targets, device, storage)
            actual_hash = hash_tree((staged_obs, staged_targets))
            pre, layouts = _inference(model, staged_obs, orders[0], bounds, cfg['minibatch'])
            del staged_obs, staged_targets
            initial_hash = hash_tree(model.state_dict())
            row = dict(name=name, prepared_input_sha256=actual_hash, initial_sha256=initial_hash,
                       raw_batch_sha256=hash_tree(bundle['batch']),
                       first_minibatch_layouts=layouts,
                       inputs_equal=actual_hash == expected_hash and initial_hash == bundle['initial_sha256'])
            _seed(learn_seed)
            row['cpu_rng_before_sha256'] = hash_tree(torch.get_rng_state())
            try:
                losses = learn(model, optimizer, bundle['batch'], arm_cfg)
            except RuntimeError as exc:
                row.update(error=str(exc), passes_functional_guard=False)
                report['paths'].append(row)
                write_json(output,report)
                if reference_state is None:
                    raise
                continue
            post, _ = _inference(model, canonical, orders[0], bounds, cfg['minibatch'])
            state = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            if reference_state is None:
                reference_pre, reference_post, reference_state, reference_losses = pre, post, state, losses
            before = output_comparison(reference_pre, pre, obs['mask'], actions)
            after = output_comparison(reference_post, post, obs['mask'], actions)
            parameters = parameter_comparison(reference_state, state)
            same_steps = all(losses[key] == reference_losses[key] for key in ('updates','epochs','trained_samples'))
            row['cpu_rng_after_sha256'] = hash_tree(torch.get_rng_state())
            rng_equal = (row['cpu_rng_before_sha256'] == rng_states[0] and
                         row['cpu_rng_after_sha256'] == rng_states[losses['epochs']])
            row['inputs_equal'] &= row['raw_batch_sha256'] == bundle['batch_sha256'] and rng_equal
            passes = functional_guard(after, parameters, inputs_equal=row['inputs_equal'], steps_equal=same_steps)
            pre_passes = functional_guard(before, dict(finite=True, parameter_relative_l2=0.),
                                          inputs_equal=row['inputs_equal'], steps_equal=True)
            row.update(pre_update=before, post_update=after, parameters=parameters, losses=losses,
                       actual_epochs=losses['epochs'], actual_optimizer_steps=losses['updates'], steps_equal=same_steps,
                       permutation_rng_verified=rng_equal,
                       pre_update_passes_guard=pre_passes,
                       original_strict_parameter_guard=_state_agreement(reference_state,state),
                       passes_functional_guard=passes and pre_passes and
                                               all(math.isfinite(v) for v in losses.values()))
            report['paths'].append(row)
            write_json(output,report)
            del model, optimizer, pre, post, state
    report['same_path_noise'] = next((row for row in report['paths'] if row['name']=='cpu_ordinary_b'),None)
    report['frozen_batch_unchanged'] = hash_tree(bundle['batch']) == bundle['batch_sha256']
    report['all_measured_paths_pass_functional_guard'] = (report['frozen_batch_unchanged'] and
                                                       all(row['passes_functional_guard'] for row in report['paths']))
    report['status'] = 'complete'
    write_json(output,report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--performance-report')
    source.add_argument('--config')
    source.add_argument('--bundle', help='Trusted saved rollout bundle, reused byte-for-byte')
    parser.add_argument('--output', default='runs/experiments/e3-numerical-paths.json')
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--math-sdpa', action='store_true')
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args(argv)
    result = benchmark(args)
    print(json.dumps(dict(output=str(Path(args.output).resolve()),
                          all_measured_paths_pass_functional_guard=result['all_measured_paths_pass_functional_guard'],
                          recommendation_changed=False)),flush=True)


if __name__ == '__main__':
    main()
