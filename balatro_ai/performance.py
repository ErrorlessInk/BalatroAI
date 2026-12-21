"""Equivalent execution paths and measurements; no networking or policy concurrency.

Autocast is confined to model evaluation. Its outputs are converted to FP32 before
sampling, log probabilities, PPO ratios, values or losses are computed.
"""
from __future__ import annotations

from contextlib import nullcontext
import json
import statistics
import threading
import time
import warnings
import zlib

import numpy as np
import torch

from .sparse_rows import SparseRows


def execution_settings(device, cfg, *, warn=True):
    """Return effective settings, explicitly reporting unsupported requests."""
    device = torch.device(device)
    rollout = cfg.get('rollout_device', 'cpu')
    precision = cfg.get('precision', 'fp32')
    fused = bool(cfg.get('fused_optimizer', False))
    if rollout not in ('cpu', 'cuda') or precision not in ('fp32', 'bf16'):
        raise ValueError('rollout_device must be cpu/cuda and precision must be fp32/bf16')
    reasons = []
    if rollout == 'cuda' and device.type != 'cuda':
        reasons.append('CUDA resident rollout requires a CUDA model; using CPU staging')
        rollout = 'cpu'
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        reasons.append('BF16 requires supported CUDA hardware; using FP32')
        precision = 'fp32'
    if fused and device.type != 'cuda':
        reasons.append('fused AdamW is enabled only for CUDA; using ordinary AdamW')
        fused = False
    if reasons and warn:
        warnings.warn('; '.join(reasons), RuntimeWarning, stacklevel=2)
    return dict(rollout_device=rollout, precision=precision, fused_optimizer=fused,
                fallback_reasons=reasons)


def autocast_scope(device, precision='fp32'):
    device = torch.device(device)
    if precision not in ('fp32', 'bf16'):
        raise ValueError('precision must be fp32 or bf16')
    if precision == 'bf16':
        effective = execution_settings(device, dict(precision=precision))['precision']
        if effective == 'bf16':
            # No cache of bf16 weight copies: a forward of these models casts each weight once,
            # so the cache never saves a cast and the values and gradients are the same
            # (tests/test_autocast_cache.py). With it, the learner compiling in one thread
            # (compile_learner) held the cache's lock while waiting for the GIL, and the
            # collection in another (async_learn) held the GIL while clearing the cache at the
            # end of its forward: a deadlock (12-01).
            return torch.autocast(device_type='cuda', dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext()


def policy_forward(model, obs, precision='fp32', **kwargs):
    """Shared actor/learner forward; FP32 outputs delimit the autocast region. Keyword arguments
    go to the model (``value_dist=True`` adds the value distribution's logits)."""
    # Read observation device rather than parameters, allowing parameterless test policies.
    with autocast_scope(obs['global'].device, precision):
        outputs = model(obs, **kwargs)
    return tuple(value.float() for value in outputs)


def length_classes(lengths, groups):
    """Split a minibatch's rows by entity count into at most ``groups`` classes: ``[(rows, bound)]`` with
    rising bounds, every row in exactly one class (in the minibatch's order), ``bound`` the longest row
    of its class. Of all such splits this one pads the fewest rows in total (the sum of rows x bound):
    exact, by dynamic programming over the distinct lengths, a few dozen at most.

    12-04 (the author: "训练速度是不是有点慢了"): a decision has about 10 entity rows, a random minibatch of
    2,048 is padded to its longest (about 27). Three classes cut the 12x512 student's step from 159 to
    122 ms (scripts/learner_bench.py)."""
    lengths = torch.as_tensor(lengths).long().cpu()
    values, counts = torch.unique(lengths, return_counts=True)
    values, counts = values.tolist(), counts.tolist()
    n = len(values)
    groups = max(1, min(int(groups), n))
    if groups == 1:
        return [(torch.arange(len(lengths)), values[-1])]
    before = [0]
    for count in counts:
        before.append(before[-1] + count)
    # best[g][b]: the fewest padded rows for the b shortest lengths in g classes; a class cannot be
    # empty, and one more class never pads more, so exactly `groups` classes are made.
    best = [[float('inf')] * (n + 1) for _ in range(groups + 1)]
    cut = [[0] * (n + 1) for _ in range(groups + 1)]
    best[0][0] = 0
    for g in range(1, groups + 1):
        for b in range(g, n + 1):
            for a in range(g - 1, b):
                cost = best[g - 1][a] + (before[b] - before[a]) * values[b - 1]
                if cost < best[g][b]:
                    best[g][b], cut[g][b] = cost, a
    bounds, b = [], n
    for g in range(groups, 0, -1):
        bounds.append(values[b - 1])
        b = cut[g][b]
    classes, low = [], 0
    for bound in reversed(bounds):
        classes.append((((lengths > low) & (lengths <= bound)).nonzero().squeeze(1), bound))
        low = bound
    return classes


# The compiled learner's first pass of a new shape traces Python code (torch.compile) while the background
# collection (async_learn) runs the policy; on 12-04 that once failed with "module is not installed as a
# submodule". The learner holds this lock through such a pass, collection through each policy pass
# (train.forward_in_chunks), so the two never overlap; passes of shapes already compiled do not take it.
COMPILE_LOCK = threading.RLock()


def equal_length_classes(lengths, groups, multiple=8):
    """``length_classes`` with fixed shapes, for the compiled learner: the minibatch's rows sorted by entity
    count (ties in the minibatch's order) and cut into ``groups`` equal parts, ``[(rows, bound)]`` with
    ``bound`` the part's longest row rounded up to a multiple of ``multiple``. Every part has the same number
    of rows and its bound is one of a few values, so a long run compiles a handful of shapes only."""
    lengths = torch.as_tensor(lengths).long().cpu()
    groups = max(1, int(groups))
    if len(lengths) % groups:
        raise ValueError(f'{len(lengths)} rows do not split into {groups} equal parts')
    if groups == 1:
        return [(torch.arange(len(lengths)), -(-int(lengths.max()) // multiple) * multiple)]
    order = torch.sort(lengths, stable=True).indices
    return [(rows, -(-int(lengths[rows].max()) // multiple) * multiple) for rows in order.chunk(groups)]


def forward_by_length(model, obs, precision='fp32', classes=None, **kwargs):
    """``policy_forward`` of a minibatch whose rows go through the model one length class at a time
    (``length_classes``; row indices on the observation's device), each with the entity list cut to the
    class's own longest row; the outputs come back in the minibatch's row order. Rows do not see each
    other in the model and absent entity rows are masked out, so these are the whole minibatch's outputs
    up to rounding (tests/test_length_groups.py). No classes, or one: the plain forward."""
    if not classes or len(classes) == 1:
        return policy_forward(model, obs, precision, **kwargs)
    parts = [policy_forward(model, {k: (v[rows, :bound] if k == 'entities' else v[rows]) for k, v in obs.items()},
                            precision, **kwargs) for rows, bound in classes]
    order = torch.cat([rows for rows, _ in classes])
    place = torch.empty_like(order)
    place[order] = torch.arange(len(order), device=order.device)
    return tuple(torch.cat(column)[place] for column in zip(*parts))


def actor_forward(model, obs, precision='fp32'):
    """The shared network's own logits, value and win logit (the learner of a model with a separate critic)."""
    with autocast_scope(obs['global'].device, precision):
        outputs = model.actor_outputs(obs)
    return tuple(value.float() for value in outputs)


def critic_value(model, obs, precision='fp32'):
    """The separate critic's value."""
    with autocast_scope(obs['global'].device, precision):
        value = model.critic.state_value(obs)
    return value.float()


def make_optimizer(model, cfg):
    settings = execution_settings(next(model.parameters()).device, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr', 3e-4)),
                                 eps=1e-5, weight_decay=float(cfg.get('weight_decay', .001)),
                                 fused=settings['fused_optimizer'])
    return optimizer


def compact_observations(obs, rows=None):
    """Trim padded entity/inventory suffixes without changing indices or input data.

    Both transfer arms use this same whole-rollout bound, so their minibatches
    have identical shapes. The only distinction is when/where their data moves.
    With ``rows`` the bound is that of those rows only (the rows trained on), as if the
    rollout held nothing else.
    """
    compact = dict(obs)
    for name, column in (('entities', 0), ('inventory', 6)):
        if name not in obs:
            continue
        data = obs[name]
        if isinstance(data, (torch.Tensor, SparseRows)):
            filled = data[:, :, column] != 0
            if rows is not None:
                filled = filled[rows.to(filled.device)]
            used = filled.any(0).nonzero()
            bound = int(used[-1, 0]) + 1 if len(used) else 1
        else:
            filled = data[:, :, column] != 0
            if rows is not None:
                filled = filled[np.asarray(rows)]
            used = np.flatnonzero(filled.any(axis=0))
            bound = int(used[-1]) + 1 if len(used) else 1
        compact[name] = data[:, :max(1, bound)]
    return compact


def stage_rollout(obs, targets, device, rollout_device='cpu', rows=None):
    """One bulk transfer for resident mode, or CPU tensors for minibatch staging."""
    storage = torch.device(device) if rollout_device == 'cuda' else torch.device('cpu')
    compact = compact_observations(obs, rows)
    return ({k:v.to(storage) for k,v in compact.items()},
            tuple(v.to(storage) for v in targets))


def _packed_arrays(arrays):
    metadata, blocks = [], []
    for name in sorted(arrays):
        arr = arrays[name]
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        arr = np.ascontiguousarray(arr)
        metadata.append(dict(name=name, shape=list(arr.shape), dtype=arr.dtype.str,
                             bytes=arr.nbytes))
        blocks.append(arr.tobytes())
    header = json.dumps(metadata, separators=(',', ':')).encode('utf-8')
    return len(header).to_bytes(8, 'little') + header + b''.join(blocks)


def measure_transport(obs, extra=None, repeats=3):
    """Lossless zlib-1 feasibility measurement, not an implemented transport.

    Include flattened actions/rewards/logp/etc in ``extra`` for a rollout payload.
    Headers count toward bytes. Timing includes packing and compression but not
    network, encryption, socket framing, decompression or native observation work.
    """
    if repeats < 1:
        raise ValueError('repeats must be positive')
    extra = extra or {}
    if set(obs) & set(extra):
        raise ValueError('transport payload names must be unique')
    raw_arrays = {**obs, **extra}
    compact = {**compact_observations(obs), **extra}
    def nbytes(arr):
        return arr.numel()*arr.element_size() if isinstance(arr, torch.Tensor) else arr.nbytes
    times, decode_times = [], []
    encoded = packed = b''
    for _ in range(repeats):
        start = time.perf_counter()
        packed = _packed_arrays(compact)
        encoded = zlib.compress(packed, level=1)
        times.append(time.perf_counter()-start)
        start = time.perf_counter()
        restored = zlib.decompress(encoded)
        decode_times.append(time.perf_counter()-start)
        if restored != packed:
            raise RuntimeError('lossless transport round trip failed')
    n = len(obs['global'])
    per_decision = len(encoded)/max(n, 1)
    raw_per_decision = sum(map(nbytes, raw_arrays.values()))/max(n, 1)
    return dict(decisions=n, raw_array_bytes=sum(map(nbytes, raw_arrays.values())),
                trimmed_array_bytes=sum(map(nbytes, compact.values())),
                serialized_bytes=len(packed), compressed_bytes=len(encoded),
                raw_bytes_per_decision=raw_per_decision,
                compressed_bytes_per_decision=per_decision,
                encode_seconds=times, encode_seconds_median=statistics.median(times),
                encode_dps=n/max(statistics.median(times), 1e-9),
                decompress_seconds_median=statistics.median(decode_times),
                roundtrip_verified=True, codec='zlib level 1, lossless, no precision reduction',
                required_mbps_at_5000_dps=per_decision*5000*8/1e6,
                required_mbps_at_20000_dps=per_decision*20000*8/1e6,
                raw_required_mbps_at_5000_dps=raw_per_decision*5000*8/1e6,
                raw_required_mbps_at_20000_dps=raw_per_decision*20000*8/1e6,
                ideal_1gbit_max_dps=1e9/8/max(per_decision, 1),
                scope='measured serialization only; bandwidth bounds exclude network overhead and weights')


@torch.no_grad()
def precision_comparison(model, obs, actions, precision='bf16', minibatch=1024):
    """Compare against FP32 on identical public states and recorded legal actions."""
    device = next(model.parameters()).device
    effective = execution_settings(device, dict(precision=precision))['precision']
    compact = compact_observations(obs)
    kls, agreements, ratios, value_errors, win_errors, logit_errors = [], [], [], [], [], []
    finite = True
    for start in range(0, len(actions), minibatch):
        batch = {k:v[start:start+minibatch].to(device) for k,v in compact.items()}
        recorded = actions[start:start+minibatch].to(device)
        reference, rv, rw = policy_forward(model, batch, 'fp32')
        candidate, cv, cw = policy_forward(model, batch, effective)
        legal = batch['mask'].bool()
        finite &= bool(torch.isfinite(reference[legal]).all() & torch.isfinite(candidate[legal]).all()
                       & torch.isfinite(rv).all() & torch.isfinite(rw).all()
                       & torch.isfinite(cv).all() & torch.isfinite(cw).all())
        ref_lp, cand_lp = reference.log_softmax(-1), candidate.log_softmax(-1)
        delta = (ref_lp-cand_lp).masked_fill(~legal, 0.)
        kls.append((ref_lp.exp()*delta).sum(-1).cpu())
        agreements.append((reference.argmax(-1) == candidate.argmax(-1)).float().cpu())
        selected_delta = (cand_lp.gather(1, recorded[:,None])-
                          ref_lp.gather(1, recorded[:,None])).squeeze(1)
        ratios.append((selected_delta.exp()-1).abs().cpu())
        value_errors.append((rv-cv).abs().cpu())
        win_errors.append((rw-cw).abs().cpu())
        logit_errors.append((reference-candidate).masked_fill(~legal, 0.).abs().flatten().cpu())
    if not kls:
        raise ValueError('precision comparison needs nonempty states')
    kl, ratio = torch.cat(kls), torch.cat(ratios)
    mean_kl = max(0., kl.mean().item())  # Tiny negative roundoff is not negative divergence.
    p99 = torch.quantile(ratio, .99).item()
    return dict(requested_precision=precision, effective_precision=effective, finite=finite,
                decisions=len(actions), greedy_agreement=torch.cat(agreements).mean().item(),
                mean_kl=mean_kl, max_kl=max(0., kl.max().item()),
                sampled_ratio_error_p99=p99, sampled_ratio_error_max=ratio.max().item(),
                value_abs_error_max=torch.cat(value_errors).max().item(),
                win_logit_abs_error_max=torch.cat(win_errors).max().item(),
                legal_logit_abs_error_max=torch.cat(logit_errors).max().item(),
                passes_guard=finite and mean_kl <= 1e-4 and p99 <= .02,
                guard='finite, mean KL <= 1e-4 and p99 sampled ratio error <= 0.02; not a learning-quality proof')


@torch.no_grad()
def behavior_replay(model, obs, actions, old_logp, precision='fp32', minibatch=1024, old_values=None):
    """Replay actual actor probabilities before updating, with shuffled learner batches.

    Actor collection and learning can use different batch sizes and padding bounds.
    This tests that boundary directly, including BF16-to-BF16 behavior replay; a
    FP32/BF16 comparison on one already encoded batch alone cannot establish it.
    """
    if len(actions) == 0 or minibatch < 1:
        raise ValueError('behavior replay needs observations and a positive minibatch')
    device = next(model.parameters()).device
    effective = execution_settings(device, dict(precision=precision))['precision']
    order = torch.randperm(len(actions), generator=torch.Generator().manual_seed(39281))
    deltas, value_errors = [], []
    finite = True
    for ids in order.split(minibatch):
        batch = compact_observations({k:v[ids] for k,v in obs.items()})
        batch = {k:v.to(device) for k,v in batch.items()}
        logits, values, _ = policy_forward(model, batch, effective)
        new_logp = logits.log_softmax(-1).gather(1, actions[ids].to(device)[:,None]).squeeze(1)
        delta = new_logp-old_logp[ids].to(device).float()
        finite &= bool(torch.isfinite(delta).all() & torch.isfinite(values).all())
        deltas.append(delta.cpu())
        if old_values is not None:
            value_errors.append((values-old_values[ids].to(device).float()).abs().cpu())
    delta = torch.cat(deltas)
    # expm1 avoids cancellation when the intended initial ratio is exactly one.
    ratio_error = delta.expm1().abs()
    mean_kl = max(0., (delta.expm1()-delta).mean().item())
    p99, maximum = torch.quantile(ratio_error, .99).item(), ratio_error.max().item()
    return dict(decisions=len(actions), effective_precision=effective, learner_minibatch=minibatch,
                finite=finite, mean_sampled_approx_kl=mean_kl,
                sampled_log_ratio_abs_max=delta.abs().max().item(),
                sampled_ratio_error_p99=p99, sampled_ratio_error_max=maximum,
                value_abs_error_max=torch.cat(value_errors).max().item() if value_errors else None,
                passes_guard=finite and mean_kl <= 1e-4 and p99 <= .02 and maximum <= .05,
                guard='actual recorded behavior replay before update: finite, mean sampled KL <= 1e-4, p99 ratio error <= 0.02 and max <= 0.05')
