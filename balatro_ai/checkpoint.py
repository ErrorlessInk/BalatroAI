"""Atomic local checkpoints. Only load checkpoints from a trusted training run."""
import os
import platform
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .model import ActorCritic

SCHEMA_KEYS = ('schema_version', 'action_version', 'global_dim', 'entity_count', 'entity_dim',
               'candidate_dim', 'candidates', 'center_count', 'tactical_phase',
               'inventory_count', 'inventory_dim')


def model_from_config(schema, config):
    architecture = config.get('architecture', 'entity_transformer_v1')
    return ActorCritic(schema, width=config.get('width', 128), layers=config.get('layers', 3),
                       heads=config.get('heads', 4), score_prior=config.get('score_prior', 0.),
                       center_count=schema.get('center_count', 300), architecture=architecture,
                       public_arithmetic=config.get('public_arithmetic', 'none'),
                       whatif_prior=config.get('whatif_prior', 0.),
                       candidate_scorer=config.get('candidate_scorer', 'additive'),
                       order_choices=bool(config.get('order_choices', False)),
                       effect_table=bool(config.get('effect_table', False)),
                       separate_critic=bool(config.get('separate_critic', False)),
                       hidden_draws=int(config.get('hidden_draws', 0)),
                       hidden_blind=bool(config.get('hidden_blind', False)),
                       privileged_value=bool(config.get('privileged_value', False)),
                       value_bins=int(config.get('value_bins', 0)),
                       value_range=tuple(config.get('value_range', (-1.5, 1.75))),
                       value_from=config.get('value_from', 'scalar'),
                       discard_whatif_split=bool(config.get('discard_whatif_split', False)),
                       block_gate=config.get('block_gate', 'residual'),
                       gate_bias=float(config.get('gate_bias', 2.)),
                       display_heads=bool(config.get('display_heads', False)))


def require_choice_head(model, native_options):
    """Refuse to offer feeding choices to a model that cannot score them.

    With ``order_choices`` the lane offers blind selections that feed a joker to the Dagger.
    A model without the choice head would give them an arbitrary score; add the head with
    ``experiments.surgery.add_order_choices`` first.
    """
    if (native_options or {}).get('order_choices') and getattr(model, 'choice', None) is None:
        raise ValueError('order_choices is on but this checkpoint has no choice head; '
                         'run balatro_ai.experiments.surgery --order-choices first')


def _revision():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                                       stderr=subprocess.DEVNULL, text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unavailable'


def _replace_with_retry(src, dst):
    """Allow brief Windows reader locks; retain both paths until atomic replacement."""
    for attempt in range(8):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 7:
                raise
            # At most 1.05 seconds of backoff; permanent permission errors still fail.
            time.sleep(min(.02 * 2**attempt, .25))


def atomic_copy(src, dst):
    dst = Path(dst)
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
        name = tmp.name
        try:
            with Path(src).open('rb') as stream:
                shutil.copyfileobj(stream, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            Path(name).unlink(missing_ok=True)
            raise
    try:
        _replace_with_retry(name, dst)
    finally:
        Path(name).unlink(missing_ok=True)


def save_checkpoint(directory, model, optimizer, schema, config, progress, best=False, rotate=True):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    state = dict(format_version=1, schema=schema, config=dict(config), progress=dict(progress),
                 model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng, source_revision=_revision(),
                 python=platform.python_version(), torch_version=str(torch.__version__))
    latest = directory/'latest.pt'
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        name = f.name
    try:
        with open(name, 'wb') as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        if rotate and latest.exists():
            # Retain exactly one previous generation, preferably as a no-copy link.
            old = directory/'previous.staging'
            old.unlink(missing_ok=True)
            try:
                try:
                    os.link(latest, old)
                except OSError:
                    atomic_copy(latest, old)
                _replace_with_retry(old, directory/'previous.pt')
            finally:
                old.unlink(missing_ok=True)
        _replace_with_retry(name, latest)
    finally:
        Path(name).unlink(missing_ok=True)
    if best:
        atomic_copy(latest, directory/'best.pt')
    return latest


def load_checkpoint(path, model, optimizer, schema):
    # Loading onto CPU preserves CPU ByteTensor RNG state even when resuming on GPU.
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('format_version') != 1:
        raise ValueError('unknown checkpoint schema')
    different = [k for k in SCHEMA_KEYS if schema.get(k) != state['schema'].get(k)]
    if different:
        raise ValueError(f'checkpoint schema differs from environment schema: {", ".join(different)}')
    model.load_state_dict(state['model'])
    # Moments and step counters resume; explicitly constructed runtime settings
    # remain authoritative. Set them before load_state_dict so CUDA step tensors
    # are placed correctly when moving between fused/non-fused execution paths.
    saved_optimizer = state['optimizer']
    if len(saved_optimizer['param_groups']) != len(optimizer.param_groups):
        raise ValueError('checkpoint optimizer parameter groups differ')
    for old, requested in zip(saved_optimizer['param_groups'], optimizer.param_groups):
        for key in ('lr', 'eps', 'weight_decay', 'fused', 'foreach', 'capturable', 'differentiable'):
            if key in requested:
                old[key] = requested[key]
    optimizer.load_state_dict(saved_optimizer)
    rng = state['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    if torch.cuda.is_available():
        for i, local in enumerate(rng.get('cuda', [])[:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(local, i)
    return state


def load_model_checkpoint(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('format_version') != 1:
        raise ValueError('unknown checkpoint schema')
    model = model_from_config(state['schema'], state['config'])
    model.load_state_dict(state['model'])
    return model.to(device).eval(), state
