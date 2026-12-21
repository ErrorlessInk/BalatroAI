"""Zero-initialised surgery: carry one main-line checkpoint into a wider observation schema.

The inherited columns keep their positions, so the two input layers that read the raw
global vector and the candidate attributes only gain new input columns. Those columns
start at zero, which makes the widened network compute exactly the old function on the new
table; Adam moments are padded with zeros for the new columns and every other tensor, the
step counters, the progress record and the RNG state are carried over unchanged.

A fixed prior (``whatif_prior``) is not zero-initialised: it changes the policy at launch
by design and is recorded as such.

The trunk can also be deepened (``layers`` override). The attention blocks are pre-norm
residual blocks, so a new block whose two output projections are zero is exactly the
identity; its other parameters keep their default initialisation and start learning as
soon as the output projections leave zero.

``spread_stake`` prepares a single-stake checkpoint for training on more stakes. The stake
reaches the network in exactly two places, its embedding row and one global input column;
the column is folded into the bias and every stake gets the trained row, so at launch the
policy plays any stake as it plays the trained one and is unchanged on the trained stake.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from balatro_ai.checkpoint import model_from_config

WIDENED = ('global_token.weight', 'action_attrs.weight')
STAKE_COLUMN = 235      # global[235] = stake / 8 (native/src/features.rs)


def widen(source, target, new_schema=None, overrides=None):
    state = torch.load(source, map_location='cpu', weights_only=False)
    old_schema, old_config = state['schema'], state['config']
    config = dict(old_config, **(overrides or {}))
    new_schema = new_schema or old_schema
    schema = dict(old_schema, **{k: new_schema[k] for k in ('schema_version', 'global_dim', 'candidate_dim')})
    if schema['global_dim'] < old_schema['global_dim'] or schema['candidate_dim'] < old_schema['candidate_dim']:
        raise ValueError('surgery only widens the observation')
    model = model_from_config(schema, config)
    weights = model.state_dict()
    missing = sorted(set(state['model']) - set(weights))
    new_modules = sorted(set(weights) - set(state['model']))
    if missing:
        raise ValueError(f'the new model drops parameters: {missing}')
    # Appended identity blocks: zero the two residual output projections, keep the rest.
    old_layers, new_layers = int(old_config.get('layers', 3)), int(config.get('layers', 3))
    if new_layers < old_layers:
        raise ValueError('surgery only deepens the trunk')
    identity = set()
    for index in range(old_layers, new_layers):
        prefix = f'blocks.{index}.'
        for suffix in ('out.weight', 'out.bias', 'ff.2.weight', 'ff.2.bias'):
            weights[prefix + suffix] = torch.zeros_like(weights[prefix + suffix])
        identity.update(name for name in new_modules if name.startswith(prefix))
    for name in new_modules:
        # Any other new module may only be added if it starts at exactly zero (it then adds nothing).
        if name not in identity and bool(weights[name].abs().sum() != 0):
            raise ValueError(f'new parameter {name} is not zero-initialised')
    added = {name: ('identity block' if name in identity else 'new zero module') for name in new_modules}
    for name, old in state['model'].items():
        new = weights[name]
        if new.shape == old.shape:
            weights[name] = old.clone()
        elif name in WIDENED and new.shape[0] == old.shape[0] and new.shape[1] >= old.shape[1]:
            wide = torch.zeros_like(new)
            wide[:, :old.shape[1]] = old
            weights[name] = wide
            added[name] = new.shape[1] - old.shape[1]
        else:
            raise ValueError(f'{name}: cannot carry {tuple(old.shape)} into {tuple(new.shape)}')
    model.load_state_dict(weights)
    # Optimizer state is indexed by parameter order. Inherited parameters keep their relative
    # order, so each old slot moves to its parameter's new index; both Adam moments of a
    # widened tensor are padded. New parameters have no slot: Adam creates their moments lazily.
    optimizer = state['optimizer']
    names = [name for name, _ in model.named_parameters()]
    old_names = [name for name in names if name not in new_modules]
    if len(optimizer['param_groups']) != 1 or len(optimizer['param_groups'][0]['params']) != len(old_names):
        raise ValueError('optimizer state does not match the inherited parameters')
    slots = {}
    for old_index, name in enumerate(old_names):
        slot = optimizer['state'].get(old_index)
        if slot is None:
            continue
        if name in added:
            for key in ('exp_avg', 'exp_avg_sq'):
                old = slot[key]
                wide = torch.zeros(weights[name].shape, dtype=old.dtype)
                wide[:, :old.shape[1]] = old
                slot[key] = wide
        slots[names.index(name)] = slot
    optimizer['state'] = slots
    optimizer['param_groups'][0]['params'] = list(range(len(names)))
    progress = dict(state['progress'])
    progress['surgery'] = progress.get('surgery', []) + [dict(
        source=str(source), source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        from_schema={k: old_schema[k] for k in ('schema_version', 'global_dim', 'candidate_dim')},
        to_schema={k: schema[k] for k in ('schema_version', 'global_dim', 'candidate_dim')},
        zero_initialised_input_columns=added, overrides=overrides or {},
        layers=[old_layers, new_layers],
        function_preserving=not float(config.get('whatif_prior', 0.)))]
    state.update(schema=schema, config=config, model=weights, optimizer=optimizer, progress=progress)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return state


def spread_stake(source, target):
    state = torch.load(source, map_location='cpu', weights_only=False)
    trained = sorted(int(x) for x in state['progress'].get('stakes', state['config'].get('stakes', [1])))
    if len(trained) != 1:
        raise ValueError('stake surgery starts from a checkpoint trained on exactly one stake')
    base = trained[0]
    weights = state['model']
    column = weights['global_token.weight'][:, STAKE_COLUMN].clone()
    weights['global_token.bias'] = weights['global_token.bias'] + column * (base / 8.)
    weights['global_token.weight'][:, STAKE_COLUMN] = 0.
    rows = weights['stake.weight']
    for stake in range(1, rows.shape[0]):
        rows[stake] = rows[base]
    progress = dict(state['progress'])
    progress['surgery'] = progress.get('surgery', []) + [dict(
        kind='spread_stake', source=str(source), source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        trained_stake=base, folded_global_column=STAKE_COLUMN, function_preserving=True)]
    state.update(progress=progress)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return state


@torch.no_grad()
def _grow(source, target, changes, kind, prepare=None, **record):
    """Carry a checkpoint into the model its config builds after `changes`.

    Every tensor the old model has keeps its value; what the new model adds keeps the value its
    constructor gives it (the additions here start as zero layers or fixed tables, so no output
    changes). Adam's slots move to their parameters' new places by name; new parameters have none.
    """
    state = torch.load(source, map_location='cpu', weights_only=False)
    old_names = [name for name, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    config = dict(state['config'], **changes)
    model = model_from_config(state['schema'], config)
    weights = model.state_dict()
    if prepare is not None:
        prepare(weights)                                 # set what the new tensors start as
    carried = state['model']
    if not set(carried) < set(weights):
        raise ValueError(f'{kind}: nothing to add, or the checkpoint has tensors the new model lacks')
    weights.update(carried)
    model.load_state_dict(weights)
    names = [name for name, _ in model.named_parameters()]
    optimizer = state['optimizer']
    if len(optimizer['param_groups']) != 1 or len(optimizer['param_groups'][0]['params']) != len(old_names):
        raise ValueError('optimizer state does not match the checkpoint\'s parameters')
    optimizer['state'] = {names.index(name): optimizer['state'][i] for i, name in enumerate(old_names)
                          if i in optimizer['state']}
    optimizer['param_groups'][0]['params'] = list(range(len(names)))
    progress = dict(state['progress'])
    progress['surgery'] = progress.get('surgery', []) + [dict(
        kind=kind, source=str(source), source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        added=sorted(set(weights) - set(carried)), function_preserving=True, **record)]
    state.update(config=config, model=weights, optimizer=optimizer, progress=progress)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return state


def split_discard_whatifs(source, target):
    """Give the discard what-ifs their own reader before ``discard_samples`` is switched on
    (``discard_whatif_split``, model.py): discard rows' columns 40-47 go to a new layer that
    starts at zero, and ``action_attrs`` sees them empty, as it did while the option was off. So a
    fork that switches the option on starts from the same policy (without the split, the build
    what-ifs' weights read the discard what-ifs and 28% of u5456's hand moves change,
    experiments/discard_start.py)."""
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['config'].get('discard_whatif_split'):
        raise ValueError('this checkpoint has the discard what-if reader already')
    return _grow(source, target, dict(discard_whatif_split=True), 'split_discard_whatifs')


def add_value_distribution(source, target, bins=65, lo=-1.5, hi=1.75):
    """Add categorical value heads (HL-Gauss, balatro_ai/value_dist.py; AlphaDefect's critic) beside the
    scalar ones. They start at zero and the value still comes from the scalar heads
    (``value_from='scalar'``), so no output changes; they learn the returns from the next update on
    (PPO's ``value_dist_coef``), and a later config change can make their mean the value."""
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['config'].get('value_bins'):
        raise ValueError('this checkpoint has categorical value heads already')
    if state['config'].get('separate_critic'):
        raise ValueError('the categorical heads belong to the shared network: take the separate critic out first')
    changes = dict(value_bins=int(bins), value_range=[float(lo), float(hi)], value_from='scalar')
    return _grow(source, target, changes, 'add_value_distribution', bins=int(bins), value_range=[float(lo), float(hi)])


def deepen(source, target, extra):
    """Add `extra` attention blocks after the existing ones, identity-initialised: their output
    projections (attention `out` and the feed-forward's last layer) start at zero, so with the
    pre-norm residual blocks every output is unchanged, while the gradient reaches those
    projections from the first update. The other new weights start as the constructor builds
    them; Adam's slots stay with the old parameters."""
    if int(extra) < 1:
        raise ValueError('deepen needs at least one new block')
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['config'].get('separate_critic'):
        raise ValueError('deepen the shared network only: take the separate critic out first')
    layers = int(state['config'].get('layers', 3))

    def zero_new_projections(weights):
        for i in range(layers, layers + int(extra)):
            for key in ('out.weight', 'out.bias', 'ff.2.weight', 'ff.2.bias'):
                weights[f'blocks.{i}.{key}'].zero_()
    return _grow(source, target, dict(layers=layers + int(extra)), 'deepen', prepare=zero_new_projections,
                 extra=int(extra), layers_before=layers)


def add_order_choices(source, target):
    """Add the head that scores feeding choices, and turn the two lane options on.

    The head has zero weights and the bias CHOICE_BIAS, so every output the checkpoint gave
    before is unchanged, and a greedy policy plays exactly as before. The new feeding choices
    of one decision together start at the plain blind selection's score plus that bias, so a
    SAMPLING policy that holds a Dagger now feeds about one time in nine where it would have
    selected the blind: "function preserving" holds for the old candidates, not for the
    sampled behaviour in those states.
    """
    from balatro_ai.model import CHOICE_BIAS
    return _grow(source, target, dict(auto_order=True, order_choices=True), 'add_order_choices',
                 choice_bias=CHOICE_BIAS)


def add_effect_table(source, target):
    """Add the effect table (what each card's text says) behind a layer of zeros.

    The table is stored in the checkpoint; the layer that reads it starts at zero, so no output
    changes until training moves it.
    """
    from balatro_ai import effects_table
    return _grow(source, target, dict(effect_table=True), 'add_effect_table', columns=effects_table.E)


def add_separate_critic(source, target):
    """Split a critic off the shared network: a second network that starts as its exact copy.

    The copy takes the shared network's weights and Adam's moments, so every output and the
    actor's training are unchanged at the split; from then on advantages and returns come from
    the critic, which trains and is clipped on its own (model.ActorCritic, ppo.optimize).
    """
    import copy
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import critic_from_shared
    state = _grow(source, target, dict(separate_critic=True), 'add_separate_critic')
    model = model_from_config(state['schema'], state['config'])
    state['model'] = critic_from_shared(state['model'], model)
    names = [name for name, _ in model.named_parameters()]
    moments = state['optimizer']['state']
    for i, name in enumerate(names):
        if name.startswith('critic.') and names.index(name[len('critic.'):]) in moments:
            moments[i] = copy.deepcopy(moments[names.index(name[len('critic.'):])])
    state['progress']['surgery'][-1]['added'] = sorted(k for k in state['model'] if k.startswith('critic.'))
    torch.save(state, target)
    return state


def add_hidden_draws(source, target, draws=32):
    """Let a separate critic read the next `draws` cards the real run will draw.

    Training-only information (native option hidden_draws, collector only): the critic's
    reader ends in a layer of zeros, so no value changes until training moves it, and the
    policy never reads the rows. The source must already have a separate critic.
    """
    state = torch.load(source, map_location='cpu', weights_only=False)
    if not state['config'].get('separate_critic'):
        raise ValueError('split a critic off first (--separate-critic): the policy must never read hidden rows')
    if state['config'].get('hidden_draws'):
        raise ValueError('this checkpoint already reads hidden rows')
    return _grow(source, target, dict(hidden_draws=int(draws)), 'add_hidden_draws', draws=int(draws))


def add_hidden_blind(source, target):
    """Let a separate critic read what the next blind does with the real run's future.

    Training-only (native option hidden_blind, collector only): a summary of the next blind
    played greedily on a copy of the real run, read through a layer of zeros, so no value
    changes until training moves it. The source must already have a separate critic.
    """
    state = torch.load(source, map_location='cpu', weights_only=False)
    if not state['config'].get('separate_critic'):
        raise ValueError('split a critic off first (--separate-critic): the policy must never read hidden rows')
    if state['config'].get('hidden_blind'):
        raise ValueError('this checkpoint already reads the next-blind summary')
    return _grow(source, target, dict(hidden_blind=True), 'add_hidden_blind')


def add_privileged_value(source, target, draws=32, blind=True):
    """AlphaDefect's privileged value, without a second network: the shared network's value heads
    get a small MLP over [state summary, hidden summary] that starts at zero (model.ActorCritic,
    privileged_value). Training-only rows (native options hidden_draws / hidden_blind, collector
    only); no output changes until training moves it, and the policy never reads the rows.
    """
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['config'].get('separate_critic'):
        raise ValueError('take the separate critic out first: privileged_value replaces it')
    if state['config'].get('privileged_value'):
        raise ValueError('this checkpoint already has a privileged value head')
    changes = dict(privileged_value=True, hidden_draws=int(draws), hidden_blind=bool(blind))
    return _grow(source, target, changes, 'add_privileged_value', draws=int(draws), blind=bool(blind))


def _shrink(source, target, config, prefixes, kind, **record):
    """Carry a checkpoint into the smaller model `config` builds: tensors under `prefixes` go,
    every other tensor and its Adam moments stay with their parameters."""
    state = torch.load(source, map_location='cpu', weights_only=False)
    old_names = [name for name, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    model = model_from_config(state['schema'], config)
    weights = {k: v for k, v in state['model'].items() if not k.startswith(prefixes)}
    model.load_state_dict(weights)                       # strict: exactly the kept tensors
    names = [name for name, _ in model.named_parameters()]
    optimizer = state['optimizer']
    if len(optimizer['param_groups']) != 1 or len(optimizer['param_groups'][0]['params']) != len(old_names):
        raise ValueError('optimizer state does not match the checkpoint\'s parameters')
    optimizer['state'] = {names.index(name): optimizer['state'][i] for i, name in enumerate(old_names)
                          if i in optimizer['state'] and name in names}
    optimizer['param_groups'][0]['params'] = list(range(len(names)))
    progress = dict(state['progress'])
    progress['surgery'] = progress.get('surgery', []) + [dict(
        kind=kind, source=str(source), source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        removed=sorted(set(state['model']) - set(weights)), **record)]
    state.update(config=config, model=model.state_dict(), optimizer=optimizer, progress=progress)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return state


def remove_hidden_blind(source, target):
    """Take the next-blind summary off a privileged value head (the author, 11-27: it costs about
    a tenth of the environment's time), keeping the draws. The policy is unchanged; the value is
    what the head gave without the summary, and training re-adapts it."""
    state = torch.load(source, map_location='cpu', weights_only=False)
    if not state['config'].get('hidden_blind'):
        raise ValueError('this checkpoint does not read the next-blind summary')
    config = {k: v for k, v in state['config'].items() if k != 'hidden_blind'}
    return _shrink(source, target, config, ('privileged_blind_in.', 'critic.hidden_blind_in.'),
                   'remove_hidden_blind', function_preserving='policy')


def remove_privileged_value(source, target):
    """Take the privileged value head (and the hidden rows it read) out of a checkpoint, keeping
    the rest: the policy, win head and plain value heads are those the model had without the
    hidden rows, and Adam's moments stay with their parameters. The author's rule of 11-27 ("如果本机
    证明了收益是负的或者不明显可以拆掉"); 11-28, both seeds pooled on 14,400 games: +308/-273 wins
    (p 0.16), stage -0.19 (-0.27 to -0.11)."""
    state = torch.load(source, map_location='cpu', weights_only=False)
    if not state['config'].get('privileged_value'):
        raise ValueError('this checkpoint has no privileged value head')
    # The hidden options go away entirely: a native module older than them must still start.
    config = {k: v for k, v in state['config'].items() if k not in ('hidden_draws', 'hidden_blind')}
    config['privileged_value'] = False
    return _shrink(source, target, config, ('privileged_',), 'remove_privileged_value', function_preserving='policy')


def remove_separate_critic(source, target):
    """Take a separate critic (and the hidden rows it read) out of a checkpoint, keeping the rest.

    The shared network kept training its own value head next to the critic, so it carries on
    alone: its logits, value and win logit are exactly those of `actor_outputs` before, and
    Adam's moments stay with their parameters. The author's call of 11-27 after the 7,200-game
    check (+15 wins, p 0.40): withdraw without going back in time.
    """
    state = torch.load(source, map_location='cpu', weights_only=False)
    if not state['config'].get('separate_critic'):
        raise ValueError('this checkpoint has no separate critic')
    old_names = [name for name, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    # The hidden options go away entirely: a native module older than them must still start.
    config = {k: v for k, v in state['config'].items() if k not in ('hidden_draws', 'hidden_blind')}
    config['separate_critic'] = False
    model = model_from_config(state['schema'], config)
    weights = {k: v for k, v in state['model'].items() if not k.startswith('critic.')}
    model.load_state_dict(weights)                       # strict: exactly the shared network's tensors
    names = [name for name, _ in model.named_parameters()]
    optimizer = state['optimizer']
    if len(optimizer['param_groups']) != 1 or len(optimizer['param_groups'][0]['params']) != len(old_names):
        raise ValueError('optimizer state does not match the checkpoint\'s parameters')
    optimizer['state'] = {names.index(name): optimizer['state'][i] for i, name in enumerate(old_names)
                          if i in optimizer['state'] and name in names}
    optimizer['param_groups'][0]['params'] = list(range(len(names)))
    progress = dict(state['progress'])
    progress['surgery'] = progress.get('surgery', []) + [dict(
        kind='remove_separate_critic', source=str(source),
        source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        removed=sorted(set(state['model']) - set(weights)), function_preserving='policy')]
    state.update(config=config, model=model.state_dict(), optimizer=optimizer, progress=progress)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return state


def stake_difference(old_checkpoint, new_checkpoint, native_kwargs, steps=40, lanes=64):
    """Old against new on the trained stake, and new against itself when only the stake inputs change."""
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv
    from balatro_ai.model import to_tensors
    from balatro_ai.train import ALL_DECKS
    old, old_state = load_model_checkpoint(old_checkpoint)
    new, _ = load_model_checkpoint(new_checkpoint)
    base = int(sorted(old_state['progress'].get('stakes', [1]))[0])
    env = NativeEnv(num_envs=lanes, num_threads=4, seed=97, stakes=[base], decks=ALL_DECKS, **native_kwargs)
    packet = env.reset()
    worst = dict(trained_stake=0., other_stakes=0.)
    flipped = states = 0
    for step in range(steps):
        obs = to_tensors(packet)
        a, b = old(obs), new(obs)
        legal = obs['mask']
        worst['trained_stake'] = max(worst['trained_stake'], float((a[0] - b[0])[legal].abs().max()),
                                     float((a[1] - b[1]).abs().max()), float((a[2] - b[2]).abs().max()))
        flipped += int((a[0].argmax(-1) != b[0].argmax(-1)).sum())
        states += lanes
        other = dict(obs)
        stake = 2 + step % 7
        other['meta'] = obs['meta'].clone()
        other['meta'][:, 1] = stake
        other['global'] = obs['global'].clone()
        other['global'][:, STAKE_COLUMN] = stake / 8.
        c = new(other)
        worst['other_stakes'] = max(worst['other_stakes'], float((c[0] - b[0])[legal].abs().max()),
                                    float((c[1] - b[1]).abs().max()), float((c[2] - b[2]).abs().max()))
        packet = env.step(torch.multinomial(b[0].softmax(-1), 1).squeeze(1).numpy())
    return dict(worst, greedy_action_changed=flipped / states, states=states)


@torch.no_grad()
def max_difference(old_checkpoint, new_checkpoint, native_kwargs, steps=40, lanes=64):
    """Largest output difference on real schema-7 observations (legal logits, values, win logits)."""
    import numpy as np
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    from balatro_ai.train import ALL_DECKS
    old, _ = load_model_checkpoint(old_checkpoint)
    new, _ = load_model_checkpoint(new_checkpoint)
    env = NativeEnv(num_envs=lanes, num_threads=4, seed=97, stakes=[1], decks=ALL_DECKS, **native_kwargs)
    packet = env.reset()
    worst = dict(logits=0., value=0., win=0.)
    flipped = states = 0
    for _ in range(steps):
        obs = to_tensors(packet)
        a, b = old(legacy_inputs(old, obs)), new(obs)
        legal = obs['mask']
        worst['logits'] = max(worst['logits'], float((a[0] - b[0])[legal].abs().max()))
        worst['value'] = max(worst['value'], float((a[1] - b[1]).abs().max()))
        worst['win'] = max(worst['win'], float((a[2] - b[2]).abs().max()))
        flipped += int((a[0].argmax(-1) != b[0].argmax(-1)).sum())
        states += lanes
        packet = env.step(torch.multinomial(b[0].softmax(-1), 1).squeeze(1).numpy())
    return dict(worst, greedy_action_changed=flipped / states, states=states)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--overrides', default='{}', help='JSON config overrides stored in the new checkpoint')
    parser.add_argument('--native', default='{"free_moves": false, "exhaustive_preview": true, "lookahead_samples": 4}')
    parser.add_argument('--effect-table', action='store_true',
                        help='add the table of what each card does, read through a zero layer')
    parser.add_argument('--order-choices', action='store_true',
                        help='add the head that scores feeding a joker to the Ceremonial Dagger')
    parser.add_argument('--spread-stake', action='store_true',
                        help='prepare a single-stake checkpoint for multi-stake training instead of widening')
    parser.add_argument('--separate-critic', action='store_true',
                        help='split a critic off the shared network, starting as its exact copy')
    parser.add_argument('--hidden-draws', type=int, default=0,
                        help='let the separate critic read this many next draws of the real run (training only)')
    parser.add_argument('--hidden-blind', action='store_true',
                        help='let the separate critic read the real future of the next blind (training only)')
    parser.add_argument('--remove-separate-critic', action='store_true',
                        help='take the separate critic and its hidden rows out; the shared network carries on')
    parser.add_argument('--privileged-value', type=int, default=0, metavar='DRAWS',
                        help='AlphaDefect-style privileged value head reading this many next draws and the next-blind summary')
    parser.add_argument('--remove-hidden-blind', action='store_true',
                        help='take the next-blind summary off the privileged value (keep the draws)')
    parser.add_argument('--remove-privileged-value', action='store_true',
                        help='take the privileged value head and its hidden rows out; the shared network carries on')
    parser.add_argument('--deepen', type=int, default=0, metavar='BLOCKS',
                        help='add this many identity-initialised attention blocks after the existing ones')
    parser.add_argument('--value-bins', type=int, default=0, metavar='BINS',
                        help='add categorical value heads (HL-Gauss) of this many bins, starting at zero')
    parser.add_argument('--value-range', type=float, nargs=2, default=(-1.5, 1.75), metavar=('LO', 'HI'))
    parser.add_argument('--split-discard-whatifs', action='store_true',
                        help='a zero-initialised reader for the discard what-ifs, before discard_samples is switched on')
    args = parser.parse_args(argv)
    if args.split_discard_whatifs:
        state = split_discard_whatifs(args.source, args.target)
        from balatro_ai.env import native_options
        print(json.dumps(dict(discard_whatif_split=True,
                              **max_difference(args.source, args.target, native_options(state['config'])))))
        return 0
    if args.value_bins:
        state = add_value_distribution(args.source, args.target, args.value_bins, *args.value_range)
        from balatro_ai.env import native_options
        print(json.dumps(dict(value_bins=state['config']['value_bins'],
                              **max_difference(args.source, args.target, native_options(state['config'])))))
        return 0
    if args.deepen:
        state = deepen(args.source, args.target, args.deepen)
        from balatro_ai.env import native_options
        print(json.dumps(dict(layers=state['config']['layers'],
                              **max_difference(args.source, args.target, native_options(state['config'])))))
        return 0
    if args.remove_privileged_value:
        state = remove_privileged_value(args.source, args.target)
        print(json.dumps(dict(privileged_value=False, removed=len(state['progress']['surgery'][-1]['removed']))))
        return 0
    if args.remove_hidden_blind:
        state = remove_hidden_blind(args.source, args.target)
        print(json.dumps(dict(hidden_blind=False, removed=len(state['progress']['surgery'][-1]['removed']))))
        return 0
    if args.privileged_value:
        state = add_privileged_value(args.source, args.target, draws=args.privileged_value)
        print(json.dumps(dict(privileged_value=True, hidden_draws=state['config']['hidden_draws'],
                              added=len(state['progress']['surgery'][-1]['added']))))
        return 0
    if args.remove_separate_critic:
        state = remove_separate_critic(args.source, args.target)
        print(json.dumps(dict(separate_critic=False, removed=len(state['progress']['surgery'][-1]['removed']))))
        return 0
    if args.hidden_blind:
        state = add_hidden_blind(args.source, args.target)
        print(json.dumps(dict(hidden_blind=True, added=len(state['progress']['surgery'][-1]['added']))))
        return 0
    if args.hidden_draws:
        state = add_hidden_draws(args.source, args.target, args.hidden_draws)
        print(json.dumps(dict(hidden_draws=state['config']['hidden_draws'],
                              added=len(state['progress']['surgery'][-1]['added']))))
        return 0
    if args.separate_critic:
        state = add_separate_critic(args.source, args.target)
        from balatro_ai.env import native_options
        print(json.dumps(max_difference(args.source, args.target, native_options(state['config']))))
        return 0
    if args.effect_table:
        state = add_effect_table(args.source, args.target)
        native = {key: state['config'][key] for key in ('free_moves', 'exhaustive_preview', 'lookahead_samples',
                                                        'auto_order') if key in state['config']}
        print(json.dumps(max_difference(args.source, args.target, native)))
        return 0
    if args.order_choices:
        state = add_order_choices(args.source, args.target)
        native = {key: state['config'][key] for key in ('free_moves', 'exhaustive_preview', 'lookahead_samples',
                                                        'auto_order') if key in state['config']}
        print(json.dumps(max_difference(args.source, args.target, native)))
        return 0
    if args.spread_stake:
        state = spread_stake(args.source, args.target)
        report = dict(target=str(args.target), sha256=hashlib.sha256(Path(args.target).read_bytes()).hexdigest(),
                      update=state['progress']['update'], steps=state['progress']['steps'],
                      surgery=state['progress']['surgery'][-1],
                      difference=stake_difference(args.source, args.target, json.loads(args.native)))
        Path(str(args.target) + '.surgery.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                            encoding='utf-8')
        print(json.dumps(report['difference']))
        return report
    from balatro_ai.env import NativeEnv
    spec = NativeEnv(num_envs=1, num_threads=1).spec()
    overrides = json.loads(args.overrides)
    state = widen(args.source, args.target, spec, overrides)
    report = dict(target=str(args.target), sha256=hashlib.sha256(Path(args.target).read_bytes()).hexdigest(),
                  update=state['progress']['update'], steps=state['progress']['steps'],
                  surgery=state['progress']['surgery'][-1],
                  difference=max_difference(args.source, args.target, json.loads(args.native)))
    Path(str(args.target) + '.surgery.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(report['difference']))
    return report


if __name__ == '__main__':
    main()
