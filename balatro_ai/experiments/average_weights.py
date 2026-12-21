"""The plain average of several snapshots' weights, saved as a checkpoint for evaluation.

    python -m balatro_ai.experiments.average_weights --output <mean.pt> <ckpt> <ckpt> [...]

A diagnostic for a plateau. If training moves the policy around a good point without getting
closer to it (steps too large for their noise), the average of recent snapshots sits nearer
that point than any one of them and scores higher. If the snapshots lie in different regions
the average scores lower than each of them, and nothing is learned about noise.

Floating-point weights are averaged; integer buffers, the config, the schema and the progress
record come from the last checkpoint. The optimizer state is dropped: the result is for
``frozen_options`` and friends, never for resuming.
"""
from __future__ import annotations

import argparse
from pathlib import Path


# Weights a surgery adds to a running line (surgery.py): they may be missing from earlier snapshots.
# 12-01: the Dagger choice head (add_order_choices), the discard what-ifs' reader
# (split_discard_whatifs) and the categorical value heads (add_value_distribution).
ADDED_IN_WINDOW = ('critic.', 'privileged_', 'choice.', 'discard_attrs.', 'value_dist_')


def average(paths, output):
    import torch
    states = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
    last = states[-1]
    model = {}
    for name, value in last['model'].items():
        # A separate critic split off, or a privileged value head added, inside the window exists
        # only in the later snapshots: its weights are averaged over those. Every other weight
        # must be in all of them.
        having = [s for s in states if name in s['model']] if name.startswith(ADDED_IN_WINDOW) else states
        if any(name not in s['model'] or s['model'][name].shape != value.shape for s in having):
            raise ValueError(f'the checkpoints do not share the weight {name!r} with one shape')
        if value.is_floating_point():
            model[name] = torch.stack([s['model'][name].double() for s in having]).mean(0).to(value.dtype)
        else:
            model[name] = value.clone()
    result = {key: value for key, value in last.items() if key not in ('model', 'optimizer', 'scaler')}
    result.update(model=model, averaged_from=[Path(path).name for path in paths])
    torch.save(result, output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoints', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    result = average(args.checkpoints, args.output)
    print(f"averaged {len(args.checkpoints)} checkpoints into {args.output}: {', '.join(result['averaged_from'])}")


if __name__ == '__main__':
    main()
