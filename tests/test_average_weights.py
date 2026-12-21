"""Averaging snapshots across a surgery that adds weights (experiments/average_weights.py): the
weights the surgery added exist only in the later snapshots and are averaged over those (12-01:
the 5090's scorer stopped on the Dagger choice head added at u6260)."""
import pytest
import torch

from balatro_ai.experiments.average_weights import average
from balatro_ai.model import ActorCritic

SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=52, candidates=4, schema_version=1, action_version=2)


def save(path, model, config, update):
    torch.save(dict(format_version=1, schema=SPEC, config=config, progress=dict(update=update, steps=update * 10),
                    model=model.state_dict()), path)


@pytest.mark.parametrize('grown, extra', [
    (dict(order_choices=True), 'choice.'),
    (dict(discard_whatif_split=True), 'discard_attrs.'),
    (dict(value_bins=9), 'value_dist_'),
])
def test_weights_a_surgery_added_are_averaged_over_the_snapshots_that_have_them(tmp_path, grown, extra):
    torch.manual_seed(1)
    old = ActorCritic(SPEC, width=32, layers=1, heads=4)
    new = ActorCritic(SPEC, width=32, layers=1, heads=4, **grown)
    missing, _ = new.load_state_dict(old.state_dict(), strict=False)
    assert missing and all(k.startswith(extra) for k in missing)
    with torch.no_grad():
        for name, p in new.named_parameters():
            if name.startswith(extra):
                p.add_(0.5)
    save(tmp_path / 'a.pt', old, dict(width=32, layers=1, heads=4), 10)
    save(tmp_path / 'b.pt', old, dict(width=32, layers=1, heads=4), 20)
    save(tmp_path / 'c.pt', new, dict(width=32, layers=1, heads=4, **grown), 30)
    result = average([tmp_path / 'a.pt', tmp_path / 'b.pt', tmp_path / 'c.pt'], tmp_path / 'mean.pt')
    for name, value in new.state_dict().items():
        if name.startswith(extra):
            torch.testing.assert_close(result['model'][name], value)
    assert result['config'].get(next(iter(grown))) == next(iter(grown.values()))


def test_a_weight_missing_for_another_reason_still_stops_the_average(tmp_path):
    torch.manual_seed(2)
    a = ActorCritic(SPEC, width=32, layers=1, heads=4)
    b = ActorCritic(SPEC, width=32, layers=2, heads=4)
    save(tmp_path / 'a.pt', a, dict(width=32, layers=1, heads=4), 10)
    save(tmp_path / 'b.pt', b, dict(width=32, layers=2, heads=4), 20)
    with pytest.raises(ValueError):
        average([tmp_path / 'a.pt', tmp_path / 'b.pt'], tmp_path / 'mean.pt')
