"""Post-hoc numerical diagnosis must reject functional changes, not relax atol."""
import copy
import json

import torch

from balatro_ai.experiments.numerical_paths import (functional_guard, hash_tree,
                                                  output_comparison, parameter_comparison)


def outputs(logits, values):
    logits = torch.tensor(logits, dtype=torch.float32)
    return dict(logits=logits, logp=logits.log_softmax(-1), values=torch.tensor(values))


def test_input_fingerprint_covers_masks_targets_and_values():
    batch = dict(obs=dict(mask=torch.tensor([[True, False]]), global_state=torch.tensor([[1.,2.]])),
                 actions=torch.tensor([0]), old_logp=torch.tensor([0.]),
                 completed=[(dict(entities=torch.tensor([[1.,3.]])), 1.)])
    assert hash_tree(batch) == hash_tree(copy.deepcopy(batch))
    changed = copy.deepcopy(batch)
    changed['obs']['mask'][0,1] = True
    assert hash_tree(batch) != hash_tree(changed)
    changed = copy.deepcopy(batch)
    changed['old_logp'][0] = .01
    assert hash_tree(batch) != hash_tree(changed)


def test_functional_guard_uses_policy_ratios_values_and_relative_parameter_error():
    reference = outputs([[1.,0.,-torch.inf],[0.,1.,-torch.inf]], [1.,2.])
    mask = torch.tensor([[True,True,False],[True,True,False]])
    actions = torch.tensor([0,1])
    exact = output_comparison(reference, reference, mask, actions)
    params = parameter_comparison({'w':torch.tensor([1.,2.])}, {'w':torch.tensor([1.,2.])})
    assert exact['mean_kl'] == exact['ratio_p99'] == exact['value_max'] == 0
    assert functional_guard(exact, params, inputs_equal=True, steps_equal=True)
    changed = outputs([[1.2,0.,-torch.inf],[0.,1.,-torch.inf]], [1.,2.])
    assert not functional_guard(output_comparison(reference, changed, mask, actions), params,
                                inputs_equal=True, steps_equal=True)
    changed = outputs([[1.,0.,-torch.inf],[0.,1.,-torch.inf]], [1.01,2.])
    assert not functional_guard(output_comparison(reference, changed, mask, actions), params,
                                inputs_equal=True, steps_equal=True)
    different = parameter_comparison({'w':torch.tensor([1.,2.])}, {'w':torch.tensor([1.,2.01])})
    assert not functional_guard(exact, different, inputs_equal=True, steps_equal=True)
    assert not functional_guard(exact, params, inputs_equal=False, steps_equal=True)
    assert not functional_guard(exact, params, inputs_equal=True, steps_equal=False)


def test_nonfinite_diagnostic_is_rejected_and_remains_json_serializable():
    reference = outputs([[1.,0.,-torch.inf]], [1.])
    bad = outputs([[torch.nan,0.,-torch.inf]], [1.])
    mask = torch.tensor([[True,True,False]])
    row = output_comparison(reference, bad, mask, torch.tensor([0]))
    parameters = parameter_comparison({'w':torch.tensor([1.])}, {'w':torch.tensor([1.])})
    assert not row['finite']
    assert not functional_guard(row, parameters, inputs_equal=True, steps_equal=True)
    json.dumps(row, allow_nan=False)
