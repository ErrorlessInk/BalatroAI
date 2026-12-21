"""The update reports how well the critic explained the returns it was trained towards.

On gold stake the value loss is a tiny number that says nothing by itself (returns are small
and almost every game is lost). The share of the returns' variance that the critic's values
account for is the readable version: 1 is a perfect critic, 0 is no better than predicting the
mean, below 0 is worse than that.
"""

import pytest
import torch

from test_sparse_rows import rollout_and_update


def test_explained_variance_of_known_cases():
    from balatro_ai.train import explained_variance
    returns = torch.tensor([0., 1., 2., 3.])
    assert explained_variance(returns.clone(), returns) == pytest.approx(1.)
    assert explained_variance(torch.full((4,), 1.5), returns) == pytest.approx(0.)          # the mean
    assert explained_variance(returns + 5., returns) == pytest.approx(1.)                     # an offset is not variance
    assert explained_variance(-returns, returns) == pytest.approx(-3.)                        # worse than the mean
    assert explained_variance(torch.tensor([.5, 1., 2., 3.5]), returns) == pytest.approx(1 - .25 / 5)
    assert explained_variance(torch.zeros(4), torch.ones(4)) == 0.                             # nothing to explain
    assert explained_variance(torch.zeros(1), torch.ones(1)) == 0.                             # one sample


def test_the_update_reports_what_the_critic_explained_before_it_learned():
    from balatro_ai.credit import compute_advantages
    batch, metrics, _ = rollout_and_update(pack=False)
    _, returns = compute_advantages(batch, dict(epochs=2, minibatch=7))
    values, target = batch['values'].flatten().float(), returns.flatten().float()
    expected = 1. - float((target - values).var()) / float(target.var())
    assert metrics['value_explained'] == pytest.approx(expected, abs=1e-6)
    # An untrained critic on noise rewards explains nothing: the number is not a constant 1.
    assert metrics['value_explained'] < .5
