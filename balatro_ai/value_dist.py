"""A categorical value head (HL-Gauss: Imani and White 2018; Farebrother et al. 2024; AlphaDefect's critic).

The return is predicted as a distribution over ``bins`` equal bins of ``[lo, hi]``. Its training target
is a Gaussian centred on the observed return (width ``sigma_ratio`` bin widths), integrated over the
bins, so neighbouring bins share the credit; the loss is the cross-entropy. The value is the mean of
the distribution. A return outside the range counts as the range's edge.
"""
import math

import torch


def support(lo, hi, bins):
    """The bin centres."""
    width = (hi - lo) / bins
    return torch.linspace(lo + width / 2, hi - width / 2, bins)


def hl_gauss_targets(returns, lo, hi, bins, sigma_ratio=0.75):
    """Target distributions [n, bins] for the returns [n]."""
    width = (hi - lo) / bins
    sigma = sigma_ratio * width
    edges = torch.linspace(lo, hi, bins + 1, device=returns.device, dtype=torch.float32)
    y = returns.float().clamp(lo, hi)[:, None]
    cdf = torch.special.erf((edges[None] - y) / (sigma * math.sqrt(2)))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(1, keepdim=True).clamp_min(1e-12)


def expectation(logits, centres):
    """The mean of the distributions given by ``logits`` [n, bins]."""
    return (logits.float().softmax(-1) * centres.to(logits.device)).sum(-1)


def loss(logits, returns, lo, hi, sigma_ratio=0.75):
    """Mean cross-entropy of ``logits`` [n, bins] against the HL-Gauss targets of ``returns``."""
    target = hl_gauss_targets(returns, lo, hi, logits.shape[-1], sigma_ratio)
    return -(target * logits.float().log_softmax(-1)).sum(-1).mean()
