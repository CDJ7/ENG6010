"""Distributions and transforms of DreamerV3 (Hafner et al., 2023/2025, "Mastering Diverse Domains through
World Models"), checked against danijar/dreamerv3 (`embodied/jax/outs.py`, `nets.py`).

* symlog / symexp: squash targets of unknown scale (Eq. "symlog(x) = sign(x) ln(|x| + 1)").
* TwoHot: a categorical over 255 bins equally spaced in symlog space (-20..20); the target y is encoded as
  weights on the two nearest bins, the loss is cross-entropy, and the prediction is symexp(sum p_i b_i).
  The gradient of cross-entropy w.r.t. the logits is (p - target), bounded in [-1, 1] whatever the scale of y.
* unimix: 1 % uniform mixing of categorical probabilities, so no class has probability 0 (keeps KL finite).
* OneHotST: categorical sample with straight-through gradients (the RSSM's 32 x 32 latent).
* BoundedNormal: the continuous actor (mean through tanh, std in [min_std, max_std]).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------ symlog
def symlog(x: torch.Tensor) -> torch.Tensor:
    """sign(x) * ln(|x| + 1): identity near 0, logarithmic for large |x| (both signs)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


# ------------------------------------------------------------------------------------------------ two-hot
class TwoHot:
    """Discrete regression head over `bins` (symlog space). logits: (..., K).

    mode() / mean() give the prediction in the ORIGINAL space (symexp of the expected bin);
    log_prob(y) is the two-hot cross-entropy term for a target y in the original space.
    """

    def __init__(self, logits: torch.Tensor, bins: torch.Tensor):
        self.logits = logits
        self.probs = torch.softmax(logits, -1)
        self.bins = bins

    def mean(self) -> torch.Tensor:
        return symexp((self.probs * self.bins).sum(-1))

    mode = mean

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        target = twohot_encode(symlog(y), self.bins)
        return (target * torch.log_softmax(self.logits, -1)).sum(-1)


def make_bins(n: int = 255, low: float = -20.0, high: float = 20.0) -> torch.Tensor:
    """Bins equally spaced in symlog space (official: linspace(-20, 20, 255))."""
    return torch.linspace(low, high, n)


def twohot_encode(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Two-hot encoding of x (already in bin space) over sorted `bins`: weights on the two neighbouring bins,
    linear in the distance, summing to 1. Values outside the range go fully to the end bin."""
    x = x.clamp(bins[0], bins[-1])
    k = bins.numel()
    above = torch.searchsorted(bins, x.detach().contiguous(), right=True).clamp(1, k - 1)   # index of upper bin
    below = above - 1
    b_lo, b_hi = bins[below], bins[above]
    w_hi = ((x - b_lo) / (b_hi - b_lo)).clamp(0, 1)
    w_lo = 1 - w_hi
    out = torch.zeros(*x.shape, k, dtype=x.dtype, device=x.device)
    out.scatter_(-1, below.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_add_(-1, above.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def twohot_decode(weights: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Expected bin value of a (two-hot or softmax) weight vector, in bin space."""
    return (weights * bins).sum(-1)


# ------------------------------------------------------------------------------------------------ categorical
def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """(1 - unimix) * softmax(logits) + unimix / K."""
    probs = torch.softmax(logits, -1)
    if unimix > 0:
        probs = (1 - unimix) * probs + unimix / probs.shape[-1]
    return probs


class OneHotST:
    """Independent categoricals (..., groups, classes) with straight-through one-hot samples."""

    def __init__(self, logits: torch.Tensor, unimix: float = 0.01):
        self.probs = unimix_probs(logits, unimix)
        self.logits = torch.log(self.probs)

    def sample(self) -> torch.Tensor:
        # Gumbel-max sampling (same distribution as multinomial, much faster on CPU)
        u = torch.rand_like(self.logits).clamp_(1e-20, 1.0)
        idx = (self.logits - torch.log(-torch.log(u))).argmax(-1)
        onehot = F.one_hot(idx, self.probs.shape[-1]).to(self.probs.dtype)
        return onehot + self.probs - self.probs.detach()            # straight-through gradient

    def mode(self) -> torch.Tensor:
        onehot = F.one_hot(self.probs.argmax(-1), self.probs.shape[-1]).to(self.probs.dtype)
        return onehot + self.probs - self.probs.detach()

    def entropy(self) -> torch.Tensor:
        return -(self.probs * self.logits).sum(-1).sum(-1)


def kl_categorical(post_logits: torch.Tensor, prior_logits: torch.Tensor) -> torch.Tensor:
    """KL(post || prior) for (..., groups, classes) logits that are already log-probabilities; summed over groups."""
    p = torch.exp(post_logits)
    return (p * (post_logits - prior_logits)).sum(-1).sum(-1)


def kl_gaussian(mean_q, std_q, mean_p, std_p) -> torch.Tensor:
    """KL(N(mq, sq) || N(mp, sp)) of diagonal Gaussians, summed over the last axis."""
    var_q, var_p = std_q ** 2, std_p ** 2
    return (torch.log(std_p / std_q) + (var_q + (mean_q - mean_p) ** 2) / (2 * var_p) - 0.5).sum(-1)


# ------------------------------------------------------------------------------------------------ actor
class BoundedNormal:
    """Continuous actor distribution, as in DreamerV3's `bounded_normal` output:
    mean = tanh(x_mean), std = (max - min) * sigmoid(x_std + 2) + min. Samples are clipped to [-1, 1]."""

    def __init__(self, raw: torch.Tensor, min_std: float = 0.1, max_std: float = 1.0):
        m, s = raw.chunk(2, -1)
        self.mean = torch.tanh(m)
        self.std = (max_std - min_std) * torch.sigmoid(s + 2.0) + min_std
        self._normal = torch.distributions.Normal(self.mean, self.std)

    def rsample(self) -> torch.Tensor:
        return self._normal.rsample()

    def sample(self) -> torch.Tensor:
        return self._normal.sample()

    def mode(self) -> torch.Tensor:
        return self.mean

    def log_prob(self, a: torch.Tensor) -> torch.Tensor:
        return self._normal.log_prob(a).sum(-1)

    def entropy(self) -> torch.Tensor:
        return self._normal.entropy().sum(-1)


def max_entropy_normal(dims: int, max_std: float = 1.0) -> float:
    return dims * (0.5 + 0.5 * math.log(2 * math.pi) + math.log(max_std))
