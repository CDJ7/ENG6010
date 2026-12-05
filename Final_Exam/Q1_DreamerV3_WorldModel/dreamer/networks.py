"""MLP building blocks of the agent: encoder, decoder and the scalar heads.

DreamerV3 uses LayerNorm + SiLU MLPs everywhere; the reward and critic heads output 255 two-hot logits whose
output layer is initialised to zero (so the first predictions are exactly 0, `outscale=0.0` in the official
code). Vector inputs go through symlog before the encoder, and the decoder predicts symlog(x) with an MSE loss.
`mode="mse"` (the symlog / two-hot ablation) switches all of that off: raw inputs, raw MSE targets, a scalar
reward and critic output.
"""
from __future__ import annotations

import torch
from torch import nn

from .dists import BoundedNormal, TwoHot, make_bins, symlog


class MLP(nn.Module):
    """[Linear -> LayerNorm -> SiLU] x layers, then an optional output Linear."""

    def __init__(self, inp: int, out: int | None, units: int = 256, layers: int = 2, out_init_zero=False):
        super().__init__()
        mods, d = [], inp
        for _ in range(layers):
            mods += [nn.Linear(d, units, bias=False), nn.LayerNorm(units), nn.SiLU()]
            d = units
        self.body = nn.Sequential(*mods)
        self.out = nn.Linear(d, out) if out is not None else None
        if self.out is not None and out_init_zero:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.out_dim = out if out is not None else d

    def forward(self, x):
        x = self.body(x)
        return self.out(x) if self.out is not None else x


class Encoder(nn.Module):
    """x_t (feature vector of LiDAR + goal + velocity + previous action) -> embedding e_t."""

    def __init__(self, obs_dim: int, units=256, layers=2, use_symlog=True):
        super().__init__()
        self.use_symlog = use_symlog
        self.mlp = MLP(obs_dim, None, units, layers)
        self.out_dim = self.mlp.out_dim

    def forward(self, obs_vec):
        return self.mlp(symlog(obs_vec) if self.use_symlog else obs_vec)


class Decoder(nn.Module):
    """Model state feature -> reconstruction of x_t, trained with MSE on symlog(x_t) (or raw x_t)."""

    def __init__(self, feat_dim: int, obs_dim: int, units=256, layers=2, use_symlog=True):
        super().__init__()
        self.use_symlog = use_symlog
        self.mlp = MLP(feat_dim, obs_dim, units, layers)

    def forward(self, feat):
        return self.mlp(feat)

    def loss(self, feat, obs_vec):
        """Per-step loss (sum over dims)."""
        target = symlog(obs_vec) if self.use_symlog else obs_vec
        return ((self.forward(feat) - target) ** 2).sum(-1)

    def predict(self, feat):
        """Reconstruction in the original space (symexp of the output)."""
        from .dists import symexp
        y = self.forward(feat)
        return symexp(y) if self.use_symlog else y


class ScalarHead(nn.Module):
    """Reward or critic head. mode='twohot': 255-bin two-hot in symlog space; mode='mse': scalar regression."""

    def __init__(self, feat_dim: int, units=256, layers=2, mode="twohot", bins=255):
        super().__init__()
        self.mode = mode
        if mode == "twohot":
            self.register_buffer("bins", make_bins(bins))
            self.mlp = MLP(feat_dim, bins, units, layers, out_init_zero=True)
        else:
            self.mlp = MLP(feat_dim, 1, units, layers, out_init_zero=True)

    def forward(self, feat):
        out = self.mlp(feat)
        return TwoHot(out, self.bins) if self.mode == "twohot" else out.squeeze(-1)

    def predict(self, feat):
        d = self.forward(feat)
        return d.mean() if self.mode == "twohot" else d

    def loss(self, feat, target):
        """Per-element negative log-likelihood (two-hot cross-entropy) or squared error."""
        d = self.forward(feat)
        if self.mode == "twohot":
            return -d.log_prob(target)
        return (d - target) ** 2


class ContinueHead(nn.Module):
    """Bernoulli head predicting c_t = 1 - is_terminal."""

    def __init__(self, feat_dim: int, units=256, layers=2):
        super().__init__()
        self.mlp = MLP(feat_dim, 1, units, layers)

    def forward(self, feat):
        return self.mlp(feat).squeeze(-1)                 # logits

    def loss(self, feat, cont):
        return nn.functional.binary_cross_entropy_with_logits(self.forward(feat), cont, reduction="none")

    def prob(self, feat):
        return torch.sigmoid(self.forward(feat))


class Actor(nn.Module):
    """pi(a_t | s_t): bounded normal over the 3 velocity actions in [-1, 1]."""

    def __init__(self, feat_dim: int, act_dim: int, units=256, layers=2, min_std=0.1, max_std=1.0):
        super().__init__()
        self.mlp = MLP(feat_dim, 2 * act_dim, units, layers)
        self.min_std, self.max_std = min_std, max_std

    def forward(self, feat):
        return BoundedNormal(self.mlp(feat), self.min_std, self.max_std)
