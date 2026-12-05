"""Recurrent State-Space Model (RSSM) of DreamerV3, plus the two ablation variants.

Default (latent="cat", deter=True), as in the paper:
    h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])          deterministic recurrent state ("sequence model")
    z_t ~ q(z_t | h_t, e_t)                          posterior: 32 categoricals x 32 classes ("encoder")
    z^_t ~ p(z^_t | h_t)                             prior ("dynamics predictor")
    model state s_t = [h_t, z_t]
Categoricals use 1 % unimix and straight-through gradients (dists.OneHotST).

Ablations (Q1.1):
    latent="gauss", deter=False   a SINGLE continuous Gaussian vector z_t (no h_t); transitions
                                  p(z_t | z_{t-1}, a_{t-1}) and q(z_t | z_{t-1}, a_{t-1}, e_t) are MLPs
    latent="cat",   deter=False   categorical z_t only (no deterministic recurrent path)
Without h_t the only memory is the sampled z_t, so information must survive a sampling step every 0.1 s.

KL balancing with free bits (`kl_loss`): dyn = max(1, KL(sg(q) || p)), rep = max(1, KL(q || sg(p))),
total = 0.5 * dyn + 0.1 * rep.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .dists import OneHotST, kl_categorical, kl_gaussian
from .networks import MLP


@dataclass
class State:
    deter: torch.Tensor            # (..., D) h_t (zeros-width when deter=False)
    stoch: torch.Tensor            # (..., S) flattened z_t sample
    stats: torch.Tensor            # categorical: log-probs (..., G, C); gauss: (..., 2*S) mean|std

    def detach(self):
        return State(self.deter.detach(), self.stoch.detach(), self.stats.detach())

    def index(self, i):
        return State(self.deter[:, i], self.stoch[:, i], self.stats[:, i])

    def flatten(self):
        """(B, T, ...) -> (B*T, ...)."""
        f = lambda x: x.reshape(-1, *x.shape[2:])
        return State(f(self.deter), f(self.stoch), f(self.stats))


def stack_states(states, dim=1):
    return State(torch.stack([s.deter for s in states], dim), torch.stack([s.stoch for s in states], dim),
                 torch.stack([s.stats for s in states], dim))


class RSSM(nn.Module):
    def __init__(self, embed_dim: int, act_dim: int, deter=256, groups=32, classes=32, gauss_dim=64,
                 units=256, latent="cat", use_deter=True, unimix=0.01, min_std=0.1):
        super().__init__()
        assert latent in ("cat", "gauss")
        self.latent, self.use_deter = latent, use_deter
        self.groups, self.classes, self.unimix, self.min_std = groups, classes, unimix, min_std
        self.stoch_dim = groups * classes if latent == "cat" else gauss_dim
        self.stats_dim = (groups, classes) if latent == "cat" else (2 * gauss_dim,)
        self.deter_dim = deter if use_deter else units
        self.act_dim = act_dim
        self.img_in = MLP(self.stoch_dim + act_dim, None, units, 1)
        if use_deter:
            self.gru = nn.GRUCell(units, deter)
        else:
            self.trans = MLP(units, None, units, 1)              # h-like summary of (z_{t-1}, a_{t-1}) only
        out = groups * classes if latent == "cat" else 2 * gauss_dim
        self.prior_net = MLP(self.deter_dim, out, units, 1)
        self.post_net = MLP(self.deter_dim + embed_dim, out, units, 1)

    # ------------------------------------------------------------------------------------- helpers
    @property
    def feat_dim(self) -> int:
        """Size of the model-state feature fed to every head: [h_t, z_t] (or z_t only without h)."""
        return (self.deter_dim if self.use_deter else 0) + self.stoch_dim

    def feat(self, s: State) -> torch.Tensor:
        return torch.cat([s.deter, s.stoch], -1) if self.use_deter else s.stoch

    def initial(self, batch: int, device=None) -> State:
        dev = device or next(self.parameters()).device
        stats = torch.zeros(batch, *self.stats_dim, device=dev)
        if self.latent == "cat":
            stats = torch.full((batch, *self.stats_dim), -torch.log(torch.tensor(float(self.classes))), device=dev)
        return State(torch.zeros(batch, self.deter_dim, device=dev), torch.zeros(batch, self.stoch_dim, device=dev),
                     stats)

    def _dist_sample(self, raw, sample=True):
        """raw network output -> (flattened z sample, stats)."""
        if self.latent == "cat":
            d = OneHotST(raw.reshape(*raw.shape[:-1], self.groups, self.classes), self.unimix)
            z = d.sample() if sample else d.mode()
            return z.reshape(*z.shape[:-2], -1), d.logits
        mean, std = raw.chunk(2, -1)
        std = 2 * torch.sigmoid(std / 2) + self.min_std
        z = mean + std * torch.randn_like(std) if sample else mean
        return z, torch.cat([mean, std], -1)

    # ------------------------------------------------------------------------------------- dynamics
    def sequence_model(self, prev: State, prev_action: torch.Tensor) -> torch.Tensor:
        """h_t = f(h_{t-1}, z_{t-1}, a_{t-1}) (GRU), or MLP(z_{t-1}, a_{t-1}) without the deterministic path."""
        x = self.img_in(torch.cat([prev.stoch, prev_action], -1))
        return self.gru(x, prev.deter) if self.use_deter else self.trans(x)

    def img_step(self, prev: State, prev_action: torch.Tensor, sample=True) -> State:
        """Prior step (imagination): h_t, then z^_t ~ p(z | h_t)."""
        h = self.sequence_model(prev, prev_action)
        z, stats = self._dist_sample(self.prior_net(h), sample)
        return State(h, z, stats)

    def obs_step(self, prev: State, prev_action: torch.Tensor, embed: torch.Tensor, is_first: torch.Tensor,
                 sample=True):
        """Posterior step: reset on is_first, then h_t, prior p(z | h_t) and posterior q(z | h_t, e_t)."""
        keep = (1.0 - is_first.float()).unsqueeze(-1)
        init = self.initial(prev.deter.shape[0])
        prev = State(prev.deter * keep + init.deter * (1 - keep), prev.stoch * keep,
                     prev.stats * keep.view(-1, *([1] * (prev.stats.dim() - 1))) +
                     init.stats * (1 - keep.view(-1, *([1] * (prev.stats.dim() - 1)))))
        prev_action = prev_action * keep
        h = self.sequence_model(prev, prev_action)
        zp, sp = self._dist_sample(self.prior_net(h), sample)
        zq, sq = self._dist_sample(self.post_net(torch.cat([h, embed], -1)), sample)
        return State(h, zq, sq), State(h, zp, sp)

    def observe(self, embed, actions, is_first, state: State | None = None):
        """Filter a (B, T) sequence. actions[:, t] is a_{t-1}, the command that led into step t."""
        B, T = embed.shape[:2]
        state = state or self.initial(B)
        posts, priors = [], []
        for t in range(T):
            state, prior = self.obs_step(state, actions[:, t], embed[:, t], is_first[:, t])
            posts.append(state)
            priors.append(prior)
        return stack_states(posts), stack_states(priors)

    def imagine_open_loop(self, start: State, actions: torch.Tensor, sample=False):
        """Roll the prior forward through a given action sequence (B, H, A) from `start` (open-loop dreams)."""
        states, s = [], start
        for t in range(actions.shape[1]):
            s = self.img_step(s, actions[:, t], sample)
            states.append(s)
        return stack_states(states)

    # ------------------------------------------------------------------------------------- loss
    def kl(self, post: State, prior: State) -> tuple[torch.Tensor, torch.Tensor]:
        """(KL(sg(q)||p), KL(q||sg(p))) per step."""
        if self.latent == "cat":
            dyn = kl_categorical(post.stats.detach(), prior.stats)
            rep = kl_categorical(post.stats, prior.stats.detach())
        else:
            mq, sq = post.stats.chunk(2, -1)
            mp, sp = prior.stats.chunk(2, -1)
            dyn = kl_gaussian(mq.detach(), sq.detach(), mp, sp)
            rep = kl_gaussian(mq, sq, mp.detach(), sp.detach())
        return dyn, rep

    def kl_loss(self, post: State, prior: State, dyn_scale=0.5, rep_scale=0.1, free=1.0):
        """KL balancing with free bits: dyn_scale * max(free, dyn) + rep_scale * max(free, rep)."""
        dyn, rep = self.kl(post, prior)
        loss = dyn_scale * torch.clamp(dyn, min=free) + rep_scale * torch.clamp(rep, min=free)
        return loss, dyn, rep
