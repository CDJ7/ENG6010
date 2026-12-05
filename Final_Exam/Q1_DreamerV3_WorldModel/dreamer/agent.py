"""The DreamerV3 agent: world-model learning, imagination, and actor-critic learning.

One call of `Agent.train_step(batch)` is one gradient update of all three parts, as in the paper:
  1. world_model_loss     reconstruction (symlog MSE) + reward (two-hot) + continue (BCE) + KL balancing
  2. imagine              H-step latent rollouts from every posterior state of the batch, actions from the actor
  3. lambda_returns       R^lambda_t = r_{t+1} + gamma c_{t+1} ((1 - lambda) v(s_{t+1}) + lambda R^lambda_{t+1})
  4. actor_loss           REINFORCE on (R - v) / max(1, S), S = EMA of the 5-95 % return range, + entropy bonus
  5. critic_loss          two-hot NLL of R^lambda + regulariser toward the slow (EMA) critic

Defaults follow the paper / danijar/dreamerv3: dyn 0.5, rep 0.1, free bits 1, H 15, gamma 0.997 (1 - 1/333),
lambda 0.95, entropy 3e-4, return-normalisation decay 0.99, slow critic mix 0.02 every update, unimix 1 %,
255 bins, gradient clipping. Sizes are reduced to train on a laptop CPU (see `AgentConfig`).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from .dists import symlog
from .networks import Actor, ContinueHead, Decoder, Encoder, ScalarHead
from .rssm import RSSM, State


@dataclass
class AgentConfig:
    obs_dim: int = 45
    act_dim: int = 3
    # model size (DreamerV3 "XS"-like, smaller for CPU)
    deter: int = 256
    groups: int = 32
    classes: int = 32
    gauss_dim: int = 64
    units: int = 256
    layers: int = 2
    # ablation switches
    latent: str = "cat"            # cat | gauss
    use_deter: bool = True
    head_mode: str = "twohot"      # twohot | mse  (mse also turns off symlog inputs/targets)
    reward_scale: float = 1.0      # multiplies env rewards before training (x100 ablation)
    # world model loss
    dyn_scale: float = 0.5
    rep_scale: float = 0.1
    free_bits: float = 1.0
    unimix: float = 0.01
    # actor-critic
    horizon: int = 15
    gamma: float = 0.997
    lam: float = 0.95
    entropy: float = 3e-4
    retnorm_decay: float = 0.99
    retnorm_low: float = 5.0
    retnorm_high: float = 95.0
    slow_mix: float = 0.02
    slow_reg: float = 1.0
    actor_grad: str = "reinforce"  # reinforce (paper) | backprop
    imag_starts: int = 512         # posterior states used as imagination starts (all B*T if <= 0)
    # optimisation
    wm_lr: float = 1e-4
    actor_lr: float = 3e-5
    critic_lr: float = 3e-5
    wm_clip: float = 1000.0
    ac_clip: float = 100.0
    eps: float = 1e-8

    def to_dict(self):
        return asdict(self)


class Agent(nn.Module):
    def __init__(self, cfg: AgentConfig):
        super().__init__()
        self.cfg = c = cfg
        sl = c.head_mode == "twohot"
        self.encoder = Encoder(c.obs_dim, c.units, c.layers, use_symlog=sl)
        self.rssm = RSSM(self.encoder.out_dim, c.act_dim, c.deter, c.groups, c.classes, c.gauss_dim, c.units,
                         c.latent, c.use_deter, c.unimix)
        f = self.rssm.feat_dim
        self.decoder = Decoder(f, c.obs_dim, c.units, c.layers, use_symlog=sl)
        self.reward = ScalarHead(f, c.units, c.layers, c.head_mode)
        self.cont = ContinueHead(f, c.units, c.layers)
        self.actor = Actor(f, c.act_dim, c.units, c.layers)
        self.critic = ScalarHead(f, c.units, c.layers, c.head_mode)
        self.slow_critic = ScalarHead(f, c.units, c.layers, c.head_mode)
        self.slow_critic.load_state_dict(self.critic.state_dict())
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)
        wm = [*self.encoder.parameters(), *self.rssm.parameters(), *self.decoder.parameters(),
              *self.reward.parameters(), *self.cont.parameters()]
        self.wm_params = wm
        self.wm_opt = torch.optim.Adam(wm, lr=c.wm_lr, eps=c.eps)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c.critic_lr, eps=1e-5)
        self.register_buffer("ret_scale", torch.ones(()))
        self.register_buffer("ret_init", torch.zeros(()))
        self.updates = 0

    # ===================================================================================== acting
    @torch.no_grad()
    def policy(self, state: State | None, prev_action, obs_vec, is_first, explore=True):
        """One environment step of the agent: update the posterior with x_t, then pick a_t.
        Returns (action (B, A) numpy, new state)."""
        dev = self.ret_scale.device
        obs = torch.as_tensor(obs_vec, dtype=torch.float32, device=dev)
        pa = torch.as_tensor(prev_action, dtype=torch.float32, device=dev)
        first = torch.as_tensor(is_first, dtype=torch.float32, device=dev)
        state = state or self.rssm.initial(obs.shape[0], dev)
        state, _ = self.rssm.obs_step(state, pa, self.encoder(obs), first)
        dist = self.actor(self.rssm.feat(state))
        a = dist.sample() if explore else dist.mode()
        return a.clamp(-1, 1).cpu().numpy(), state

    # ===================================================================================== world model
    def world_model_loss(self, batch):
        """Returns (loss, metrics, posterior states (B, T))."""
        c = self.cfg
        obs, act = batch["obs"], batch["action"]
        rew = batch["reward"] * c.reward_scale
        first, term = batch["is_first"], batch["is_terminal"]
        embed = self.encoder(obs)
        post, prior = self.rssm.observe(embed, act, first)
        feat = self.rssm.feat(post)
        dec = self.decoder.loss(feat, obs)
        rl = self.reward.loss(feat, rew)
        cl = self.cont.loss(feat, 1.0 - term)
        kl, dyn, rep = self.rssm.kl_loss(post, prior, c.dyn_scale, c.rep_scale, c.free_bits)
        loss = (dec + rl + cl + kl).mean()
        with torch.no_grad():
            rpred = self.reward.predict(feat)
        m = {"wm/loss": loss.item(), "wm/dec": dec.mean().item(), "wm/reward": rl.mean().item(),
             "wm/cont": cl.mean().item(), "wm/kl_dyn": dyn.mean().item(), "wm/kl_rep": rep.mean().item(),
             "wm/reward_mae": (rpred - rew).abs().mean().item()}
        return loss, m, post

    # ===================================================================================== imagination
    def imagine(self, start: State, horizon: int, grad=False):
        """Roll out `horizon` steps in latent space with the actor. Returns feats (H+1, N, F), actions (H+1, N, A)
        (the action at index t is taken at feats[t]; the last one is unused)."""
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            s = start
            feats, acts = [self.rssm.feat(s)], []
            for _ in range(horizon):
                d = self.actor(feats[-1].detach())
                a = d.rsample() if grad else d.sample()
                # The REINFORCE score must use the *unclipped* sample: log p of a sample clipped to +-1 pushes the
                # mean toward the bounds whatever the advantage (this collapsed the actor to tanh-saturated corners
                # in the first runs). The world model only ever saw actions in [-1, 1], so it gets the clipped one.
                acts.append(a)
                s = self.rssm.img_step(s, a.clamp(-1, 1))
                feats.append(self.rssm.feat(s))
            acts.append(torch.zeros_like(acts[-1]))
        return torch.stack(feats), torch.stack(acts)

    def lambda_returns(self, reward, cont, value):
        """R^lambda for t = 0..H-1 from rewards/continues at 1..H and values at 0..H (all (H+1, N)).
        R_t = r_{t+1} + gamma c_{t+1} ((1 - lambda) v_{t+1} + lambda R_{t+1}), R_H = v_H."""
        c = self.cfg
        disc = c.gamma * cont
        rets = [value[-1]]
        for t in reversed(range(reward.shape[0] - 1)):
            rets.append(reward[t + 1] + disc[t + 1] * ((1 - c.lam) * value[t + 1] + c.lam * rets[-1]))
        return torch.stack(list(reversed(rets))[:-1])      # (H, N)

    def update_return_scale(self, ret):
        """S = EMA(Per(R, 95) - Per(R, 5)); returns max(1, S)."""
        c = self.cfg
        lo = torch.quantile(ret.detach().flatten(), c.retnorm_low / 100)
        hi = torch.quantile(ret.detach().flatten(), c.retnorm_high / 100)
        rng = hi - lo
        if self.ret_init.item() == 0:
            self.ret_scale.copy_(rng)
            self.ret_init.fill_(1)
        else:
            self.ret_scale.mul_(c.retnorm_decay).add_((1 - c.retnorm_decay) * rng)
        return torch.clamp(self.ret_scale, min=1.0)

    # ===================================================================================== one update
    def train_step(self, batch):
        """One gradient update of world model, critic and actor. batch: dict of (B, T, ...) tensors."""
        c = self.cfg
        t0 = time.time()
        # ---- 1. world model
        wm_loss, m, post = self.world_model_loss(batch)
        self.wm_opt.zero_grad(set_to_none=True)
        wm_loss.backward()
        m["grad/wm"] = nn.utils.clip_grad_norm_(self.wm_params, c.wm_clip).item()
        self.wm_opt.step()

        # ---- 2. imagination from posterior starts
        start = post.detach().flatten()
        n = start.deter.shape[0]
        if 0 < c.imag_starts < n:
            idx = torch.randperm(n, device=start.deter.device)[:c.imag_starts]
            start = State(start.deter[idx], start.stoch[idx], start.stats[idx])
        backprop = c.actor_grad == "backprop"
        if backprop:
            for p in self.wm_params:
                p.requires_grad_(False)
        feats, acts = self.imagine(start, c.horizon, grad=backprop)
        if backprop:
            for p in self.wm_params:
                p.requires_grad_(True)
        with torch.no_grad() if not backprop else torch.enable_grad():
            rew = self.reward.predict(feats)
            cont = self.cont.prob(feats)
            first_cont = 1.0 - batch["is_terminal"].reshape(-1)
            if 0 < c.imag_starts < n:
                first_cont = first_cont[idx]
            cont = torch.cat([first_cont[None], cont[1:]], 0)
        with torch.no_grad():
            value = self.critic.predict(feats)
            weight = torch.cumprod(torch.cat([torch.ones_like(cont[:1]), c.gamma * cont[1:]], 0), 0)[:-1]
        ret = self.lambda_returns(rew, cont, value if not backprop else self.critic.predict(feats))
        scale = self.update_return_scale(ret)

        # ---- 3. actor
        dist = self.actor(feats[:-1].detach())
        ent = dist.entropy()
        if backprop:
            obj = ret / scale
        else:
            adv = ((ret - value[:-1]) / scale).detach()
            obj = dist.log_prob(acts[:-1].detach()) * adv
        actor_loss = -(weight * (obj + c.entropy * ent)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        m["grad/actor"] = nn.utils.clip_grad_norm_(self.actor.parameters(), c.ac_clip).item()
        self.actor_opt.step()

        # ---- 4. critic
        tgt = ret.detach()
        f = feats[:-1].detach()
        with torch.no_grad():
            slow = self.slow_critic.predict(f)
        critic_loss = (weight * (self.critic.loss(f, tgt) + c.slow_reg * self.critic.loss(f, slow))).mean()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        m["grad/critic"] = nn.utils.clip_grad_norm_(self.critic.parameters(), c.ac_clip).item()
        self.critic_opt.step()
        with torch.no_grad():
            for ps, pc in zip(self.slow_critic.parameters(), self.critic.parameters()):
                ps.mul_(1 - c.slow_mix).add_(c.slow_mix * pc)

        self.updates += 1
        m.update({"actor/loss": actor_loss.item(), "actor/entropy": ent.mean().item(),
                  "actor/mean_abs": dist.mean.detach().abs().mean().item(), "actor/std": dist.std.detach().mean().item(),
                  "actor/adv_abs": (adv.abs().mean().item() if not backprop else 0.0),
                  "critic/loss": critic_loss.item(), "ret/mean": ret.mean().item(),
                  "ret/scale": float(self.ret_scale.item()), "value/mean": value.mean().item(),
                  "imag/reward_mean": rew[1:].mean().item(), "time/update_s": time.time() - t0})
        return m

    # ===================================================================================== save / load
    def save(self, path, extra=None):
        torch.save({"cfg": self.cfg.to_dict(), "state": self.state_dict(), "updates": self.updates,
                    "opt": {"wm": self.wm_opt.state_dict(), "actor": self.actor_opt.state_dict(),
                            "critic": self.critic_opt.state_dict()}, **(extra or {})}, path)

    @classmethod
    def load(cls, path, map_location="cpu", with_opt=False):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        agent = cls(AgentConfig(**ck["cfg"]))
        agent.load_state_dict(ck["state"])
        agent.updates = ck.get("updates", 0)
        if with_opt and "opt" in ck:
            agent.wm_opt.load_state_dict(ck["opt"]["wm"])
            agent.actor_opt.load_state_dict(ck["opt"]["actor"])
            agent.critic_opt.load_state_dict(ck["opt"]["critic"])
        return agent, ck
