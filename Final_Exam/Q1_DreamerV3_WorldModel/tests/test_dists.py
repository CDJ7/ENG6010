import numpy as np
import torch

from dreamer.dists import (BoundedNormal, OneHotST, TwoHot, kl_categorical, make_bins, symexp, symlog,
                           twohot_decode, twohot_encode, unimix_probs)


def test_symlog_symexp_round_trip():
    x = torch.tensor([-1e6, -1234.5, -1.0, -1e-4, 0.0, 1e-4, 0.5, 1.0, 37.0, 1e6], dtype=torch.float64)
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-9, atol=1e-12)
    assert torch.allclose(symlog(symexp(x[2:-1])), x[2:-1], rtol=1e-9)


def test_symlog_properties():
    x = torch.linspace(-50, 50, 1001, dtype=torch.float64)
    y = symlog(x)
    assert torch.allclose(symlog(-x), -y)                       # odd
    assert (y[1:] > y[:-1]).all()                               # monotone
    assert abs(float(symlog(torch.tensor(1e-6))) - 1e-6) < 1e-11  # identity near 0
    assert float(symlog(torch.tensor(1e6))) < 14                 # log growth


def test_twohot_encode_decode_exact():
    bins = make_bins().double()
    x = torch.tensor([-19.99, -3.3, -0.01, 0.0, 0.123, 5.5, 19.5], dtype=torch.float64)
    w = twohot_encode(x, bins)
    assert torch.allclose(w.sum(-1), torch.ones(len(x), dtype=torch.float64))
    assert ((w > 0).sum(-1) <= 2).all()
    assert torch.allclose(twohot_decode(w, bins), x, atol=1e-9)


def test_twohot_on_bin_and_clamp():
    bins = make_bins().double()
    w = twohot_encode(bins[[0, 100, 254]], bins)
    assert torch.allclose(w.max(-1).values, torch.ones(3, dtype=torch.float64))
    w = twohot_encode(torch.tensor([-100.0, 100.0], dtype=torch.float64), bins)
    assert torch.allclose(twohot_decode(w, bins), torch.tensor([-20.0, 20.0], dtype=torch.float64))


def test_twohot_head_loss_and_gradient_bounded():
    """The cross-entropy gradient w.r.t. logits is (p - target): bounded by 1 whatever the target's scale."""
    bins = make_bins()
    for y in (0.02, -10.0, 1e4, -1e6):
        logits = torch.zeros(1, 255, requires_grad=True)
        loss = -TwoHot(logits, bins).log_prob(torch.tensor([y]))
        loss.sum().backward()
        assert logits.grad.abs().max() <= 1.0 + 1e-6
    # an MSE on the raw target has a gradient proportional to the target
    p = torch.zeros(1, requires_grad=True)
    ((p - 1e4) ** 2).sum().backward()
    assert p.grad.abs().item() == 2e4


def test_twohot_mean_recovers_target():
    bins = make_bins()
    y = torch.tensor([3.7, -0.02, 250.0])
    logits = torch.log(twohot_encode(symlog(y), bins) + 1e-12)
    assert torch.allclose(TwoHot(logits, bins).mean(), y, rtol=1e-3, atol=1e-4)


def test_unimix_and_straight_through():
    logits = torch.tensor([[[10.0, -10.0, -10.0, -10.0]]])
    p = unimix_probs(logits, 0.01)
    assert torch.allclose(p.sum(-1), torch.ones(1, 1))
    assert p.min() >= 0.01 / 4 - 1e-7
    lg = logits.clone().requires_grad_(True)
    d = OneHotST(lg, 0.01)
    s = d.sample()
    assert torch.allclose(s.detach().sum(-1), torch.ones(1, 1))
    (s * torch.arange(4.0)).sum().backward()
    assert lg.grad is not None and lg.grad.abs().sum() > 0       # gradients pass straight through
    assert torch.isfinite(kl_categorical(d.logits, torch.log(unimix_probs(torch.zeros(1, 1, 4))))).all()


def test_gumbel_sampling_matches_probs():
    torch.manual_seed(0)
    logits = torch.log(torch.tensor([0.1, 0.2, 0.7])).expand(20000, 1, 3)
    s = OneHotST(logits, 0.0).sample().detach()
    freq = s.mean(0)[0]
    assert torch.allclose(freq, torch.tensor([0.1, 0.2, 0.7]), atol=0.015)


def test_bounded_normal_range():
    d = BoundedNormal(torch.randn(1000, 6) * 5)
    assert (d.mean.abs() <= 1).all()
    assert (d.std >= 0.1 - 1e-6).all() and (d.std <= 1.0 + 1e-6).all()


def test_imagination_keeps_unclipped_actions_for_reinforce():
    """Regression: the REINFORCE log-prob must see the raw sample (clipping it to +-1 biased the actor's mean
    toward the bounds until tanh saturated). The dynamics still get the clipped action."""
    import torch
    from dreamer.agent import Agent, AgentConfig
    from dreamer.rssm import State
    torch.manual_seed(0)
    ag = Agent(AgentConfig(units=32, deter=32, groups=4, classes=4, imag_starts=64))
    N = 256
    start = ag.rssm.initial(N) if hasattr(ag.rssm, "initial") else None
    if start is None:
        import pytest
        pytest.skip("RSSM has no initial()")
    feats, acts = ag.imagine(start, 5, grad=False)
    assert acts[:-1].abs().max() > 1.0            # raw samples kept (std ~0.9 at init)
