"""Opt-in float32 Newton-Schulz Muon (added by Hongyi Hao, 2026, Apple Silicon port).

``Fp32NsMuon`` re-implements torch's Muon update with a configurable NS dtype; it
is the parity reference for the MLX port, so it must reproduce torch exactly when
run in bfloat16, and stay close to it in float32.
"""

from __future__ import annotations

import pytest
import torch
from torch.optim._muon import (
  DEFAULT_A,
  DEFAULT_B,
  DEFAULT_C,
  _zeropower_via_newtonschulz,
)

from supermimic.learners.learner_utils import (
  Fp32NsMuon,
  build_optimizers,
  newton_schulz,
)
from supermimic.models import build_mlp

COEFFS = (DEFAULT_A, DEFAULT_B, DEFAULT_C)
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("shape", [(8, 8), (16, 8), (8, 16)])
def test_bf16_newton_schulz_is_torchs(shape):
  g = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
  ours = newton_schulz(g, COEFFS, 5, 1e-7, torch.bfloat16)
  assert torch.equal(ours, _zeropower_via_newtonschulz(g, COEFFS, 5, 1e-7))


@pytest.mark.parametrize("shape", [(64, 64), (128, 32), (32, 128)])
def test_fp32_newton_schulz_is_close_to_bf16_and_near_orthogonal(shape):
  g = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
  fp32 = newton_schulz(g, COEFFS, 5, 1e-7, torch.float32)
  bf16 = newton_schulz(g, COEFFS, 5, 1e-7, torch.bfloat16).float()
  assert fp32.dtype == torch.float32
  # bf16 keeps ~3 significant digits; five iterations compound it.
  assert torch.linalg.norm(fp32 - bf16) / torch.linalg.norm(fp32) < 0.05
  # Muon's quintic NS leaves singular values roughly in [0.5, 1.5], not exactly 1.
  s = torch.linalg.svdvals(fp32)
  assert s.min() > 0.3 and s.max() < 1.5


def _two_models(device):
  torch.manual_seed(0)
  a = build_mlp(6, (16, 16, 16), 3).to(device)
  b = build_mlp(6, (16, 16, 16), 3).to(device)
  b.load_state_dict(a.state_dict())
  return a, b


@pytest.mark.parametrize("device", DEVICES)
def test_fp32ns_muon_in_bf16_matches_torch_muon_exactly(device):
  a, b = _two_models(device)
  hidden_a = [a[3].weight, a[6].weight]
  hidden_b = [b[3].weight, b[6].weight]
  kw = {"lr": 1e-2, "adjust_lr_fn": "match_rms_adamw"}
  ref = torch.optim.Muon(hidden_a, **kw)
  ours = Fp32NsMuon(hidden_b, ns_dtype=torch.bfloat16, **kw)
  for step in range(3):
    x = torch.randn(32, 6, generator=torch.Generator().manual_seed(step)).to(device)
    for model, opt in ((a, ref), (b, ours)):
      opt.zero_grad()
      model(x).square().mean().backward()
      opt.step()
  for pa, pb in zip(hidden_a, hidden_b, strict=True):
    assert torch.equal(pa, pb)


def test_build_optimizers_keeps_torch_muon_by_default():
  _, muon = build_optimizers([build_mlp(5, (8, 8, 8), 3)], 1e-3)
  assert type(muon) is torch.optim.Muon


def test_build_optimizers_fp32_flag_swaps_in_fp32ns_muon():
  mlp = build_mlp(5, (8, 8, 8), 3)
  _, muon = build_optimizers([mlp], 1e-3, muon_ns_fp32=True)
  assert isinstance(muon, Fp32NsMuon) and muon.ns_dtype == torch.float32
  assert muon.defaults["weight_decay"] == 0.1  # torch's default, kept
  before = mlp[3].weight.detach().clone()
  muon.zero_grad()
  mlp(torch.randn(4, 5)).square().mean().backward()
  muon.step()
  assert not torch.equal(mlp[3].weight, before)
