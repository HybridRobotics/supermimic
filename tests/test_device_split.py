"""Split sim/learner devices (added by Hongyi Hao, 2026, for the Apple Silicon port).

The ``meta`` device stands in for "a device other than the sim's" so these run
anywhere; the ``mps`` variants run only on Apple Silicon.
"""

from __future__ import annotations

import pytest
import torch

from supermimic.device_bridge import on_device, same_device
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.sim_context import SimContext, SimContextSpec
from tests.conftest import make_actor_specs, make_mock_command_env

needs_mps = pytest.mark.skipif(
  not torch.backends.mps.is_available(), reason="needs Apple Silicon (MPS)"
)


class _FK:
  def __init__(self) -> None:
    self.consts = torch.randn(3, 2, 18)
    self.col = torch.tensor([[0, 1], [1, 2], [2, 3]])
    self.joint_names = ["a", "b"]


class _Motion:
  """The parts of mjlab's ``MotionLoader`` the learners read."""

  def __init__(self) -> None:
    self.root_pos_w = torch.randn(10, 3)
    self.motion_ends = torch.tensor([10])
    self.fk = _FK()
    self.fps = 50.0
    self.time_step_total = 10


class _ConstSpec(SimContextSpec):
  name = "const"
  dim = 2

  def bind(self, env):
    return [(0.0, 2.0)] * 2

  def read(self, env):
    return torch.tensor([[1.5, 0.5], [2.0, 0.0]])  # always on the sim's cpu


@pytest.mark.parametrize(
  ("a", "b", "same"),
  [
    ("cpu", "cpu", True),
    ("cuda", "cuda:0", True),
    ("cuda:0", "cuda:1", False),
    ("mps", "mps:0", True),
    ("cpu", "mps", False),
  ],
)
def test_same_device(a, b, same):
  assert same_device(a, b) is same


def test_on_device_is_identity_on_the_same_device():
  motion = _Motion()
  assert on_device(motion, "cpu") is motion
  assert on_device(motion.fk, "cpu") is motion.fk


def test_on_device_moves_tensors_and_nested_fk_and_caches():
  motion = _Motion()
  view = on_device(motion, "meta")
  assert view is not motion
  assert view.root_pos_w.device.type == "meta"
  assert view.motion_ends.device.type == "meta"
  assert view.fk.consts.device.type == "meta" and view.fk.col.device.type == "meta"
  # Non-tensor attributes are shared; the original is untouched.
  assert view.fps == 50.0 and view.fk.joint_names is motion.fk.joint_names
  assert (
    motion.root_pos_w.device.type == "cpu" and motion.fk.consts.device.type == "cpu"
  )
  assert on_device(motion, "meta") is view


def test_sim_context_reads_onto_its_own_device():
  ctx = SimContext([_ConstSpec()], [(0.0, 2.0)] * 2)
  expected = ctx.read(env=None)
  assert expected.device.type == "cpu"
  assert torch.allclose(expected, torch.tensor([[0.5, -0.5], [1.0, -1.0]]))
  assert ctx.to("meta").read(env=None).device.type == "meta"


def _wm_env(device):
  env = make_mock_command_env()
  env.unwrapped.command_manager.get_term.return_value.motion = _Motion()
  wm_env = WorldModelEnv(
    dynamics=None,
    representation=None,
    env=env,
    task_specs=make_actor_specs(velocity=False),
    history_length=1,
    termination_softness=0.05,
    device=device,
  )
  return wm_env, env.unwrapped.command_manager.get_term.return_value.motion


def test_world_model_env_keeps_the_sim_motion_without_a_device():
  wm_env, motion = _wm_env(device=None)
  assert wm_env.motion is motion


def test_world_model_env_keeps_the_sim_motion_on_the_same_device():
  wm_env, motion = _wm_env(device="cpu")
  assert wm_env.motion is motion


def test_world_model_env_puts_the_motion_on_the_learner_device():
  wm_env, motion = _wm_env(device="meta")
  assert wm_env.motion.root_pos_w.device.type == "meta"
  assert wm_env.motion.fk.consts.device.type == "meta"
  assert motion.root_pos_w.device.type == "cpu"


@needs_mps
def test_mps_motion_view_matches_the_cpu_values():
  motion = _Motion()
  view = on_device(motion, "mps")
  assert view.root_pos_w.device.type == "mps"
  assert torch.equal(view.root_pos_w.cpu(), motion.root_pos_w)
  assert torch.equal(view.fk.consts.cpu(), motion.fk.consts)


@needs_mps
def test_mps_sim_context_normalizes_cpu_reads():
  ctx = SimContext([_ConstSpec()], [(0.0, 2.0)] * 2)
  expected = ctx.read(env=None)
  got = ctx.to("mps").read(env=None)
  assert got.device.type == "mps"
  assert torch.equal(got.cpu(), expected)
