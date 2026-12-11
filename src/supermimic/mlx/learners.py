"""World-model and policy learners on MLX.

Added by Hongyi Hao, 2026. Mirrors ``supermimic.learners.wm_learner`` and
``policy_learner``. Each optimizer step is one pure function, compiled once with
``mx.compile`` and evaluated (``mx.eval``) before the next. Everything random
(rollout noise, the critic's shuffle) is drawn outside and passed in.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import mlx.core as mx

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.mlx.bridge import ModelState, Params
from supermimic.mlx.models import (
  MultiEncoderAE,
  dynamics_forward,
  dynamics_proc,
  mlp,
  mlp_hidden_weight_keys,
  normalizer_update,
)
from supermimic.mlx.optim import Optimizers, OptState, clip_grad_norm, clip_grad_value
from supermimic.mlx.representation import GenCoordRepresentation
from supermimic.mlx.world_model_env import Noise, WorldModelEnv

Batch = dict[str, mx.array]
Logs = dict[str, mx.array]

CRITIC_EPOCHS, CRITIC_MINIBATCHES = 5, 4  # as ActorCriticPolicyLearner._fit_critic


def make_optimizer_step(
  loss_fn: Callable[..., tuple],
  optimizers: Optimizers,
  max_norm: float,
  clip_value: float = 0.0,
) -> Callable[..., tuple]:
  """``_optimize_step``: gradient -> norm clip -> value clip -> update, as a pure
  function ``(params, opt_state, scalars, *args) -> (params, opt_state, grad_norm,
  loss_fn outputs)``. ``loss_fn(params, *args)`` returns a tuple, loss first."""
  grad_fn = mx.value_and_grad(loss_fn)

  def step(params: Params, opt_state: OptState, scalars: Batch, *args: Any) -> tuple:
    outputs, grads = grad_fn(params, *args)
    grads, grad_norm = clip_grad_norm(grads, max_norm)
    if clip_value > 0:
      grads = clip_grad_value(grads, clip_value)
    params, opt_state = optimizers.apply(params, grads, opt_state, scalars)
    return params, opt_state, grad_norm, outputs

  return step


class WorldModelLearner:
  """Supervised multi-step training of the dynamics."""

  def __init__(
    self,
    dynamics: ModelState,
    representation: GenCoordRepresentation,
    cfg: WorldModelLearnerCfg,
  ):
    self.dynamics = dynamics
    self.representation = representation
    self.cfg = cfg
    params = dynamics.params
    muon_keys = mlp_hidden_weight_keys(params, "mlp")
    self.optimizers = Optimizers(params, params, muon_keys, cfg.lr)
    # Bryson's rule: each named channel group is weighted 1 / nominal_error^2.
    self.loss_group_weights = {
      name: 1.0 / getattr(cfg, attr) ** 2
      for name, attr in representation.loss_group_config.items()
    }
    self._step = mx.compile(make_optimizer_step(self._loss, self.optimizers, 1.0))

  def update_normalization(self, states: mx.array, actions: mx.array) -> None:
    rep = self.representation.represent(states)
    buffers = self.dynamics.buffers
    proc = dynamics_proc(buffers, actions.reshape(-1, actions.shape[-1]))
    buffers |= normalizer_update(
      buffers, "state_normalizer", rep.reshape(-1, rep.shape[-1])
    )
    buffers |= normalizer_update(buffers, "action_normalizer", proc)
    mx.eval(buffers)

  def update(self, data: Iterable[Batch]) -> Logs:
    model, opt = self.dynamics, self.optimizers
    stats = []
    for batch in data:
      inputs = {k: batch[k] for k in ("state", "action", "sim_ctx")}
      model.params, opt.state, _, (loss, group_mse) = self._step(
        model.params, opt.state, opt.next_scalars(), model.buffers, inputs
      )
      stats.append(mx.concatenate([loss[None], group_mse]))
      mx.eval(model.params, opt.state, stats[-1])
    means = mx.stack(stats).mean(0)
    names = ["state", *self.loss_group_weights]
    return {f"Loss/{name}": means[i] for i, name in enumerate(names)}

  def _loss(
    self, params: Params, buffers: Params, batch: Batch
  ) -> tuple[mx.array, mx.array]:
    """``(state_loss, per-group mse)`` of the autoregressive rollout over the
    window's actions; the last action's prediction is never scored."""
    rep, actions = self.representation, batch["action"]
    all_rep = rep.represent(batch["state"])
    all_aux = rep.extract_aux_state(batch["state"])
    sim_ctx = batch["sim_ctx"][:, 0]
    rep_state, aux = all_rep[:, 0], all_aux[:, 0]
    pred_rep, pred_aux = [], []
    for k in range(actions.shape[1] - 1):
      aux, rep_state = dynamics_forward(
        params, buffers, rep, rep_state, actions[:, k], aux, sim_ctx
      )
      pred_rep.append(rep_state)
      pred_aux.append(aux)
    pred = rep.loss_blocks(mx.stack(pred_rep, 1), mx.stack(pred_aux, 1))
    gt = rep.loss_blocks(all_rep[:, 1:], all_aux[:, 1:])

    group_mse = mx.stack([mx.square(pred[name] - gt[name]).mean() for name in pred])
    widths = mx.array([float(pred[name].shape[-1]) for name in pred])
    weights = mx.array([self.loss_group_weights[name] for name in pred])
    return (group_mse * weights * widths).sum() / widths.sum(), group_mse


def gae_returns(
  values: mx.array,
  last_value: mx.array,
  rewards: mx.array,
  dones: mx.array,
  gamma: float,
  lam: float,
) -> mx.array:
  """GAE returns ``A_t + V(s_t)`` of a time-major rollout with soft dones."""
  returns: list[mx.array] = []
  advantage: mx.array | float = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    returns.append(advantage + values[t])
    next_value = values[t]
  return mx.stack(returns[::-1])


class BpttPolicyLearner:
  """Trains the actor by backpropagation through imagined rollouts."""

  def __init__(
    self,
    actor: MultiEncoderAE,
    actor_state: ModelState,
    dynamics: ModelState,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    grad_checkpoint: bool = False,
  ):
    """``grad_checkpoint`` recomputes each imagined step in the backward pass
    instead of storing it: the same gradients in far less memory, but slower."""
    self.actor = actor
    self.actor_state = actor_state
    self.dynamics = dynamics
    self.wm_env = wm_env
    self.cfg = cfg
    self.grad_checkpoint = grad_checkpoint
    params = actor_state.params
    self.actor_optimizers = Optimizers(
      params,
      actor.active_param_keys(params, cfg.batch_size),
      actor.muon_keys(params),
      cfg.lr,
      (0.9, cfg.beta2),
    )
    self._actor_step = mx.compile(
      make_optimizer_step(
        self._actor_loss, self.actor_optimizers, 1.0, cfg.grad_clip_value
      )
    )

  def update(self, starts: Iterable[Batch]) -> Logs:
    totals: Logs = {}
    n = 0
    for start in starts:
      batch = start["state"].shape[0]
      noise = self.wm_env.draw_noise(batch, self.actor.obs_dim, self.cfg.horizon)
      for k, v in self._train_batch(start, noise).items():
        totals[k] = totals[k] + v if k in totals else v
      n += 1
    reward = totals.pop("return") / self.cfg.horizon / n
    reward = reward / self.wm_env.representation.dt
    logs = {"Policy/reward": reward}
    return logs | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: Batch, noise: list[Noise]) -> Logs:
    """Imagine one rollout from ``start`` and take one actor step on its return."""
    state, opt = self.actor_state, self.actor_optimizers
    state.params, opt.state, grad_norm, (_, ret, bc_loss, rollout) = self._actor_step(
      state.params, opt.state, opt.next_scalars(), self._frozen(), start, noise
    )
    mx.eval(state.params, opt.state, grad_norm, ret, bc_loss, rollout)
    logs = {"return": ret, "grad_norm": grad_norm}
    return logs | self._fit_critic(rollout) | {"bc_loss": bc_loss}

  def _frozen(self) -> dict[str, Params]:
    """What the actor loss reads besides the actor's parameters."""
    return {
      "actor_buffers": self.actor_state.buffers,
      "dyn_params": self.dynamics.params,
      "dyn_buffers": self.dynamics.buffers,
    }

  def _actor_loss(
    self, params: Params, frozen: dict[str, Params], start: Batch, noise: list[Noise]
  ) -> tuple[mx.array, mx.array, mx.array, Batch]:
    """``(loss, mean return, last step's mean BC loss, detached rollout)``."""
    cfg, env = self.cfg, self.wm_env
    dyn = frozen["dyn_params"], frozen["dyn_buffers"]

    def imagine(params: Params, state: dict, totals: tuple, noise_t: Noise, t: int):
      # mx.checkpoint constrains this function: it differentiates every input, and
      # gather refuses indices; and it drops gradients, without an error, if two
      # outputs are the same array (so obs is not returned: state holds its goals).
      state = state | {"motion_times": mx.stop_gradient(state["motion_times"])}
      ret, aux_loss, survival = totals
      obs = env.get_observations(state)
      actions, step_aux = self.actor(params, frozen["actor_buffers"], obs, True)
      state, _, reward, term_prob = env.step(*dyn, state, actions, noise_t)
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + step_aux
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      return state, (ret, aux_loss, survival), reward, term_prob, step_aux

    if self.grad_checkpoint:
      imagine = mx.checkpoint(imagine)
    state, obs = env.reset(start, noise[0])
    batch = start["state"].shape[0]
    totals = mx.zeros((batch,)), mx.zeros((batch,)), mx.ones((batch,))
    critic_obs, rewards, dones = [], [], []
    for t in range(cfg.horizon):
      critic_obs.append(obs["critic"])
      state, totals, reward, term_prob, step_aux = imagine(
        params, state, totals, noise[t + 1], t
      )
      obs = env.get_observations(state)
      rewards.append(reward)
      dones.append(term_prob)
    ret, aux_loss, survival = totals
    ret = ret + self._bootstrap(frozen, obs["critic"], survival, term_prob)
    loss = (-ret + aux_loss).mean()
    rollout = {
      "critic": mx.stack(critic_obs),
      "reward": mx.stack(rewards),
      "done": mx.stack(dones),
      "last_critic": obs["critic"],
    }
    rollout = {k: mx.stop_gradient(v) for k, v in rollout.items()}
    return loss, ret.mean(), step_aux.mean(), rollout

  def _bootstrap(
    self,
    frozen: dict[str, Params],
    critic_obs: mx.array,
    survival: mx.array | float,
    term_prob: mx.array,
  ) -> mx.array | float:
    del frozen, critic_obs, survival, term_prob
    return 0.0

  def _fit_critic(self, rollout: Batch) -> Logs:
    del rollout
    return {}


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """Adds a critic bootstrap and a GAE critic fit."""

  def __init__(
    self,
    actor: MultiEncoderAE,
    actor_state: ModelState,
    critic_state: ModelState,
    dynamics: ModelState,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    grad_checkpoint: bool = False,
  ):
    super().__init__(actor, actor_state, dynamics, wm_env, cfg, grad_checkpoint)
    self.critic_state = critic_state
    self._v_max = wm_env.max_step_reward / (1 - cfg.gamma)
    params = critic_state.params
    self.critic_optimizers = Optimizers(
      params, params, mlp_hidden_weight_keys(params, ""), cfg.lr
    )
    self._critic_step = mx.compile(
      make_optimizer_step(self._critic_loss, self.critic_optimizers, 1.0)
    )
    self._critic_targets = mx.compile(self._targets)

  def _frozen(self) -> dict[str, Params]:
    return super()._frozen() | {"critic_params": self.critic_state.params}

  def _bootstrap(
    self,
    frozen: dict[str, Params],
    critic_obs: mx.array,
    survival: mx.array | float,
    term_prob: mx.array,
  ) -> mx.array:
    value = mlp(frozen["critic_params"], "", critic_obs)
    value = mx.minimum(value, self._v_max).squeeze(-1)
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _targets(self, critic_params: Params, rollout: Batch) -> mx.array:
    returns = gae_returns(
      mlp(critic_params, "", rollout["critic"]),
      mlp(critic_params, "", rollout["last_critic"]),
      rollout["reward"][..., None],
      rollout["done"][..., None],
      self.cfg.gamma,
      self.cfg.lam,
    )
    return mx.minimum(returns, self._v_max).reshape(-1, 1)

  @staticmethod
  def _critic_loss(params: Params, obs: mx.array, returns: mx.array) -> tuple[mx.array]:
    return (mx.square(returns - mlp(params, "", obs)).mean(),)

  def _draw_permutation(self, n: int) -> mx.array:
    return mx.random.permutation(n)

  def _fit_critic(self, rollout: Batch) -> Logs:
    state, opt = self.critic_state, self.critic_optimizers
    returns = self._critic_targets(state.params, rollout)
    obs = rollout["critic"].reshape(returns.shape[0], -1)
    n = len(returns) // CRITIC_MINIBATCHES * CRITIC_MINIBATCHES
    perm = self._draw_permutation(n).reshape(CRITIC_MINIBATCHES, -1)
    batches = [(obs[idx], returns[idx]) for idx in perm]  # one shuffle, every epoch
    mx.eval(batches)
    losses = []
    for _ in range(CRITIC_EPOCHS):
      for batch in batches:
        state.params, opt.state, _, (loss,) = self._critic_step(
          state.params, opt.state, opt.next_scalars(), *batch
        )
        mx.eval(state.params, opt.state, loss)
        losses.append(loss)
    return {"value_function": mx.stack(losses).mean()}
