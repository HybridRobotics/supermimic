"""Checkpoint logging in an offline W&B run."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import supermimic.utils.wandb_artifacts as artifacts


@pytest.mark.parametrize("offline", [True, False])
def test_only_an_online_run_contacts_wandb(monkeypatch, offline):
  """``wandb.Api()`` asks for a login on a terminal, which hung offline training."""
  fake = MagicMock()
  fake.run.offline = offline
  fake.Api.return_value.artifacts.return_value = []
  monkeypatch.setattr(artifacts, "wandb", fake)
  artifacts.log_model_artifact(["actor.pt"])
  assert fake.run.log_artifact.called
  assert fake.Api.called is not offline
