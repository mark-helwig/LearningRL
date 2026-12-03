"""The weight-share command term. Loaded only through ``WeightShareCommandCfg.class_type``, after Kit (F9)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm

from .sls_commands_cfg import share_targets

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .sls_commands_cfg import WeightShareCommandCfg


class WeightShareCommand(CommandTerm):
    """Holds ``s``, ramping it at a sampled rate toward a sampled target; each segment is one ramp plus one hold."""

    cfg: WeightShareCommandCfg
    # the mirror swaps the stance leg
    mirror_map = ([0], [-1.0])

    def __init__(self, cfg: WeightShareCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.share = torch.zeros(self.num_envs, 1, device=self.device)
        self.target = torch.zeros(self.num_envs, device=self.device)
        self.rate = torch.zeros(self.num_envs, device=self.device)
        self._anchors = torch.tensor(cfg.anchors, device=self.device)

    def __str__(self) -> str:
        return f"WeightShareCommand:\n\tCommand dimension: 1\n\tAnchors: {self.cfg.anchors}"

    @property
    def command(self) -> torch.Tensor:
        return self.share

    def targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        return share_targets(self.share, self.cfg.lift_start, self.cfg.lift_height)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        # every episode starts with a two-footed hold at s = 0 while the spawn drop settles
        self.share[ids] = 0.0
        self.target[ids] = 0.0
        self.rate[ids] = 0.0
        self.time_left[ids] = self.time_left[ids].uniform_(*self.cfg.initial_hold_range)
        return extras

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        n = len(env_ids)
        anchor = self._anchors[torch.randint(len(self._anchors), (n,), device=self.device)]
        uniform = torch.empty(n, device=self.device).uniform_(-1.0, 1.0)
        target = torch.where(torch.rand(n, device=self.device) < self.cfg.uniform_prob, uniform, anchor)
        distance = (target - self.share[env_ids, 0]).abs()
        ramp = distance * torch.empty(n, device=self.device).uniform_(*self.cfg.ramp_time_per_unit)
        hold = torch.empty(n, device=self.device).uniform_(*self.cfg.hold_time_range)
        self.target[env_ids] = target
        self.rate[env_ids] = distance / ramp.clamp(min=1e-6)
        self.time_left[env_ids] = ramp + hold

    def _update_command(self):
        step = self.rate * self._env.step_dt
        self.share[:, 0] += torch.clamp(self.target - self.share[:, 0], -step, step)
