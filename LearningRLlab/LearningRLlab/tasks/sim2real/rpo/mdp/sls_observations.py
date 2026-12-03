"""Critic-only observation terms for the single-leg stand."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def share_command_state(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """``[target, time left in the segment]`` of the weight-share command. Shape is (N, 2)."""
    term = env.command_manager.get_term(command_name)
    return torch.stack((term.target, term.time_left), dim=1)


def body_height_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """World z of each body. Shape is (N, bodies)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]


def contact_normal_force(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """World z of each sensed body's net contact force, in N. Shape is (N, bodies)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, 2]
