"""Single-leg stand rewards, from HCRLlab ``mh/rpo_single_leg_stand`` 7faf025. Feet are ``[left, right]``.

``*_gated`` terms scale a calmness penalty by the load-share kernel, so it only bites once the stance is held:
from scratch, the ungated penalties blocked balance learning (HCRL v4, v11), which v12 staged by curriculum."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def _body_weight(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_mass.torch.sum(dim=-1) * -env.sim.cfg.gravity[2]


def load_share_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_support: float = 0.25,
) -> torch.Tensor:
    """Exp kernel on the left foot's share of the feet's normal force vs. the command's; 0 below ``min_support`` BW."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, 2].clamp(min=0.0)
    total = fz.sum(dim=1)
    left_frac = fz[:, 0] / total.clamp(min=1e-3)
    target, _ = env.command_manager.get_term(command_name).targets()
    supported = total > min_support * _body_weight(env, asset_cfg)
    return torch.exp(-torch.square(left_frac - target) / std**2) * supported


def foot_height_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg, foot_offset: float
) -> torch.Tensor:
    """Mean over feet of an exp kernel on sole height (flat ground at z = 0) vs. the command's height targets."""
    asset: Articulation = env.scene[asset_cfg.name]
    height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - foot_offset
    _, target = env.command_manager.get_term(command_name).targets()
    return torch.exp(-torch.square(height - target) / std**2).mean(dim=1)


def support_contact_missing(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, max_height: float = 1.0e-3
) -> torch.Tensor:
    """Number of feet out of contact while their height target is below ``max_height``: hops, early lifts, chatter."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    _, target = env.command_manager.get_term(command_name).targets()
    return ((target < max_height) & ~contact).float().sum(dim=1)


def free_foot_contact(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, min_height: float = 0.01
) -> torch.Tensor:
    """Number of feet touching the ground while commanded above ``min_height``: toe taps used as a balance crutch."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    _, target = env.command_manager.get_term(command_name).targets()
    return ((target > min_height) & contact).float().sum(dim=1)


def com_over_support_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sole_offset: tuple[float, float, float],
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exp kernel on the whole-body CoM's ground projection vs. the load-weighted mix of the two sole centres.

    In statics the CoP sits under the CoM, so this asks for the commanded load split with the most balance margin.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    mass = robot.data.body_mass.torch
    com = (robot.data.body_com_pos_w.torch * mass.unsqueeze(-1)).sum(dim=1) / mass.sum(dim=1, keepdim=True)
    feet = env.scene[asset_cfg.name]
    quat = feet.data.body_quat_w.torch[:, asset_cfg.body_ids]
    offset = torch.tensor(sole_offset, device=env.device).expand_as(feet.data.body_pos_w.torch[:, asset_cfg.body_ids])
    soles = feet.data.body_pos_w.torch[:, asset_cfg.body_ids] + quat_apply(quat, offset)
    left_frac, _ = env.command_manager.get_term(command_name).targets()
    target = left_frac.unsqueeze(-1) * soles[:, 0] + (1.0 - left_frac.unsqueeze(-1)) * soles[:, 1]
    return torch.exp(-torch.sum(torch.square(com[:, :2] - target[:, :2]), dim=1) / std**2)


def _share_kernel(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, std: float) -> torch.Tensor:
    return load_share_exp(env, std, command_name, sensor_cfg)


def free_leg_vel_gated(
    env: ManagerBasedRLEnv,
    command_name: str,
    left_cfg: SceneEntityCfg,
    right_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    gate_std: float = 0.1,
) -> torch.Tensor:
    """Squared joint velocities of the leg commanded off the ground (no counter-swing), times the share kernel."""
    robot: Articulation = env.scene[left_cfg.name]
    jv = robot.data.joint_vel.torch
    _, target = env.command_manager.get_term(command_name).targets()
    left = torch.sum(torch.square(jv[:, left_cfg.joint_ids]), dim=1) * (target[:, 0] > 0)
    right = torch.sum(torch.square(jv[:, right_cfg.joint_ids]), dim=1) * (target[:, 1] > 0)
    return (left + right) * _share_kernel(env, command_name, sensor_cfg, gate_std)


def joint_vel_gated(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    gate_std: float = 0.1,
) -> torch.Tensor:
    """Squared velocities of ``asset_cfg``'s joints, times the share kernel."""
    robot: Articulation = env.scene[asset_cfg.name]
    vel = torch.sum(torch.square(robot.data.joint_vel.torch[:, asset_cfg.joint_ids]), dim=1)
    return vel * _share_kernel(env, command_name, sensor_cfg, gate_std)


def feet_speed_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared linear speed of each foot, summed over feet."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids]), dim=(1, 2))


def base_lin_vel_xy_exp(env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Exp kernel on the base's horizontal speed: stand in place."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.exp(-torch.sum(torch.square(asset.data.root_lin_vel_b.torch[:, :2]), dim=1) / std**2)
