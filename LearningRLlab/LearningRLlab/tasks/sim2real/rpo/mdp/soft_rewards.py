"""Gentle ground-interaction terms for LearningRL-RPO-SoftWalk-v0.

``contact_loading_rate``/``EagerContactLoadingRate`` are HCRLlab's (``mh/task_rewards`` c45ba0d, test C), used as a
raw penalty: an exp kernel on the same cost was exploited into louder landings (HCRL 2026-11-18).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def contact_loading_rate(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    budget: float = 0.0,
    cap: float = 2.0,
    settle_steps: int = 10,
) -> torch.Tensor:
    """Sum over feet and substeps of ``min([dFz/BW - budget]_+, cap)^2``: rises only, squared so an even ramp is
    cheapest. Needs a sensor with ``history_length = decimation + 1`` that updates every substep."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    fz = sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, 2]  # (N, H, feet), [:, 0] newest
    body_weight = asset.data.body_mass.torch.sum(dim=-1) * -env.sim.cfg.gravity[2]
    rise = (fz[:, :-1] - fz[:, 1:]) / body_weight[:, None, None]
    cost = torch.clamp(rise - budget, min=0.0, max=cap).square().sum(dim=(1, 2))
    return cost * (env.episode_length_buf >= settle_steps)


class EagerContactLoadingRate(ManagerTermBase):
    """``contact_loading_rate`` on a sensor of its own that recomputes every substep (the scene stays lazy)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        base_update = type(sensor).update
        sensor.update = lambda dt, force_recompute=False: base_update(sensor, dt, True)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        budget: float = 0.0,
        cap: float = 2.0,
        settle_steps: int = 10,
    ) -> torch.Tensor:
        return contact_loading_rate(env, sensor_cfg, budget=budget, cap=cap, settle_steps=settle_steps)


def foot_landing_velocity(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    height: float = 0.05,
    foot_offset: float = 0.045,
) -> torch.Tensor:
    """Squared downward speed of each airborne foot whose sole is below ``height`` (m), summed over feet."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    sole_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - foot_offset
    v_down = torch.clamp(-asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, 2], min=0.0)
    airborne = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids] > 0
    return torch.sum(v_down.square() * (sole_z < height) * airborne, dim=1)
