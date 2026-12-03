"""The RPO actuator switch: ``presets=pace`` puts the DM-J10010L joints on ``RPO_PACE_CFG``'s PACE model.

The env side swaps ``scene.robot.actuators``; the agent side moves the run to ``<experiment>_pace`` so the two
actuators never share a log folder. Both are Hydra ``PresetCfg`` nodes, resolved before the env is built.
"""

from robot_description.robots.roboparty_rpo import RPO_CFG, RPO_PACE_CFG

from isaaclab.assets import ArticulationCfg

from isaaclab_tasks.utils import PresetCfg, preset


def rpo_robot_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot") -> ArticulationCfg:
    """``RPO_CFG`` whose actuators are ``RPO_PACE_CFG``'s under ``presets=pace``."""
    return RPO_CFG.replace(
        prim_path=prim_path, actuators=preset(default=RPO_CFG.actuators, pace=RPO_PACE_CFG.actuators)
    )


def rpo_experiment_name(name: str) -> PresetCfg:
    """``name``, or ``<name>_pace`` under ``presets=pace``."""
    return preset(default=name, pace=f"{name}_pace")
