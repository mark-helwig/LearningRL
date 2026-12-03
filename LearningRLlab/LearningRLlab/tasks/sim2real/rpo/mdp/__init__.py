"""Task-local MDP terms for the RPO sim2real tasks (``sls_commands`` is reached via ``class_type`` only, F9).

The G1 walk's ``mdp`` namespace (upstream leaf modules, F6), then the Walk-v1 terms ported from HCRLlab.
"""

from LearningRLlab.tasks.locomotion.g1.mdp import *  # noqa: F403

from .sls_commands_cfg import WeightShareCommandCfg, share_targets
from .sls_observations import body_height_w, contact_normal_force, share_command_state
from .sls_rewards import (
    base_lin_vel_xy_exp,
    com_over_support_exp,
    feet_speed_l2,
    foot_height_exp,
    free_foot_contact,
    free_leg_vel_gated,
    joint_vel_gated,
    load_share_exp,
    support_contact_missing,
)
from .soft_rewards import EagerContactLoadingRate, foot_landing_velocity
from .walk_observations import feet_air_contact_time, illegal_external_contact, stance_type
from .walk_rewards import (
    body_orientation_exp,
    foot_impact_force,
    foot_slip_exp,
    gait_clearance,
    gait_contact_clock,
    joint_pos_limits_normalized,
    self_collision_fraction,
)
