"""Task-local MDP terms for the RPO sim2real tasks.

The G1 walk's ``mdp`` namespace (upstream leaf modules, F6), then the Walk-v1 terms ported from HCRLlab.
"""

from LearningRLlab.tasks.locomotion.g1.mdp import *  # noqa: F403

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
