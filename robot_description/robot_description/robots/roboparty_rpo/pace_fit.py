"""PACE-identified DM-J10010L parameters, applied by `RPO_PACE_CFG` to every joint on that motor.

Isaac-Lab-free, like `joint_groups.py`. Rewritten by
`LearningRLlab/scripts/pace/export_fit.py` from a thigh-bench fit; edit by hand only to revert.
While `FITTED` is False the values are `RPO_CFG`'s thigh model (gains, armature 0.01, 0-2 delay).
"""

from __future__ import annotations

FITTED: bool = True
# result.pt the values came from
SOURCE: str | None = "logs/pace/rpo_thigh_bench/2026-12-02_01-17-33_handoff-2026-12-01/result.pt"

JOINT_EXPR: tuple[str, ...] = (
    ".*_thigh_yaw_joint",
    ".*_thigh_roll_joint",
    ".*_thigh_pitch_joint",
    ".*_knee_joint",
    "torso_joint",
)

ARMATURE: float = 0.0917251  # kg*m^2, reflected rotor inertia
FRICTION: float = 0.687975  # N*m, Coulomb (Newton frictionloss)
VISCOUS_DAMPING: float = 1.36246e-06  # N*m*s/rad, applied in PaceDelayedPDActuator
DELAY: int = 0  # physics steps; training samples [DELAY-1, DELAY+1] widened to RPO_CFG's 0-2
