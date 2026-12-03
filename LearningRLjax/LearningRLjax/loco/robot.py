"""The RPO for the JAX locomotion tasks: joints, PD gains and the two actuator models (RPO_CFG and RPO_PACE_CFG).

Values come from robot_description's Isaac-free `joint_groups.py` and `pace_fit.py`, loaded by file path because the
`roboparty_rpo` package `__init__` imports Isaac Lab.

Actuator, as Isaac Lab's DelayedPDActuator: explicit PD on a joint target held 0-2 physics steps (one lag per env and
actuator group, resampled at reset), clipped at the effort limit. Armature and Coulomb friction are MuJoCo joint
parameters (`dof_armature`, `dof_frictionloss`); PACE's viscous term is subtracted after the clip, as
`PaceDelayedPDActuator` does.
"""

from __future__ import annotations

import importlib.util
import os
import re

import numpy as np

_RPO_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "robot_description", "robot_description", "robots", "roboparty_rpo"
)


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_rpo_{name}", os.path.join(_RPO_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jg = _load("joint_groups")
pace_fit = _load("pace_fit")

JOINTS = tuple(jg.RPO_JOINT_NAMES)  # Isaac's (and the MJCF's) joint order
J = len(JOINTS)


def _per_joint(table: dict[str, float], default: float | None = None) -> np.ndarray:
    out = []
    for name in JOINTS:
        hits = [v for pat, v in table.items() if re.fullmatch(pat, name)]
        if not hits and default is None:
            raise KeyError(name)
        out.append(hits[0] if hits else default)
    return np.asarray(out, np.float32)


KP = _per_joint(jg.STIFFNESS)
KD = _per_joint(jg.DAMPING)
EFFORT = _per_joint(jg.EFFORT_LIMIT)
DEFAULT_Q = np.asarray([jg.NOMINAL_JOINT_POS.get(n, 0.0) for n in JOINTS], np.float32)
NOMINAL_HEIGHT = jg.NOMINAL_HEIGHT
GROUPS = {name: i for i, name in enumerate(jg.ACTUATOR_GROUPS)}
GROUP_OF = np.asarray(
    [
        next(GROUPS[g] for g, pats in jg.ACTUATOR_GROUPS.items() if any(re.fullmatch(p, n) for p in pats))
        for n in JOINTS
    ],
    np.int32,
)
PACE_MASK = np.asarray([any(re.fullmatch(p, n) for p in pace_fit.JOINT_EXPR) for n in JOINTS])
MIN_DELAY, MAX_DELAY = jg.MIN_DELAY, jg.MAX_DELAY


def actuator_params(actuator: str) -> dict[str, np.ndarray | int]:
    """Per-joint armature, frictionloss, viscous damping and the delay window of ``"rpo"`` or ``"pace"``."""
    armature = _per_joint(jg.ARMATURE)
    friction = np.zeros(J, np.float32)
    viscous = np.zeros(J, np.float32)
    lo, hi = MIN_DELAY, MAX_DELAY
    if actuator == "pace":
        armature[PACE_MASK] = pace_fit.ARMATURE
        friction[PACE_MASK] = pace_fit.FRICTION
        viscous[PACE_MASK] = pace_fit.VISCOUS_DAMPING
        lo, hi = max(0, min(MIN_DELAY, pace_fit.DELAY - 1)), max(MAX_DELAY, pace_fit.DELAY + 1)
    elif actuator != "rpo":
        raise ValueError(f"actuator must be 'rpo' or 'pace', got {actuator!r}")
    return dict(armature=armature, friction=friction, viscous=viscous, min_delay=lo, max_delay=hi)
