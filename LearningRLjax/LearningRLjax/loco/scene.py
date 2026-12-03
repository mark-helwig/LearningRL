"""The MuJoCo Warp scene for the RPO locomotion tasks: the vendored `rpo.xml` as LearningRLsim runs it.

Kept from the judge's plant (LearningRLsim, stock): the vendor's foot meshes as the only colliders, their solref and
friction, geom friction 1.0 (LearningRLsim's terrain override), a 5 ms step. Changed for MuJoCo Warp: Newton solver
(no PGS). Every other robot geom is removed: a non-foot body reaching the floor ends the episode kinematically
(`env.py`), so it never has to be simulated. A touch sensor per sole gives the foot's normal force.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import robot

SIM_DT, DECIMATION = 0.005, 4
DT = SIM_DT * DECIMATION
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_OFFSET = 0.045  # ankle_roll origin above the flat sole
SOLE_CENTER, SOLE_HALF = (0.025, 0.0, -FOOT_OFFSET), (0.085, 0.05, 0.03)
FRICTION = 1.0


def rpo_mjcf() -> str:
    import os

    return os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "robot_description", "vendor", "rpo_description", "mjcf", "rpo.xml"
    )


def build(actuator: str = "rpo", render: bool = False) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(rpo_mjcf())
    o = spec.option
    o.timestep = SIM_DT
    o.solver = mujoco.mjtSolver.mjSOL_NEWTON
    o.iterations, o.ls_iterations = 50, 30
    for b in spec.bodies:
        for g in list(b.geoms):
            if g.name == "ground":
                g.name = "floor"
            elif b.name in FEET and g.type == mujoco.mjtGeom.mjGEOM_MESH:
                pass  # the vendor collider, unchanged
            elif render and g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.contype, g.conaffinity, g.group = 0, 0, 2
            else:
                spec.delete(g)
    if not render:
        keep = {f for f in FEET}
        for m in list(spec.meshes):
            if m.name not in keep:
                spec.delete(m)
    for s in list(spec.sensors):
        spec.delete(s)
    for foot in FEET:
        spec.body(foot).add_site(
            name=f"{foot}_sole", type=mujoco.mjtGeom.mjGEOM_BOX, pos=SOLE_CENTER, size=SOLE_HALF, rgba=[0, 0, 0, 0]
        )
        spec.add_sensor(
            name=f"{foot}_touch",
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"{foot}_sole",
        )
    act = robot.actuator_params(actuator)
    for i, name in enumerate(robot.JOINTS):
        j = spec.joint(name)
        j.armature = float(act["armature"][i])
        j.frictionloss = float(act["friction"][i])
        spec.actuator(name).ctrlrange = [-float(robot.EFFORT[i]), float(robot.EFFORT[i])]
    m = spec.compile()
    m.geom_friction[:, 0] = FRICTION
    joints = tuple(m.joint(j).name for j in range(1, m.njnt))
    assert joints == robot.JOINTS, f"joint order {joints} != robot.JOINTS"
    return m


def soft_limits(m: mujoco.MjModel, factor: float = 0.9) -> np.ndarray:
    r = m.jnt_range[1:].astype(np.float32)
    mid, half = r.mean(-1), (r[:, 1] - r[:, 0]) / 2 * factor
    return np.stack((mid - half, mid + half), -1)
