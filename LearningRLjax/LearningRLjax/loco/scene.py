"""The MuJoCo Warp scene for the RPO locomotion tasks: the vendored `rpo.xml` as LearningRLsim runs it.

Kept from the judge's plant (LearningRLsim, stock): the vendor's foot meshes as the only colliders, their solref and
friction, geom friction 1.0 (LearningRLsim's terrain override), a 5 ms step. Changed for MuJoCo Warp: Newton solver
(no PGS). Other robot geoms never touch the floor (a non-foot body reaching it ends the episode kinematically). The
vendor file has no self-collision, so the meshes in SELF_PAIRS are pair-only colliders (left vs right leg, forearm vs
trunk), matching LearningRLsim --self-collision. A touch sensor per sole gives the foot's normal force.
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
_LEG = ("thigh_pitch_link", "knee_link", "ankle_roll_link")
SELF_PAIRS = tuple((f"left_{a}", f"right_{b}") for a in _LEG for b in _LEG) + tuple(
    (f"{side}_elbow_yaw_link", trunk) for side in ("left", "right") for trunk in ("base_link", "torso_link")
)


def rpo_mjcf() -> str:
    import os

    return os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "robot_description", "vendor", "rpo_description", "mjcf", "rpo.xml"
    )


def _terrain_module():
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "LearningRLsim", "LearningRLsim", "terrain.py")
    spec = importlib.util.spec_from_file_location("_learningrlsim_terrain", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TERRAIN = _terrain_module()  # LearningRLsim's terrain.py, so the judge builds the same field


def build(
    actuator: str = "rpo",
    render: bool = False,
    self_collision: bool = True,
    terrain: str = "flat",
    terrain_seed: int = 0,
) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(rpo_mjcf())
    TERRAIN.add_terrain(spec, terrain, terrain_seed)
    o = spec.option
    o.timestep = SIM_DT
    o.solver = mujoco.mjtSolver.mjSOL_NEWTON
    o.iterations, o.ls_iterations = 50, 30
    selfcol = {b for pair in SELF_PAIRS for b in pair} if self_collision else set()
    for b in spec.bodies:
        for g in list(b.geoms):
            if b.name == "world":  # the ground plane, or the terrain that replaced it
                g.name = "floor" if g.name == "ground" else g.name
            elif b.name in FEET and g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.name = f"{b.name}_col"  # the vendor collider, unchanged
            elif b.name in selfcol and g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype:
                g.name, g.contype, g.conaffinity = f"{b.name}_col", 0, 0
            elif render and g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.contype, g.conaffinity, g.group = 0, 0, 2
            else:
                spec.delete(g)
    if not render:
        keep = set(FEET) | selfcol
        for m in list(spec.meshes):
            if m.name not in keep:
                spec.delete(m)
    for a, b in SELF_PAIRS if self_collision else ():
        spec.add_pair(geomname1=f"{a}_col", geomname2=f"{b}_col", condim=3)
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
    force = 1 << int(mujoco.mjtConDataField.mjCONDATA_FORCE)
    for a, b in SELF_PAIRS if self_collision else ():  # net contact force of the pair, 3 values each
        spec.add_sensor(
            name=f"{a}__{b}",
            type=mujoco.mjtSensor.mjSENS_CONTACT,
            objtype=mujoco.mjtObj.mjOBJ_GEOM,
            objname=f"{a}_col",
            reftype=mujoco.mjtObj.mjOBJ_GEOM,
            refname=f"{b}_col",
            intprm=[force, 3, 1],  # reduce 3 = netforce, num 1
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
