"""RPO walk on MuJoCo Warp: LearningRL-RPO-Walk-v1 (HCRL Walk-v1, flat) and its soft variant, as N JAX envs.

Ported from LearningRLlab's `tasks/sim2real/rpo/walk_env_cfg.py` + `soft_walk_env_cfg.py` term by term (weights in
`WEIGHTS`, names as there). Not ported: friction / torso-mass randomization. Added: SELF_PAIRS collisions, leg_crossing.
Foot contact timers follow Isaac Lab's ContactSensor (1 N threshold) and tick per 5 ms substep, like the walk's
`update_period = sim.dt` sensor. Observations match the Isaac export's config.yaml layout (policy: 78 = ang vel x0.2,
gravity, command, joint pos rel, joint vel rel x0.05, last action), so LearningRLsim replays an export unchanged.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from mujoco import mjx

from . import robot, scene

wp.config.log_level = wp.LOG_WARNING
DIVERGED = 1e3
ACTION_SCALE, ACTION_CLIP = 0.25, 10.0
EPISODE_STEPS = int(round(20.0 / scene.DT))
SWING_TIME, STANCE_TIME, DOUBLE_STANCE_TIME, MIN_SWING = 0.32, 0.48, 0.08, 0.2
CONTACT_N = 1.0
SETTLE_STEPS = 10

ARM_IDS = np.asarray([i for i, n in enumerate(robot.JOINTS) if "_arm_" in n or "_elbow_" in n])
WAIST_IDS = np.asarray([robot.JOINTS.index("torso_joint")])
GAIN_IDS = np.asarray([i for i, n in enumerate(robot.JOINTS) if any(k in n for k in ("thigh", "knee", "ankle"))])
G = len(GAIN_IDS)
LEG_DEV_IDS = np.asarray([i for i, n in enumerate(robot.JOINTS) if "thigh_roll" in n or "thigh_yaw" in n])

WALK_WEIGHTS = {
    "track_lin_vel_xy": 1.0,
    "track_ang_vel_z": 1.5,
    "body_orientation": 0.5,
    "gait_phase": 1.0,
    "gait_clearance": 0.5,
    "foot_impact": -0.05,
    "foot_slip": -0.05,
    "joint_limits": -1.0,
    "action_rate": -0.01,
    "joint_deviation_arms": -0.1,
    "joint_deviation_waist": -1.0,
    "joint_deviation_legs": -0.2,
    "loading_rate": 0.0,
    "landing_velocity": 0.0,
    "gain_stiffness": -0.01,
    "touchdown_force": 0.0,
    "leg_crossing": -20.0,
    "self_contact": -2.0,
}
SOFT_WEIGHTS = {**WALK_WEIGHTS, "loading_rate": -2.0, "landing_velocity": -10.0}
TERMS = tuple(WALK_WEIGHTS)


@dataclasses.dataclass
class EnvCfg:
    num_envs: int = 4096
    actuator: str = "rpo"  # "rpo" (RPO_CFG) or "pace" (RPO_PACE_CFG)
    soft: bool = False  # SoftWalk: sin^2 clearance target, loading-rate + landing-speed terms
    clearance_height: float = 0.15
    double_stance_time: float = DOUBLE_STANCE_TIME  # gait clock's double-support window after a touchdown
    loading_cap: float = 4.0  # BW per substep
    landing_height: float = 0.05
    push_vel: float = 0.5
    push_interval: tuple = (5.0, 5.0)  # s, uniform per push
    gain_dr: float = 0.0  # Kp/Kd x U(1 - gain_dr, 1 + gain_dr) per env and joint, at startup
    gains: bool = False  # learned leg Kp/Kd (HCRL FreeGains L+G): sigmoid -> lag -> log map
    gain_range: tuple = (0.125, 2.0)  # x nominal; nominal sits at u = ln 8 / ln 16 = 0.75
    gain_alpha: float = 0.3  # first-order lag per policy step
    gain_init_std: float = 0.4
    cmd_range: float = 1.0
    standing_frac: float = 0.1
    resample_s: float = 10.0
    self_collision: bool = True  # scene.SELF_PAIRS
    terrain: str = (
        "flat"  # "boxes": HCRL Walk-v0's field; stance-relative clearance, action_rate -0.05, knees may touch
    )
    terrain_seed: int = 0
    spawn_range: float = 4.0  # m, boxes: uniform spawn x, y
    leg_gap: tuple = (0.15, 0.12)  # m, min left-right spacing of the knees, feet (heading frame); default 0.19, 0.14
    nconmax: int = 32
    naccdmax: int = 8  # mesh-mesh (SELF_PAIRS) contacts per env; sizes MJWarp's per-step EPA scratch
    njmax: int = 128
    seed: int = 0


class State(NamedTuple):
    data: mjx.Data
    obs: jax.Array
    critic: jax.Array
    a_last: jax.Array  # (N, J) raw action
    target_prev: jax.Array  # (N, J) last step's joint target (the delayed substeps hold it)
    lag: jax.Array  # (N, J) delay in substeps
    gain: jax.Array  # (N, 2, J) Kp, Kd scale (startup randomization)
    cmd: jax.Array  # (N, 3) vx, vy, wz
    cmd_left: jax.Array  # (N,) s until resample
    push_left: jax.Array
    air: jax.Array  # (N, 2) Isaac ContactSensor timers, [left, right]
    contact: jax.Array
    last_air: jax.Array
    last_contact: jax.Array
    fz_step: jax.Array  # (N, 2) last step's end foot force (foot_impact)
    fz_sub: jax.Array  # (N, 2) last substep's foot force (loading_rate)
    foot_p: jax.Array  # (N, 2, 3) last substep's foot positions
    steps: jax.Array
    ep_sums: jax.Array
    key: jax.Array
    gcmd: jax.Array  # (N, 2G) lagged gain command u in [0, 1]: [Kp of GAIN_IDS, Kd of GAIN_IDS]


class Info(NamedTuple):
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    m: dict


def quat_to_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack(
        [
            jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def base_frame(qpos, qvel):
    """(R, v_body, w_body, gravity_body) of the free joint; MuJoCo's free angular velocity is already in body frame."""
    R = quat_to_mat(qpos[:, 3:7])
    Rt = jnp.swapaxes(R, -1, -2)
    v_b = jnp.einsum("nij,nj->ni", Rt, qvel[:, :3])
    g_b = jnp.einsum("nij,j->ni", Rt, jnp.asarray([0.0, 0.0, -1.0]))
    return R, v_b, qvel[:, 3:6], g_b


class Env:
    TERMS = TERMS
    METRICS = ("lin_err", "yaw_err", "fz_max", "loading", "self_contact")

    def metric(self, m, name):
        return m[name].astype(jnp.float32).mean()

    def __init__(self, cfg: EnvCfg = EnvCfg(), weights: dict | None = None):
        self.cfg = c = cfg
        self.N = N = c.num_envs
        self.weights = dict(weights or (SOFT_WEIGHTS if c.soft else WALK_WEIGHTS))
        self.m = m = scene.build(
            c.actuator, self_collision=c.self_collision, terrain=c.terrain, terrain_seed=c.terrain_seed
        )
        self.boxes = c.terrain == "boxes"
        if self.boxes:
            self.weights["action_rate"] = -0.05  # HCRL Walk-v0; use_flat_terrain sets -0.01
        self.hmap = jnp.asarray(
            scene.TERRAIN.boxes_heights(c.terrain_seed) if self.boxes else np.zeros((1, 1)), jnp.float32
        )
        self.act = robot.actuator_params(c.actuator)
        self.limits = jnp.asarray(scene.soft_limits(m))
        self.feet = np.asarray([m.body(f).id for f in scene.FEET])
        self.torso = m.body("torso_link").id
        self.gap_bodies = np.asarray(
            [[m.body(f"{side}_{b}").id for side in ("left", "right")] for b in ("knee_link", "ankle_roll_link")]
        )
        shin = ("ankle", "knee") if c.terrain == "boxes" else ("ankle",)
        self.low_bodies = np.asarray(
            [b for b in range(2, m.nbody) if not any(k in m.body(b).name for k in shin)]
        )  # a body at the floor is a fall (Isaac: knee or above touching down; boxes: above the knee)
        self.bw = float(m.body_mass.sum() * 9.81)
        self.group = jnp.asarray(robot.GROUP_OF)
        self.mx = mjx.put_model(m, impl="warp")
        self.dx = mjx.make_data(m, impl="warp", naconmax=N * c.nconmax, naccdmax=N * c.naccdmax, njmax=c.njmax)
        self.act_dim = robot.J + (2 * G if c.gains else 0)
        self.gain_obs = 2 * G if c.gains else 0
        self.obs_dim, self.critic_dim = 78 + self.gain_obs, 78 + self.gain_obs + 3 + 4 + 4
        lo, hi = c.gain_range
        self.u0 = float(np.log(1.0 / lo) / np.log(hi / lo))
        self.raw0 = float(np.log(self.u0 / (1.0 - self.u0)))

    # ------------------------------------------------------------------ left/right mirror (PPO augmentation)
    def _joint_map(self):
        M = np.diag([1.0, -1.0, 1.0])
        names = list(robot.JOINTS)
        mate = [n.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_") for n in names]
        ax = [self.m.jnt_axis[self.m.joint(n).id] for n in names]
        perm = [names.index(x) for x in mate]
        sign = [float(np.round(-(ax[perm[i]] @ M @ ax[i]))) for i in range(len(names))]
        return perm, sign

    def _segments(self, kinds):
        jp, js = self._joint_map()
        names = [robot.JOINTS[i] for i in GAIN_IDS]
        mate = [n.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_") for n in names]
        g = [names.index(x) for x in mate]
        table = {
            "ang": ([0, 1, 2], [-1.0, 1.0, -1.0]),
            "vec": ([0, 1, 2], [1.0, -1.0, 1.0]),
            "cmd": ([0, 1, 2], [1.0, -1.0, -1.0]),
            "joints": (jp, js),
            "gains": (g + [G + i for i in g], [1.0] * 2 * G),
            "timers": ([2, 3, 0, 1], [1.0] * 4),
            "stance": ([0, 2, 1, 3], [1.0] * 4),
            "share": ([0], [-1.0]),
            "share_state": ([0, 1], [-1.0, 1.0]),
            "feet": ([1, 0], [1.0, 1.0]),
        }
        perm, sign = [], []
        for k in kinds:
            if k == "gains" and not self.cfg.gains:
                continue
            p_, s_ = table[k]
            perm += [len(perm) + i for i in p_]
            sign += s_
        return np.asarray(perm), np.asarray(sign, np.float32)

    def mirror_kinds(self):
        """(actor, critic, action) segment kinds, in observation order."""
        pol = ["ang", "vec", "cmd", "joints", "joints", "joints", "gains"]
        return pol, ["vec"] + pol + ["timers", "stance"], ["joints", "gains"]

    def mirror_fn(self):
        """Batch -> its left/right mirror, for ppo.update."""
        from .. import ppo

        (ap, as_), (cp, cs), (up, us) = (self._segments(k) for k in self.mirror_kinds())
        assert len(ap) == self.obs_dim and len(cp) == self.critic_dim and len(up) == self.act_dim, "mirror layout"
        ap, as_, cp, cs, up, us = (jnp.asarray(x) for x in (ap, as_, cp, cs, up, us))
        return lambda b: ppo.Batch(
            b.obs[:, ap] * as_, b.critic[:, cp] * cs, b.actions[:, up] * us, b.logp, b.mean[:, up] * us,
            b.values, b.returns, b.adv,
        )  # fmt: skip

    def last_action_obs(self, a_last):
        """Position raws, then (gains) the gain raws clipped to +-3, as the export's two last_action terms."""
        if not self.cfg.gains:
            return a_last
        return jnp.concatenate((a_last[:, : robot.J], jnp.clip(a_last[:, robot.J :], -3.0, 3.0)), -1)

    def ground_z(self, xy):
        """Terrain top under world xy (..., 2) (LearningRLsim terrain.ground_z); 0 on flat ground."""
        if not self.boxes:
            return jnp.zeros(xy.shape[:-1])
        T, n = scene.TERRAIN, self.hmap.shape[0]
        ij = jnp.floor((xy[..., ::-1] + T.HALF_SIZE) / T.BOX_WIDTH).astype(jnp.int32)
        inside = ((ij >= 0) & (ij < n)).all(-1)
        ij = jnp.clip(ij, 0, n - 1)
        return jnp.where(inside, self.hmap[ij[..., 0], ij[..., 1]], -T.MAX_HEIGHT)

    def leg_crossing(self, d):
        """Shortfall (m) of the knees' and feet's left-right spacing below cfg.leg_gap, in the heading frame."""
        q = d.qpos[:, 3:7]
        yaw = jnp.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        p = d.xpos[:, self.gap_bodies]  # (N, 2 kinds, 2 sides, 3)
        dx, dy = p[..., 0, 0] - p[..., 1, 0], p[..., 0, 1] - p[..., 1, 1]
        sep = -jnp.sin(yaw)[:, None] * dx + jnp.cos(yaw)[:, None] * dy
        return jnp.clip(jnp.asarray(self.cfg.leg_gap) - sep, 0.0).sum(1)

    def gain_scale(self, gcmd):
        """(N, 2, G) Kp, Kd multipliers of the nominal gains."""
        lo, hi = self.cfg.gain_range
        return (lo * (hi / lo) ** gcmd).reshape(self.N, 2, G)

    # ------------------------------------------------------------------ physics: 4 delayed-PD substeps
    def physics(self, s: State, target):
        kp, kd, eff, visc = (jnp.asarray(x) for x in (robot.KP, robot.KD, robot.EFFORT, self.act["viscous"]))
        dt = scene.SIM_DT

        def one(d, tg, tg_prev, lag, gain, fz_prev, air, cont, lair, lcont, fp):
            def sub(k, carry):
                d, fz_prev, cost, air, cont, lair, lcont, fp, fv = carry
                held = jnp.where(k < lag, tg_prev, tg)
                q, qd = d.qpos[7:], d.qvel[6:]
                tau = jnp.clip(gain[0] * kp * (held - q) - gain[1] * kd * qd, -eff, eff) - visc * qd
                d = mjx.step(self.mx, d.replace(ctrl=tau))
                fz = d.sensordata[:2]
                rise = jnp.clip((fz - fz_prev) / self.bw, 0.0, self.cfg.loading_cap)
                on = fz > CONTACT_N
                first_c, first_d = (air > 0) & on, (cont > 0) & ~on
                self_f = d.sensordata[2:].reshape(-1, 3)  # scene.SELF_PAIRS net contact forces
                touching = jnp.sum(jnp.any(self_f != 0.0, -1)) / scene.DECIMATION
                # [loading rate, force on each contact's first substep (BW), self-contact pairs (substep mean)]
                first = jnp.sum(jnp.where(first_c, fz / self.bw, 0.0))
                cost = cost + jnp.stack((jnp.sum(rise**2), first, touching))
                lair = jnp.where(first_c, air + dt, lair)
                lcont = jnp.where(first_d, cont + dt, lcont)
                air = jnp.where(on, 0.0, air + dt)
                cont = jnp.where(on, cont + dt, 0.0)
                p = d.xpos[self.feet]
                return d, fz, cost, air, cont, lair, lcont, p, (p - fp) / dt

            init = (d, fz_prev, jnp.zeros(3, jnp.float32), air, cont, lair, lcont, fp, jnp.zeros_like(fp))
            return jax.lax.fori_loop(0, scene.DECIMATION, sub, init)

        return jax.vmap(one)(
            s.data,
            target,
            s.target_prev,
            s.lag,
            s.gain,
            s.fz_sub,
            s.air,
            s.contact,
            s.last_air,
            s.last_contact,
            s.foot_p,
        )

    # ------------------------------------------------------------------ commands, resets
    def _sample_cmd(self, key, n):
        k1, k2 = jax.random.split(key)
        cmd = jax.random.uniform(k1, (n, 3), minval=-self.cfg.cmd_range, maxval=self.cfg.cmd_range)
        stand = jax.random.uniform(k2, (n,)) < self.cfg.standing_frac
        return jnp.where(stand[:, None], 0.0, cmd)

    def _reset(self, s: State, done, key):
        N = self.N
        k_yaw, k_lag, k_cmd, k_push, k_xy = jax.random.split(key, 5)
        yaw = jax.random.uniform(k_yaw, (N,), minval=-math.pi, maxval=math.pi)
        quat = jnp.stack((jnp.cos(yaw / 2), jnp.zeros(N), jnp.zeros(N), jnp.sin(yaw / 2)), -1)
        xy = jax.random.uniform(k_xy, (N, 2), minval=-1.0, maxval=1.0) * self.cfg.spawn_range * self.boxes
        z = robot.NOMINAL_HEIGHT + 0.05 + scene.TERRAIN.MAX_HEIGHT * self.boxes
        base = jnp.concatenate((xy, jnp.full((N, 1), z), quat), -1)
        qpos = jnp.concatenate((base, jnp.broadcast_to(jnp.asarray(robot.DEFAULT_Q), (N, robot.J))), -1)
        on, d = done[:, None], s.data
        d = d.replace(
            qpos=jnp.where(on, qpos, d.qpos),
            qvel=jnp.where(on, 0.0, d.qvel),
            qacc_warmstart=jnp.where(on, 0.0, d.qacc_warmstart),
            sensordata=jnp.where(on, 0.0, d.sensordata),
        )
        lag_g = jax.random.randint(k_lag, (N, len(robot.GROUPS)), self.act["min_delay"], self.act["max_delay"] + 1)
        lag = lag_g[:, self.group]
        z2 = jnp.zeros((N, 2))
        w = lambda new, old: jnp.where(on if old.ndim == 2 else done, new, old)  # noqa: E731
        return s._replace(
            data=d,
            a_last=jnp.where(on, jnp.zeros_like(s.a_last).at[:, robot.J :].set(self.raw0), s.a_last),
            gcmd=jnp.where(on, self.u0, s.gcmd),
            target_prev=jnp.where(on, jnp.asarray(robot.DEFAULT_Q), s.target_prev),
            lag=jnp.where(on, lag, s.lag),
            push_left=jnp.where(done, self._push_interval(k_push), s.push_left),
            air=w(z2, s.air),
            contact=w(z2, s.contact),
            last_air=w(z2, s.last_air),
            last_contact=w(z2, s.last_contact),
            fz_step=w(z2, s.fz_step),
            fz_sub=w(z2, s.fz_sub),
            foot_p=jnp.where(done[:, None, None], s.foot_p.at[..., 2].set(0.1), s.foot_p),
            steps=jnp.where(done, 0, s.steps),
            ep_sums=jnp.where(on, 0.0, s.ep_sums),
        )._replace(**self._reset_cmd(s, done, k_cmd))

    def _reset_cmd(self, s: State, done, key) -> dict:
        return dict(
            cmd=jnp.where(done[:, None], self._sample_cmd(key, self.N), s.cmd),
            cmd_left=jnp.where(done, self.cfg.resample_s, s.cmd_left),
        )

    def _push_interval(self, key):
        return jax.random.uniform(key, (self.N,), minval=self.cfg.push_interval[0], maxval=self.cfg.push_interval[1])

    def init(self, key) -> State:
        N, J = self.N, robot.J
        k_reset, key = jax.random.split(key)
        data = jax.vmap(lambda q: self.dx.replace(qpos=q))(jnp.zeros((N, self.m.nq), jnp.float32))
        z = lambda *shape: jnp.zeros((N, *shape))  # noqa: E731
        s = State(
            data, z(self.obs_dim), z(self.critic_dim), z(self.act_dim), z(J), jnp.zeros((N, J), jnp.int32),
            self._gains(key), z(3), z(), z(), z(2), z(2), z(2), z(2), z(2), z(2), z(2, 3), jnp.zeros((N,), jnp.int32),
            z(len(self.TERMS)), key, z(2 * G),
        )  # fmt: skip
        s = self._reset(s, jnp.ones((N,), bool), k_reset)
        return self._observe(s, key)

    def _gains(self, key):
        r = self.cfg.gain_dr
        return jax.random.uniform(key, (self.N, 2, robot.J), minval=1.0 - r, maxval=1.0 + r)

    # ------------------------------------------------------------------ observations
    def _observe(self, s: State, key):
        qp, qv = s.data.qpos, s.data.qvel
        _, v_b, w_b, g_b = base_frame(qp, qv)
        jp = qp[:, 7:] - jnp.asarray(robot.DEFAULT_Q)
        jv = qv[:, 6:]
        ks = jax.random.split(key, 4)
        u = lambda k, x, a: x + jax.random.uniform(k, x.shape, minval=-a, maxval=a)  # noqa: E731
        actor = jnp.concatenate(
            (
                u(ks[0], w_b, 0.2) * 0.2,
                u(ks[1], g_b, 0.05),
                s.cmd,
                u(ks[2], jp, 0.01),
                u(ks[3], jv, 1.5) * 0.05,
                self.last_action_obs(s.a_last),
            ),
            -1,
        )
        stance = jax.nn.one_hot((s.contact[:, 0] > 0) + 2 * (s.contact[:, 1] > 0), 4)
        timers = jnp.stack((s.air, s.contact), -1).reshape(self.N, 4)  # [L air, L contact, R air, R contact]
        critic = jnp.concatenate(
            (v_b, w_b * 0.2, g_b, s.cmd, jp, jv * 0.05, self.last_action_obs(s.a_last), timers, stance), -1
        )
        return s._replace(obs=actor, critic=critic)

    # ------------------------------------------------------------------ rewards
    def _double_stance(self, cont, lair):
        newest = jnp.argmin(cont, axis=1)
        landed = jnp.take_along_axis(lair, newest[:, None], 1)[:, 0]
        return (cont.min(1) <= self.cfg.double_stance_time) & (landed >= MIN_SWING)

    def reward_terms(self, s: State, d, a, out, loading_cost):
        c = self.cfg
        _, _, _, air, cont, lair, lcont, foot_p, foot_v = out
        R, v_b, w_b, g_b = base_frame(d.qpos, d.qvel)
        yaw = jnp.arctan2(R[:, 1, 0], R[:, 0, 0])
        cy, sy = jnp.cos(yaw), jnp.sin(yaw)
        v_w = d.qvel[:, :3]
        v_yaw = jnp.stack((cy * v_w[:, 0] + sy * v_w[:, 1], -sy * v_w[:, 0] + cy * v_w[:, 1]), -1)
        w_z = jnp.einsum("nij,nj->ni", R, w_b)[:, 2]
        moving = jnp.linalg.norm(s.cmd, axis=1) > 0.1
        Rt = d.xmat[:, self.torso].reshape(-1, 3, 3)
        g_torso = jnp.einsum("nji,j->ni", Rt, jnp.asarray([0.0, 0.0, -1.0]))
        in_c = cont > 0
        n_down = in_c.sum(1)
        # gait_contact_clock
        swing_air = (air * ~in_c).sum(1)
        overrun = jnp.clip(swing_air - SWING_TIME, 0.0) / (0.25 * SWING_TIME)
        stance_down = (cont * in_c).sum(1)
        single = jnp.exp(-(overrun**2)) * (stance_down >= self.cfg.double_stance_time)
        double = self._double_stance(cont, lair).astype(jnp.float32)
        alternation = jnp.where(n_down == 1, single, jnp.where(n_down == 2, double, 0.0))
        timing = 0.5 * (
            jnp.exp(-((lair - SWING_TIME) ** 2) / 0.15**2) + jnp.exp(-((lcont - STANCE_TIME) ** 2) / 0.15**2)
        )
        gait = jnp.where(moving, 0.5 * (alternation + timing.mean(1)), (n_down == 2).astype(jnp.float32))
        # gait_clearance
        progress = jnp.clip(air / SWING_TIME, max=1.0)
        shape = jnp.sin(math.pi * progress)
        target = c.clearance_height * (shape**2 if c.soft else shape) * moving[:, None]
        foot_z = foot_p[..., 2] - scene.FOOT_OFFSET
        if self.boxes:  # HCRL stance_relative: from the lowest grounded foot (ankle origin), standing pays 1
            low = jnp.min(jnp.where(in_c, foot_p[..., 2], jnp.inf), 1)
            low = jnp.where(jnp.isinf(low), foot_p[..., 2].min(1), low)
            kernel = jnp.exp(-((foot_p[..., 2] - low[:, None] - target) ** 2) / 0.1**2)
        else:
            kernel = jnp.exp(-((foot_z - target) ** 2) / 0.1**2)
        airborne = (~in_c).astype(jnp.float32)
        swing = (kernel * airborne).sum(1) / jnp.clip(airborne.sum(1), 1.0)
        swing = jnp.where(airborne.sum(1) == 0, double, swing)
        clearance = jnp.where(moving, swing, 1.0 if self.boxes else kernel.mean(1))
        # contact forces
        fz = d.sensordata[:, :2]
        settled = s.steps + 1 >= SETTLE_STEPS
        impact = (jnp.clip(fz - s.fz_step, 0.0) * (fz > CONTACT_N)).sum(1) / self.bw * settled
        slip = ((1.0 - jnp.exp(-(foot_v[..., :2] ** 2).sum(-1) / 0.1**2)) * in_c).sum(1) * settled
        v_down = jnp.clip(-foot_v[..., 2], 0.0)
        above = foot_z - self.ground_z(foot_p[..., :2])
        landing = (v_down**2 * (above < c.landing_height) * ~in_c).sum(1) * settled
        q = d.qpos[:, 7:]
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        over = jnp.clip(lo - q, 0.0) + jnp.clip(q - hi, 0.0)
        dev = jnp.abs(q - jnp.asarray(robot.DEFAULT_Q))
        return {
            "track_lin_vel_xy": jnp.exp(-((s.cmd[:, :2] - v_yaw) ** 2).sum(1) / 0.25),
            "track_ang_vel_z": jnp.exp(-((s.cmd[:, 2] - w_z) ** 2) / 0.25),
            "body_orientation": jnp.exp(-(g_torso[:, :2] ** 2).sum(1) / 0.15**2),
            "gait_phase": gait,
            "gait_clearance": clearance,
            "foot_impact": impact,
            "foot_slip": slip,
            "joint_limits": (over / (hi - lo)).sum(1),
            "action_rate": ((a[:, : robot.J] - s.a_last[:, : robot.J]) ** 2).sum(1),
            "joint_deviation_arms": dev[:, ARM_IDS].sum(1),
            "joint_deviation_waist": dev[:, WAIST_IDS].sum(1),
            "joint_deviation_legs": dev[:, LEG_DEV_IDS].sum(1),
            "loading_rate": loading_cost[:, 0] * settled,
            "touchdown_force": loading_cost[:, 1] * settled,
            "leg_crossing": self.leg_crossing(d),
            "self_contact": loading_cost[:, 2],
            "landing_velocity": landing,
            "gain_stiffness": self.gain_scale(s.gcmd)[:, 0].mean(1) / self.cfg.gain_range[1] * self.cfg.gains,
        }, dict(v_yaw=v_yaw, w_z=w_z, g_b=g_b, fz=fz, foot_v=foot_v)

    def _update_cmd(self, s: State, key) -> dict:
        cmd_left = s.cmd_left - scene.DT
        resample = cmd_left <= 0
        return dict(
            cmd=jnp.where(resample[:, None], self._sample_cmd(key, self.N), s.cmd),
            cmd_left=jnp.where(resample, self.cfg.resample_s, cmd_left),
        )

    def _metrics(self, s: State, x: dict, cost) -> dict:
        return dict(
            lin_err=jnp.linalg.norm(s.cmd[:, :2] - x["v_yaw"], axis=-1),
            yaw_err=jnp.abs(s.cmd[:, 2] - x["w_z"]),
            fz_max=x["fz"].max(-1) / self.bw,
            loading=cost[:, 0],
            self_contact=cost[:, 2],
        )

    # ------------------------------------------------------------------ one policy step
    def step(self, s: State, action) -> tuple[State, Info]:
        c = self.cfg
        key, k_reset, k_obs, k_cmd, k_push = jax.random.split(s.key, 5)
        a = action.astype(jnp.float32)
        target = jnp.asarray(robot.DEFAULT_Q) + ACTION_SCALE * jnp.clip(a[:, : robot.J], -ACTION_CLIP, ACTION_CLIP)
        gcmd, gain = s.gcmd, s.gain
        if c.gains:
            gcmd = c.gain_alpha * jax.nn.sigmoid(a[:, robot.J :]) + (1.0 - c.gain_alpha) * s.gcmd
            gain = gain.at[:, :, GAIN_IDS].multiply(self.gain_scale(gcmd))
        out = self.physics(s._replace(gain=gain), target)
        d, fz_sub, cost, air, cont, lair, lcont, foot_p, foot_v = out
        steps = s.steps + 1
        terms, x = self.reward_terms(s._replace(gcmd=gcmd), d, a, out, cost)
        tilt = jnp.arccos(jnp.clip(-x["g_b"][:, 2], -1.0, 1.0))
        diverged = ~(jnp.isfinite(d.qpos).all(-1) & jnp.isfinite(d.qvel).all(-1)) | (jnp.abs(d.qvel) > DIVERGED).any(-1)
        fallen = (d.xpos[:, self.low_bodies, 2] < 0.1).any(-1) | (d.qpos[:, 2] < 0.35)
        terminated = fallen | (tilt > 0.8) | diverged
        truncated = (steps >= EPISODE_STEPS) & ~terminated
        parts = jnp.stack([self.weights[k] * terms[k] for k in self.TERMS], -1) * scene.DT
        parts = jnp.where(diverged[:, None], 0.0, parts)
        reward = parts.sum(-1)
        done = terminated | truncated
        # command update and pushes (interval events)
        cmd_upd = self._update_cmd(s, k_cmd)
        push_left = s.push_left - scene.DT
        push = push_left <= 0
        kick = jax.random.uniform(k_push, (self.N, 2), minval=-c.push_vel, maxval=c.push_vel)
        d = d.replace(qvel=d.qvel.at[:, :2].add(jnp.where(push[:, None], kick, 0.0)))
        push_left = jnp.where(push, self._push_interval(k_cmd), push_left)
        m = dict(**self._metrics(s, x, cost), steps=steps, ep_sums=s.ep_sums + parts, diverged=diverged)
        s1 = s._replace(**cmd_upd)._replace(
            data=d, a_last=a, gcmd=gcmd, target_prev=target, push_left=push_left, air=air,
            contact=cont, last_air=lair, last_contact=lcont, fz_step=x["fz"], fz_sub=fz_sub, foot_p=foot_p,
            steps=steps, ep_sums=s.ep_sums + parts, key=key,
        )  # fmt: skip
        s1 = self._reset(s1, done, k_reset)
        s1 = self._observe(s1, k_obs)
        return s1, Info(reward, terminated, truncated, m)
