"""RPO single-leg stand on MuJoCo Warp: LearningRL-RPO-SingleLegStand-v0's MDP as N JAX envs.

The weight-share command s in [-1, 1] (|s| <= 0.8 moves the load from 50/50 onto one foot, s > 0 the left; beyond it
the other foot rises to 10 cm), ramped between sampled targets. Rewards as `sls_env_cfg.py` (HCRL v12 without its
curriculum: the free-leg/arm velocity penalties are on from the start, scaled by the load-share kernel). Not
ported: self_collision, friction / torso-mass randomization. Policy observation (76) matches the Isaac export.
`State.cmd` holds [share, target, rate]; `cmd_left` the segment's remaining time.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from . import robot, scene, walk
from .walk import State, base_frame

LIFT_START, LIFT_HEIGHT = 0.8, 0.10
ANCHORS = jnp.asarray((-1.0, -0.8, 0.0, 0.8, 1.0))
SOLE_OFFSET = jnp.asarray((0.025, 0.0, -scene.FOOT_OFFSET))
_LEG = ("thigh", "knee", "ankle")
LEG_IDS = [
    np.asarray([i for i, n in enumerate(robot.JOINTS) if n.startswith(f"{side}_") and any(k in n for k in _LEG)])
    for side in ("left", "right")
]

WEIGHTS = {
    "load_share": 2.0,
    "foot_height": 2.0,
    "single_support": 0.0,
    "support_contact": -1.0,
    "free_foot_contact": -2.0,
    "base_still": 0.5,
    "com_over_support": 1.0,
    "body_orientation": 0.5,
    "foot_impact": -1.0,
    "feet_speed": -1.0,
    "free_leg_vel": -0.5,
    "arm_vel": -0.1,
    "foot_slip": -0.5,
    "ang_vel_xy": -0.05,
    "action_rate": -0.05,
    "joint_vel": -1.0e-3,
    "joint_acc": -2.5e-7,
    "joint_torques": -1.0e-5,
    "joint_limits": -1.0,
    "joint_deviation_arms": -0.2,
    "joint_deviation_waist": -1.0,
    "joint_deviation_legs": -0.2,
    "leg_crossing": -20.0,
    "self_contact": -2.0,
}


@dataclasses.dataclass
class EnvCfg(walk.EnvCfg):
    push_vel: float = 0.05
    push_interval: tuple = (4.0, 8.0)
    gain_dr: float = 0.2
    uniform_prob: float = 0.3
    ramp_time_per_unit: tuple = (1.0, 5.0)
    hold_time_range: tuple = (1.0, 4.0)
    initial_hold_range: tuple = (0.5, 2.0)
    com_std: float = 0.02
    share_std: float = 0.1  # load_share kernel; the calmness gate keeps 0.1
    height_std: float = 0.05  # foot_height kernel


def share_targets(share):
    """(left load fraction (N,), foot height targets (N, 2) [left, right])."""
    left_frac = 0.5 + 0.5 * jnp.clip(share / LIFT_START, -1.0, 1.0)
    lift = LIFT_HEIGHT * jnp.clip((jnp.abs(share) - LIFT_START) / (1.0 - LIFT_START), 0.0, 1.0)
    heights = jnp.stack((jnp.where(share < 0, lift, 0.0), jnp.where(share > 0, lift, 0.0)), 1)
    return left_frac, heights


class Env(walk.Env):
    TERMS = tuple(WEIGHTS)
    METRICS = ("share_err", "free_h", "free_touch", "stance_lost", "free_leg_vel", "self_contact")

    def __init__(self, cfg: EnvCfg = EnvCfg(), weights: dict | None = None):
        super().__init__(cfg, weights or WEIGHTS)
        self.obs_dim, self.critic_dim = 76 + self.gain_obs, 76 + self.gain_obs + 3 + 2 + 2 + 2
        m = self.m
        self.torso_root = m.body("base_link").id

    def mirror_kinds(self):
        pol = ["ang", "vec", "share", "joints", "joints", "joints", "gains"]
        return pol, ["vec"] + pol + ["share_state", "feet", "feet"], ["joints", "gains"]

    # ------------------------------------------------------------------ the weight-share command
    def _segment(self, share, key):
        c = self.cfg
        n = self.N
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        anchor = ANCHORS[jax.random.randint(k1, (n,), 0, len(ANCHORS))]
        uniform = jax.random.uniform(k2, (n,), minval=-1.0, maxval=1.0)
        target = jnp.where(jax.random.uniform(k3, (n,)) < c.uniform_prob, uniform, anchor)
        dist = jnp.abs(target - share)
        ramp = dist * jax.random.uniform(k4, (n,), minval=c.ramp_time_per_unit[0], maxval=c.ramp_time_per_unit[1])
        hold = jax.random.uniform(k5, (n,), minval=c.hold_time_range[0], maxval=c.hold_time_range[1])
        return target, dist / jnp.clip(ramp, 1e-6), ramp + hold

    def _reset_cmd(self, s: State, done, key) -> dict:
        c = self.cfg
        hold = jax.random.uniform(key, (self.N,), minval=c.initial_hold_range[0], maxval=c.initial_hold_range[1])
        return dict(cmd=jnp.where(done[:, None], 0.0, s.cmd), cmd_left=jnp.where(done, hold, s.cmd_left))

    def _update_cmd(self, s: State, key) -> dict:
        share, target, rate = s.cmd[:, 0], s.cmd[:, 1], s.cmd[:, 2]
        step = rate * scene.DT
        share = share + jnp.clip(target - share, -step, step)
        left = s.cmd_left - scene.DT
        new = left <= 0
        t2, r2, l2 = self._segment(share, key)
        target, rate, left = jnp.where(new, t2, target), jnp.where(new, r2, rate), jnp.where(new, l2, left)
        return dict(cmd=jnp.stack((share, target, rate), 1), cmd_left=left)

    # ------------------------------------------------------------------ observations
    def _observe(self, s: State, key):
        qp, qv = s.data.qpos, s.data.qvel
        _, v_b, w_b, g_b = base_frame(qp, qv)
        jp = qp[:, 7:] - jnp.asarray(robot.DEFAULT_Q)
        jv = qv[:, 6:]
        ks = jax.random.split(key, 4)
        u = lambda k, x, a: x + jax.random.uniform(k, x.shape, minval=-a, maxval=a)  # noqa: E731
        share = s.cmd[:, :1]
        actor = jnp.concatenate(
            (u(ks[0], w_b, 0.2) * 0.2, u(ks[1], g_b, 0.05), share, u(ks[2], jp, 0.01), u(ks[3], jv, 1.5) * 0.05,
             self.last_action_obs(s.a_last)), -1,
        )  # fmt: skip
        feet_z = s.foot_p[..., 2]
        critic = jnp.concatenate(
            (v_b, w_b * 0.2, g_b, share, jp, jv * 0.05, self.last_action_obs(s.a_last),
             jnp.stack((s.cmd[:, 1], s.cmd_left), 1), s.fz_step / 330.0, feet_z), -1,
        )  # fmt: skip
        return s._replace(obs=actor, critic=critic)

    # ------------------------------------------------------------------ rewards
    def reward_terms(self, s: State, d, a, out, loading_cost):
        _, _, _, air, cont, lair, lcont, foot_p, foot_v = out
        R, v_b, w_b, g_b = base_frame(d.qpos, d.qvel)
        share = s.cmd[:, 0]
        left_frac_t, h_t = share_targets(share)
        fz = jnp.clip(d.sensordata[:, :2], 0.0)
        total = fz.sum(1)
        left_frac = fz[:, 0] / jnp.clip(total, 1e-3)
        supported = total > 0.25 * self.bw
        load_share = jnp.exp(-((left_frac - left_frac_t) ** 2) / self.cfg.share_std**2) * supported
        gate = jnp.exp(-((left_frac - left_frac_t) ** 2) / 0.1**2) * supported
        foot_z = foot_p[..., 2] - scene.FOOT_OFFSET
        in_c = cont > 0
        # whole-body CoM vs the load-weighted mix of the sole centres
        com = d.subtree_com[:, self.torso_root]
        Rf = d.xmat[:, self.feet].reshape(self.N, 2, 3, 3)
        soles = foot_p + jnp.einsum("nfij,j->nfi", Rf, SOLE_OFFSET)
        mix = left_frac_t[:, None] * soles[:, 0] + (1.0 - left_frac_t[:, None]) * soles[:, 1]
        Rt = d.xmat[:, self.torso].reshape(-1, 3, 3)
        g_torso = jnp.einsum("nji,j->ni", Rt, jnp.asarray([0.0, 0.0, -1.0]))
        settled = s.steps + 1 >= walk.SETTLE_STEPS
        impact = (jnp.clip(fz - s.fz_step, 0.0) * (fz > walk.CONTACT_N)).sum(1) / self.bw * settled
        jv = d.qvel[:, 6:]
        free_leg = (jv[:, LEG_IDS[0]] ** 2).sum(1) * (h_t[:, 0] > 0) + (jv[:, LEG_IDS[1]] ** 2).sum(1) * (h_t[:, 1] > 0)
        q = d.qpos[:, 7:]
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        over = jnp.clip(lo - q, 0.0) + jnp.clip(q - hi, 0.0)
        dev = jnp.abs(q - jnp.asarray(robot.DEFAULT_Q))
        terms = {
            "load_share": load_share,
            "foot_height": jnp.exp(-((foot_z - h_t) ** 2) / self.cfg.height_std**2).mean(1),
            "single_support": (((h_t > 0.01) & ~in_c).any(1) & ((h_t < 1e-3) & in_c).any(1)).astype(jnp.float32),
            "support_contact": ((h_t < 1e-3) & ~in_c).sum(1).astype(jnp.float32),
            "free_foot_contact": ((h_t > 0.01) & in_c).sum(1).astype(jnp.float32),
            "base_still": jnp.exp(-(v_b[:, :2] ** 2).sum(1) / 0.1**2),
            "com_over_support": jnp.exp(-((com[:, :2] - mix[:, :2]) ** 2).sum(1) / self.cfg.com_std**2),
            "body_orientation": jnp.exp(-(g_torso[:, :2] ** 2).sum(1) / 0.15**2),
            "foot_impact": impact,
            "feet_speed": (foot_v**2).sum((1, 2)) * settled,
            "free_leg_vel": free_leg * gate,
            "arm_vel": (jv[:, walk.ARM_IDS] ** 2).sum(1) * gate,
            "foot_slip": ((1.0 - jnp.exp(-(foot_v[..., :2] ** 2).sum(-1) / 0.1**2)) * in_c).sum(1) * settled,
            "ang_vel_xy": (w_b[:, :2] ** 2).sum(1),
            "action_rate": ((a[:, : robot.J] - s.a_last[:, : robot.J]) ** 2).sum(1),
            "joint_vel": (jv**2).sum(1),
            "joint_acc": (d.qacc[:, 6:] ** 2).sum(1),
            "joint_torques": (d.ctrl**2).sum(1),
            "joint_limits": (over / (hi - lo)).sum(1),
            "joint_deviation_arms": dev[:, walk.ARM_IDS].sum(1),
            "joint_deviation_waist": dev[:, walk.WAIST_IDS].sum(1),
            "joint_deviation_legs": dev[:, walk.LEG_DEV_IDS].sum(1),
            "leg_crossing": self.leg_crossing(d),
            "self_contact": loading_cost[:, 2],
        }
        lift_l, lift_r = h_t[:, 0] > 0, h_t[:, 1] > 0
        free_h = jnp.where(lift_l, foot_z[:, 0], jnp.where(lift_r, foot_z[:, 1], jnp.nan))
        x = dict(
            g_b=g_b,
            fz=fz,
            share_err=jnp.abs(left_frac - left_frac_t),
            two=(jnp.abs(share) <= LIFT_START) & in_c.all(1),
            hold=jnp.abs(share) >= 0.99,
            free_h=free_h,
            free_touch=((h_t > 0.01) & in_c).any(1),
            stance_lost=((h_t < 1e-3) & ~in_c).any(1) & settled,
            free_leg_vel=free_leg,
        )
        return terms, x

    def _metrics(self, s: State, x: dict, cost) -> dict:
        return dict(
            share_err=x["share_err"], two=x["two"], hold=x["hold"], free_h=x["free_h"], free_touch=x["free_touch"],
            stance_lost=x["stance_lost"], free_leg_vel=x["free_leg_vel"], self_contact=cost[:, 2],
        )  # fmt: skip

    def metric(self, m, name):
        if name == "share_err":
            w = m["two"].astype(jnp.float32)
            return (m[name] * w).sum() / jnp.clip(w.sum(), 1.0)
        if name in ("free_h", "free_touch", "free_leg_vel"):
            w = m["hold"].astype(jnp.float32)
            return (jnp.nan_to_num(m[name].astype(jnp.float32)) * w).sum() / jnp.clip(w.sum(), 1.0)
        return m[name].astype(jnp.float32).mean()
