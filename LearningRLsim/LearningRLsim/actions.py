"""The `@action` library: one entry per action-term `type` in `config.yaml`.

An action term turns its slice of the raw policy output into an actuator
command. Nothing here steps physics; the PD law that consumes these commands
lives in `loop.py`, because it runs at a different rate.

The split mirrors Isaac Lab's: `process_actions` once per policy step,
`apply_actions` once per physics substep. LearningRLsim keeps both even though
today's term is constant within a policy step, so a term that is not stays
correct without restructuring the loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from LearningRLsim.registry import ACTIONS, action
from LearningRLsim.runconfig import ActionTermCfg, RunConfig, RunConfigError


@dataclass
class ActuatorCommand:
    """What the action terms collectively ask of the actuators, in `joint_order`.

    Gains live here rather than being read from `config.yaml` at use time, so
    an action term may rewrite them per step.
    """

    joint_pos_target: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray

    @staticmethod
    def nominal(cfg: RunConfig) -> ActuatorCommand:
        """The reset state: default pose, nominal gains from `config.yaml`."""
        return ActuatorCommand(
            joint_pos_target=cfg.default_joint_pos.copy(),
            stiffness=cfg.actuators.stiffness.copy(),
            damping=cfg.actuators.damping.copy(),
        )


class ActionTerm(ABC):
    """One entry of `actions.terms[]`, instantiated for a specific run."""

    def __init__(self, cfg: ActionTermCfg, run: RunConfig) -> None:
        self.cfg = cfg
        self.run = run
        # Position within `joint_order` of each joint this term drives.
        index_of = {name: i for i, name in enumerate(run.joint_order)}
        self.joint_ids = np.array([index_of[j] for j in cfg.joint_names], dtype=np.int32)

    @property
    def reset_action(self) -> np.ndarray:
        """The raw action this term resets to.

        Only `last_action` ever observes it -- `process` overwrites it before
        anything is applied -- but it is the first thing the policy sees, so a
        wrong value is a wrong first observation.
        """
        return np.zeros(self.cfg.dim)

    @abstractmethod
    def process(self, raw: np.ndarray) -> None:
        """Consume this term's slice of the raw policy output. Once per policy step."""

    @abstractmethod
    def apply(self, command: ActuatorCommand) -> None:
        """Write into the actuator command. Once per physics substep."""


@action("JointPositionAction")
class JointPositionAction(ActionTerm):
    """`processed = clip(raw * scale + offset)`, written as a position target.

    The clip is on the PROCESSED value, in radians -- not on the raw action.
    The locomotion tasks' `(-10, 10)` rad is effectively a NaN guard, and
    applying it to the raw action instead would be a hard saturation of the
    policy output.

    `offset` equals `default_joint_pos` exactly, because the tasks set
    `use_default_offset=True`; it is read from the config rather than assumed
    equal, since another task is free to differ.
    """

    def __init__(self, cfg: ActionTermCfg, run: RunConfig) -> None:
        super().__init__(cfg, run)
        self._scale = cfg.scale if cfg.scale is not None else np.ones(cfg.dim)
        self._offset = cfg.offset if cfg.offset is not None else np.zeros(cfg.dim)
        self._processed = np.zeros(cfg.dim)

    def process(self, raw: np.ndarray) -> None:
        processed = raw * self._scale + self._offset
        if self.cfg.clip is not None:
            processed = np.clip(processed, self.cfg.clip[:, 0], self.cfg.clip[:, 1])
        self._processed = processed

    def apply(self, command: ActuatorCommand) -> None:
        command.joint_pos_target[self.joint_ids] = self._processed


@action("JointImpedanceAction")
class JointImpedanceAction(ActionTerm):
    """Learned PD gains (LearningRLjax.loco's `env.gains`): the term's raw slice is ``[Kp raws, Kd raws]`` over
    ``joint_names``. Per policy step ``u = sigmoid(raw)``, ``c <- alpha u + (1 - alpha) c`` (reset to
    ``reset_command``), and each gain is ``lo * (hi / lo) ** c`` within its ``kp_range`` / ``kd_range`` row.
    Commands no position; pair it with a JointPositionAction."""

    def __init__(self, cfg: ActionTermCfg, run: RunConfig) -> None:
        super().__init__(cfg, run)
        r = cfg.raw or {}
        n = len(cfg.joint_names)
        if cfg.dim != 2 * n or r.get("gain_map") != "log" or r.get("squash") != "sigmoid":
            raise RunConfigError(f"action term '{cfg.name}': expected dim 2 x joints, gain_map log, squash sigmoid")
        self._kp = np.asarray(r["kp_range"], dtype=float).reshape(n, 2)
        self._kd = np.asarray(r["kd_range"], dtype=float).reshape(n, 2)
        self._alpha = float(r["command_filter"])
        self._u0 = float(r["reset_command"])
        self.reset()

    def reset(self) -> None:
        self._c = np.full(self.cfg.dim, self._u0)

    @property
    def reset_action(self) -> np.ndarray:
        return np.full(self.cfg.dim, np.log(self._u0 / (1.0 - self._u0)))

    def process(self, raw: np.ndarray) -> None:
        u = 1.0 / (1.0 + np.exp(-raw))
        self._c = self._alpha * u + (1.0 - self._alpha) * self._c

    def apply(self, command: ActuatorCommand) -> None:
        n = len(self.joint_ids)
        kp, kd = self._c[:n], self._c[n:]
        command.stiffness[self.joint_ids] = self._kp[:, 0] * (self._kp[:, 1] / self._kp[:, 0]) ** kp
        command.damping[self.joint_ids] = self._kd[:, 0] * (self._kd[:, 1] / self._kd[:, 0]) ** kd


def build(run: RunConfig) -> list[ActionTerm]:
    """Instantiate every action term the run declares, in declaration order."""
    return [ACTIONS.lookup(term.type)(term, run) for term in run.actions.terms]
