"""Configuration for the single-leg stand's weight-share command (HCRLlab ``mh/rpo_single_leg_stand`` 7faf025).

Kept apart from ``sls_commands.py``: the env cfg imports this before Kit starts, so it may not import
``CommandTerm`` (``pxr``, F9). ``class_type`` is a string for the same reason.
"""

from __future__ import annotations

import torch

from isaaclab.managers import CommandTermCfg
from isaaclab.utils.configclass import configclass


def share_targets(share: torch.Tensor, lift_start: float, lift_height: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(left load fraction (N,), foot height targets (N, 2) [left, right])`` for a ``(N, 1)`` share command."""
    s = share[:, 0]
    left_frac = 0.5 + 0.5 * torch.clamp(s / lift_start, -1.0, 1.0)
    lift = lift_height * torch.clamp((s.abs() - lift_start) / (1.0 - lift_start), 0.0, 1.0)
    zero = torch.zeros_like(lift)
    heights = torch.stack((torch.where(s < 0, lift, zero), torch.where(s > 0, lift, zero)), dim=1)
    return left_frac, heights


@configclass
class WeightShareCommandCfg(CommandTermCfg):
    """``s`` in [-1, 1]: ``|s| <= lift_start`` moves the load from 50/50 onto one foot (``s > 0``: the left);
    beyond it the other foot rises to ``lift_height``. Training ramps ``s`` between sampled targets."""

    class_type: type | str = "LearningRLlab.tasks.sim2real.rpo.mdp.sls_commands:WeightShareCommand"

    # segments time themselves (ramp + hold), so the base class's sampled time is overwritten
    resampling_time_range: tuple[float, float] = (1.0, 1.0)

    lift_start: float = 0.8
    lift_height: float = 0.10
    """Free-foot sole height above the ground at ``|s| = 1`` [m]."""
    anchors: tuple[float, ...] = (-1.0, -0.8, 0.0, 0.8, 1.0)
    """Targets drawn with probability ``1 - uniform_prob``; the rest are uniform in [-1, 1]."""
    uniform_prob: float = 0.3
    ramp_time_per_unit: tuple[float, float] = (1.0, 5.0)
    """Ramp duration per unit change of ``s`` [s]."""
    hold_time_range: tuple[float, float] = (1.0, 4.0)
    initial_hold_range: tuple[float, float] = (0.5, 2.0)
