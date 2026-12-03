# sim2real — RPO policies on RoboParty's actuator vs the PACE DM-J10010L actuator

Branch `sim2real` = Seth's `seth/sim2real` (PACE fit of the DM-J10010L thigh motor, see
`seth-sim2real-pace.md`) plus an actuator switch, for the class sim2real team's soft-walk and
single-leg-stand policies.

## Actuator switch

| Actuator | CLI | Thighs, knees, torso (11 joints) | Logs under |
|---|---|---|---|
| RoboParty default (`RPO_CFG`) | nothing | `DelayedPDActuator`, armature 0.01, no friction, delay 0-2 | `learningrl_rpo_walk` |
| PACE (`RPO_PACE_CFG`) | `presets=pace` | `PaceDelayedPDActuator`, armature 0.0917, friction 0.688 N·m, viscous ~0, delay 0-2 | `learningrl_rpo_walk_pace` |

Ankles and arms (27 N·m motor class) are identical in both. Knees and torso take the thigh
bench's fit unrefit (same motor, untested load). Pass `presets=pace` to `play` too, or it
looks for checkpoints under the default experiment and rebuilds the default actuator. Class
`hcrl.sh train` appends `-pace` to its auto run name (`<branch>-<sha>-pace`) so wandb tells
A/B runs apart. The sim2sim export carries armature + friction, so LearningRLsim models PACE;
delay and viscous damping are not exported (neither model's delay is).

## Changes

| Commit | Repo | What |
|---|---|---|
| `3777848` | LearningRL | `sim2real` branched at Seth's tip (10 commits on `main` `eb14d50`), pushed |
| `1300f33` | LearningRL | `presets=pace` Hydra preset on the RPO walk's `scene.robot.actuators` + runner `experiment_name`; drops the `LearningRL-RPO-Walk-PACE-v0` twin task; fixes `pace_actuator.py`'s `configclass` import (bound the module -> `TypeError` on import) |
| `d7b5c94` | learningrl-docker `class/learningrl` | `hcrl.sh train` tags the auto run name with `presets=` values |
| `a4cf737` | LearningRL | PACE extended from the 6 thigh joints to knees + torso (`pace_fit.JOINT_EXPR`); emptied `RPO_CFG` groups dropped, group `thigh` -> `pace` |

## Verification

- F9: RPO env/agent cfg import pulls in no `pxr`. ruff + `pytest -m static` (9 + 18 passed).
- Preset resolution: default = 4 `DelayedPDActuator` groups; `presets=pace` = thigh split out to
  `PaceDelayedPDActuator` with the fitted values, experiment `learningrl_rpo_walk_pace` (task and `-PLAY`).
- 10-env, 10-it debug trains, both actuators (`dbg_actsw`): reach it 9/10, `env.yaml` records the
  thigh class. Play + export with `presets=pace`: `config.yaml` armature/friction on the 6 thigh
  joints only; LearningRLsim runs it.
- After `a4cf737` (`dbg_actsw2`, 10 envs/10 it): reaches it 9/10; export puts PACE on the 11
  thigh/knee/torso joints, ankles + arms at armature 0.01 / friction 0.
- Startup `ViewportCameraController ... no attribute 'scene'` traceback is pre-existing (also in
  the 2026-11-30 locomanip job log).

## Goal (2026-12-02)

1. **Soft walk** (`LearningRL-RPO-SoftWalk-v0`): tracks like Walk-v1 (logged track_lin >= 0.8 / track_ang
   >= 0.5 by 3000 it at 4096 envs + clean MuJoCo walk_baseline) with impulse-free landings: the force
   ramps in with no spike, judged on loading rate in LearningRLsim bags (stock 200 Hz) against the
   Walk-v1 baseline (> 7 BW slams). Levers: rewards, task params, learned gains; no PPO changes.
2. **Single-leg stand** (`LearningRL-RPO-SingleLegStand-v0`): HCRL's weight-share spec, trained in one
   run from scratch, no restarts, no curriculum; judged in LearningRLsim on `single_leg_stand`.
3. Develop on the default motor; at the end train each final cfg on both actuators.

Tools (not in the repo): `workspace/logs/sim2real/` in learningrl-docker -- `eval.sh <walk|sls> <exp>
<run> <model_N> [presets=pace]` (play export copied to `<run>/eval/<model_N>/`, sim2sim, analysis),
`touchdown.py` (per-touchdown peak BW, loading rate, rise time, tracking), `sls_check.py` (9 checks).

## Tasks

| Commit | Task | What |
|---|---|---|
| `4d75c40` | `LearningRL-RPO-Walk-v1` | HCRL-RPO-Walk-Flat-v0 (Walk-v1, from b20dbac) as the baseline; actuator switch moved to `LearningRLlab/actuator_presets.py` |
| `c863f9c` | `LearningRL-RPO-SoftWalk-v0` | Walk-v1 + rewards below |
| `806044a` | `LearningRL-RPO-SingleLegStand-v0` | HCRL SLS v12 cfg, curriculum removed, velocity penalties gated (below); LearningRLsim weight-share term + timeline |

### Soft walk v0 rewards (added to Walk-v1's)

| Name | Weight | Function | Implementation |
|---|---|---|---|
| `loading_rate` | -0.5 | sum over feet and substeps of min(dFz/BW, 4)^2, rises only | `EagerContactLoadingRate` on its own per-substep sensor `rpo_feet_lr` (HCRL test C, raw) |
| `landing_velocity` | -1.0 | squared downward speed of an airborne foot with sole < 5 cm | `foot_landing_velocity` |

### Soft walk v1 (`fdfc85f`)

v0 at it 1500 still lands at ~1 m/s and loads 0 -> 1.7 BW in one 5 ms step: Walk-v1's sine clearance target
descends at `height * pi / swing_time` (~1.5 m/s) at touchdown, so the gait reward asks for the slam.

| Name | Weight | Function | Implementation |
|---|---|---|---|
| `gait_clearance` | 0.5 | swing target `height * sin^2(pi * progress)`: same 15 cm apex, zero speed at touchdown | `gait_clearance(profile="sin2")` (default "sin" = Walk-v1) |
| `loading_rate` | -0.5 -> -2.0 | as v0 | |
| `landing_velocity` | -1.0 -> -10.0 | as v0 | |

### SLS v0 changes vs HCRL v12

| Name | Weight | Function | Implementation |
|---|---|---|---|
| `free_leg_vel` | -0.5 | free-leg joint vel^2, times the load-share kernel (std 0.1) | `free_leg_vel_gated` (v12: curriculum 0 -> -0.5 at it 3000) |
| `arm_vel` | -0.1 | arm joint vel^2, times the load-share kernel | `joint_vel_gated` (v12: curriculum at it 3000) |
| `support_contact` | -1.0 | stance feet off the ground | constant (v12: -1 -> -2 at it 4500) |

## Runs

| Run | Task | Actuator | Result |
|---|---|---|---|
| `walkv1_base` (`4d75c40`, 3000 it) | Walk-v1 | default | running; MuJoCo model_500: peak med 3.26 / max 8.58 BW, 627 BW/s; model_1500: 2.77 / 5.07 BW, 484 BW/s, lin/yaw err 0.23/0.14 |
| `soft_v0` (`c863f9c`, killed at ~1600 it) | SoftWalk | default | MuJoCo model_1500: touchdown peak med 1.47 / max 2.92 BW (base 2.77 / 5.07), load rate med 284 BW/s (base 484), rise 0 ms; lands at ~1 m/s; yaw err 0.44 (base 0.14) |
| `soft_v1` (`fdfc85f`, 3000 it) | SoftWalk | default | running |
| `sls_v0` (`806044a`, 6000 it) | SLS | default | queued |
