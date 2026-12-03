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

## Runs

| Run | Task | Actuator | Result |
|---|---|---|---|
