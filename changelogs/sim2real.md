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

## Switch to LearningRLjax (2026-12-03, user)

Isaac ran 2.7 s/it with two runs sharing the GPU (2.3 h per 3000-it walk). The tasks moved to
`LearningRLjax.loco` (JAX PPO on MuJoCo Warp): 0.17 s/it alone, ~16x faster, training in the judge's simulator
(vendor rpo.xml, foot meshes the only colliders). Isaac runs `soft_v1` (killed ~1150 it) and `sls_v0` (never
started) were stopped. Usage: `python -m LearningRLjax.loco.train --task walk|soft|sls --run_name X
[--set env.actuator=pace env.gains=true w.<term>=v]`; eval `logs/sim2real/jeval.sh <exp> <run> <model_N>`.

| Commit | What |
|---|---|
| `ee1afcf` | LearningRLjax from student/ryan-rpo-wipe + `loco/`: Walk-v1, SoftWalk, SLS ports, both actuators, LearningRLsim export |
| `dffceac` | learned leg gains (`env.gains`, 24 dims, HCRL L+G map) + LearningRLsim `JointImpedanceAction` |
| `f85d4a5` | left/right mirror augmentation in the JAX PPO (LearningRL's Isaac PPO cfg has it) |

Not ported (judge has none / later): self_collision, friction and torso-mass randomization.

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
| `sls_v0` (`806044a`) | SLS | default | never run (moved to JAX) |
| `jwalk0` (`ee1afcf`, JAX, 3000 it, 17 min) | Walk-v1 | default | Isaac-style lin/ang 0.863 / 0.72 (it 1000: 0.849 / 0.618); MuJoCo it 1000: upright, err 0.21/0.10, peak med 2.88 / max 7.64 BW, 528 BW/s |
| `jsoft1` (JAX, v1 weights) | SoftWalk | default | it 3000: lin/ang 0.702 / 0.583 (FAIL lin); MuJoCo peak 1.20 / 2.13 BW, 120 BW/s, rise 35 ms, err 0.34/0.12; touchdown 0.04-0.12 m/s but first 5 ms step still 0.7 BW |
| `jsoftB` (JAX, clearance 0.10) | SoftWalk | default | killed ~900 it: 4.6 s episodes |
| `jsoftA` (JAX, loading -1, landing -5) | SoftWalk | default | it 3000: lin/ang **0.836 / 0.697 PASS**; MuJoCo peak 1.24 / 1.89 BW, 139 BW/s, rise 60 ms, err 0.22/0.09; lands 0.26-0.47 m/s, first 5 ms 0.6-0.9 BW |
| `jsoftG` (JAX, A + learned gains, no std cap) | SoftWalk | default | lin 0.617 FAIL; gain std drifted to 31 (sigmoid-saturated noise is free) -> std cap `3b556bf` |
| `jsoftA2` (A + mirror, `f85d4a5`) | SoftWalk | default | **lin/ang 0.841 / 0.684 PASS**; MuJoCo peak med 1.06 / max 2.27 BW, 142 BW/s, rise 45 ms, err 0.24/0.07 -- current best |
| `jsoftG2` (A2 + gains + std cap) | SoftWalk | default | lin 0.789 / ang 0.762 (lin just FAILS); peak 1.17 / 2.24 BW, 159 BW/s, rise 95 ms: gains buy nothing (as HCRL G1) |
| `jsls1` / `jsls2` (mirror; jsls2 support_contact -2) | SLS | default | killed ~2000 / ~3600 it: never lift (free foot down in ~100% of holds), ep ~10 s. At share 0.8 the CoM is over the left foot yet it loads only ~70% (CoP at the sole edge, right foot pressed); load_share's 0.1-std kernel pays ~0 at that error |
| `jsls3` (single_support 1.5, com_std 0.05) | SLS | default | killed 1500 it: same as jsls2 |
| `jsls5` (share_std 0.25 only) | SLS | default | killed ~2800 it: lifts but flails (free-leg vel^2 ~100), ~10 s episodes |
| `jsoftC` (A2, landing -10) | SoftWalk | default | lin/ang 0.828 / 0.678 PASS; peak 1.19 / 2.51 BW, 147 BW/s, rise 45 ms; lands 0.2-0.34 m/s |
| `jsoftD` (A2 + double stance 0.15 s, `b54fbf1`) | SoftWalk | default | **lin/ang 0.829 / 0.666 PASS; peak med 1.04 / max 1.88 BW, 152 BW/s, rise 65 ms, err 0.22/0.07 -- current best**; first 5 ms still 0.6-0.85 BW |
| `jsoftE` / `jsoftF` (D + touchdown_force -10 / -30, `1dfdeaf`) | SoftWalk | default | killed ~1400 it: 4-5 s episodes (no alive bonus in Walk-v1, so ending early is the cheap way to avoid touchdowns) |
| `jsoftH` (D + touchdown_force -3) | SoftWalk | default | lin 0.779 FAIL |
| `jsls4` model_3000 / model_6000 | SLS | default | **MuJoCo 7/9** (it 3000: full 40 s upright, no free-foot touch, share rms 0.074, calm leg/arms; FAIL lift 1.3 cm, 4 early-unload steps) / 6/9 (it 6000: lift mean 7.2 min 1.9 cm, arms 0.195 rad/s, 88 early-unload steps at |share| 0.69-0.80). Learned single support from scratch, one run, no curriculum |
| `jsls6` (jsls4 + height_std 0.1, `21d5f2d`) | SLS | default | it 3000 MuJoCo 6/9: lift 0.7 cm (no faster than jsls4), arms 0.127; it 4500 / 6000 **7/9**, lift mean 7.8 cm, share err 0.083; fails early unload at \|s\| 0.7-0.8, min lift 1 cm at hold start |
| `jsls7` (jsls4 + support_contact -2 + arm_vel -0.3) | SLS | default | killed: never lifts |
| `jsls0` (JAX, no mirror) | SLS | default | killed ~3000 it: hops on every commanded lift (all falls at |share| >= 0.8), MuJoCo 2/9, fell 6.6 s |
| `jsoftD_pace` / `jsls6_pace` | SoftWalk / SLS | PACE | trained (23 / 34 min), not evaluated: superseded by self-collision below |

### Self-collision (`362a093`)

The vendor `rpo.xml` gives every robot geom `contype 1, conaffinity 0`: no self-collision in the JAX scene or in
LearningRLsim. Replaying the bags with all robot pairs enabled: jsoftD's feet overlap in 4.0 % of frames (lateral
walking, up to 5.8 cm deep), jsls6's in 27.8 % (median foot spacing 3.3 cm: the stance foot goes under the body
through the other leg; thighs overlap in 35 %). Judged with `--self-collision`, jsoftD falls at 18.0 s and jsls6 at
8.9 s (1/9). Fix: SELF_PAIRS (left vs right thigh_pitch/knee/ankle_roll, forearm vs base/torso) as pair-only mesh
colliders in training (0.30 s/it alone vs ~0.17), `leg_crossing` -20 (knee/foot lateral spacing shortfall below
0.15/0.12 m, heading frame) on both tasks, `--self-collision` in jeval.sh. Earlier results above are without it.

| Name | Weight | Function | Implementation |
|---|---|---|---|
| `leg_crossing` | -20.0 | sum over knees, feet of max(0, gap - lateral spacing) [m], gap 0.15 / 0.12 | `Env.leg_crossing` |
| `self_contact` | -2.0 | SELF_PAIRS in contact (MuJoCo contact sensor, net force != 0), mean over the 4 substeps | `Env.physics` cost[2] |

| Run | Task | Actuator | Result |
|---|---|---|---|
| `jsoftS1` (jsoftD settings, `72cae07`) | SoftWalk | default | lin/ang 0.788 / 0.648 (lin just under 0.8; jsoftD 0.824 / 0.668 same calc); MuJoCo --self-collision: upright 35 s, **no robot-robot contact**, min foot spacing 12.6 cm, peak med 1.06 / max 2.02 BW, 171 BW/s, rise 60 ms, err 0.235/0.075. First launches crashed at ~it 30: MJWarp EPA scratch sized by naccdmax (default naconmax) -> cap 8/env |
| `jslsS1` (jsls6 settings, `72cae07`) | SLS | default | MuJoCo --self-collision: model_4500 **7/9** (40 s upright, no free-foot touch, share rms 0.066, calm leg 0.099 / arms 0.078, drift 0.08 m; FAIL early unload [127 steps], lift mean 4.8 / min 0.4 cm), model_6000 6/9 (lift mean 7.8 cm, 3 touch steps); no robot-robot contact, min foot spacing 12-13 cm |
| `jsoftB1` (jsoftS1 settings on boxes, `848193c`, 21 min) | SoftWalk, boxes | default | lin/ang 0.678 / 0.582 (FAIL lin; still rising +0.01/400 it); MuJoCo boxes + self-collision: upright 35 s, no robot-robot contact, peak med 1.27 / max 3.10 BW, 227 BW/s, rise 0 ms (blind steps onto +-5 cm), err 0.331/0.114; action_rate (-0.05, HCRL Walk-v0) costs -9.3/ep vs -4.0 flat |
| `jsoftB2` (B1 + action_rate -0.01) | SoftWalk, boxes | default | 0.713 / 0.497; MuJoCo boxes: upright, no self-contact, peak med 1.25 / max 2.09 BW, 220 BW/s, err 0.289/0.132 |
| `jsoftB3` (B1, 6000 it) | SoftWalk, boxes | default | it 3000 0.679 / 0.603, it 6000 0.722 / 0.630; MuJoCo boxes model_6000: upright, peak med 1.14 / max 2.86 BW, 195 BW/s, err 0.274/0.107 |
| `jwalkB1` (Walk-v1 on boxes, action_rate -0.01) | Walk, boxes | default | **0.840 / 0.684 PASS** (0.826 by it 1000): the bar is reachable on boxes, the soft terms cost ~0.13; MuJoCo boxes: peak med 3.48 / max 5.50 BW, 554 BW/s, err 0.195/0.102 -- the soft walk lands 3x lighter |
| `jsoftB3_pace` (jsoftB3 + `env.actuator=pace`, 74 min) | SoftWalk, boxes | PACE | 0.670 / 0.683; MuJoCo boxes model_6000: upright 35 s, no robot-robot contact, peak med 1.36 / max 4.08 BW, 254 BW/s, err 0.326/0.088 -- heavier than default B3, still ~2.5x lighter than jwalkB1. MJWarp `nefc overflow` (njmax 128) ~1480 warnings vs 110 for jsoftB3, 0 on flat: some boxes contacts dropped in training |
| `jslsS1_pace` (jslsS1 + `env.actuator=pace`, 60 min) | SLS | PACE | MuJoCo --self-collision: model_6000 **7/9** (40 s upright, no free-foot touch, share rms 0.059, calm leg 0.076 / arms 0.033, drift 0.08 m; FAIL early unload [34 steps], lift mean 8.1 / min 2.3 cm), model_4500 7/9 (43 steps, 7.7 / 2.3 cm, drift 0.15 m) -- fewer unload steps and higher min lift than jslsS1 |
