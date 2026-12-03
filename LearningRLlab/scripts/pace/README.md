# PACE actuator fit — RPO thigh (DM-J10010L)

[PACE](https://github.com/leggedrobotics/pace-sim2real) fits an actuator model to a real chirp
by running thousands of simulated copies of the test rig in parallel and evolving their
parameters with CMA-ES until the sim trajectory matches the real one. Here it is ported to
Isaac Lab 3.0 / Newton, so the fitted numbers mean the same thing in the walk task.

Fitted per motor: **armature** (reflected rotor inertia), **Coulomb friction**, **viscous
damping**, **delay** (physics steps of 5 ms). The result goes to every DM-J10010L joint
(thighs, knees, torso: `pace_fit.JOINT_EXPR`) via `RPO_PACE_CFG`; ankles and arms keep `RPO_CFG`'s.

## 1. Recording the chirp (bench)

Rig: one thigh motor, **axis vertical**, the bare thigh bracket bolted on (**no knee motor**), nothing else touching it.

| What | Requirement |
|---|---|
| Control mode | motor-side PD on position (MIT mode). The sim must use the **same** Kp/Kd: `BENCH_STIFFNESS`/`BENCH_DAMPING` in `rpo_thigh_bench/robot.py` (currently 50 / 2, the 2026-12-01 handoff). |
| Signal | linear chirp 0.1 → 10 Hz over 20–30 s, starting and ending at rest. Taper the amplitude so peak speed `2π·f·A` stays under ~20 rad/s (≤ 0.3 rad at 10 Hz); don't go tiny either (backlash). |
| Log | per sample, on one clock: **time, commanded position, measured position**. ≥ 200 Hz, ideally 500–1000 Hz. CSV, one row per sample, any column names. |
| Extra runs | a second chirp with a different amplitude, kept out of the fit, to validate. |
| The load | done: bare thigh, CAD Global Izz 0.024 kg·m² about the shaft. Re-check if the load changes. |

## 2. Put the bracket into the sim

Done: `bracket_link` in `robot_description/robot_description/robots/rpo_thigh_bench/thigh_bench.urdf`
has the bare thigh's CAD inertia about the shaft, 0.024 kg·m² (Inventor Global Izz; the 0.00847
figure is the same part about its own CoM, 0.134 m off-axis).
With a vertical axis that is the only bracket property the dynamics see; mass and CoM don't matter.
Inertia errors are absorbed into the fitted armature, so update it if the bracket changes.

## 3. Run it (from the docker repo root, container up)

Bench-recorder handoff (run folders with `commands.csv`/`feedback.csv`/`metadata.json`), e.g. the
2026-12-01 one copied to `workspace/logs/pace/raw/handoff-2026-12-01/`:

```bash
bash hcrl.sh run python source/LearningRLlab/scripts/pace/convert_handoff.py logs/pace/raw/handoff-2026-12-01/runs/hardware-*
#   -> logs/pace/data/{train_a-1,...,validation-1}.pt + .png at 5 ms (commands zero-order held)

bash hcrl.sh run ./isaaclab.sh -p source/LearningRLlab/scripts/pace/fit.py --name handoff-2026-12-01 \
    --data logs/pace/data/{train_a-1,train_a-2,train_b-1,offset_minus-1,offset_plus-1}.pt \
    --val_data logs/pace/data/validation-1.pt --viz kit --enable_cameras
#   population = num_envs // 5; result.pt lists rms per chirp, validation included
```

Any other logger, one CSV per chirp:

```bash
# raw CSV into the logs mount: workspace/logs/pace/raw/chirp1.csv
bash hcrl.sh run python source/LearningRLlab/scripts/pace/convert_log.py logs/pace/raw/chirp1.csv \
    --time-col <t> --cmd-col <q_des> --pos-col <q> [--time-scale 1e-3] [--deg]
#   -> logs/pace/data/chirp1.pt + chirp1.png (check tracking looks sane)

bash hcrl.sh run ./isaaclab.sh -p source/LearningRLlab/scripts/pace/fit.py \
    --data logs/pace/data/chirp1.pt --viz kit --enable_cameras
#   -> logs/pace/rpo_thigh_bench/<stamp>_chirp1/{result.pt,trajectories.pt,events...}
#   debug first: --num_envs 64 --max_iterations 3

bash hcrl.sh run python source/LearningRLlab/scripts/pace/plot_fit.py logs/pace/rpo_thigh_bench/<run>
bash hcrl.sh run python source/LearningRLlab/scripts/pace/export_fit.py logs/pace/rpo_thigh_bench/<run>/result.pt
#   -> rewrites robot_description/.../roboparty_rpo/pace_fit.py (FITTED = True)

bash hcrl.sh train --task LearningRL-RPO-Walk-v0 presets=pace   # A/B against the same task without it
```

Don't add `--headless`: in Isaac Lab 3.0 it is deprecated and, combined with `--viz kit`, fails
with "requested visualizer(s) ['kit'] could not be configured". The container is headless anyway.

Search bounds are `fit.py` flags (`--armature LO HI`, `--friction`, `--viscous_damping`,
`--delay`). `export_fit.py` flags any value sitting on a bound: widen it and refit.

## Notes

- **Encoder bias is pinned to 0** (`--encoder_bias 0 0`): with a vertical axis, nothing in the
  dynamics depends on the true angle, so bias is unobservable. Verified on synthetic data.
- **Fit and train on the same backend.** The bench task is Newton/MJWarp at `dt = 0.005`, like the
  walk. Newton friction is an absolute N·m `frictionloss`; PhysX's is not comparable.
- **Friction is measured unloaded** (no gravity torque); on the robot it is likely higher.
- **Small, slow chirps (2026-12-01: ≤ 0.07 rad, ≤ 2 Hz, < 1 rad/s) pin friction, not much else.**
  Coulomb friction dominates (visible stick-slip); armature, viscous damping and delay move the
  cost by only a few % across their plausible range. Faster/larger chirps would pin them better.
- The bench delay includes the USB-CAN adapter's latency, which the robot's bus does not share.
- Knees and torso get the thigh bench's fit unrefit: same motor, but their own load/transmission is untested.
- `sim2sim`: `export.py` writes the fitted armature/friction to `config.yaml`; LearningRLsim does
  not model the delay or viscous damping.
