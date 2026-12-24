---
title: "Experiment 3: Driving Along a Wall Without Feedback (Tasks 1 and 2)"
author: "Torbjörn E. M. Nordling"
date: "2026-12-24"
version: "0.1"
license: "CC-BY-4.0"
purpose: "Step-by-step protocol of Experiment 3, the first lab session of Experiments 3 and 4: the commands on the Pi and the laptop for Tasks 1 and 2, each with its reason, and the analysis of the drift."
---

# Experiment 3: driving along a wall without feedback (Tasks 1 and 2)

**One report for Experiments 3 and 4.**
This protocol covers the first lab session (Tasks 1 and 2).
Its data goes into the same report as Experiment 4, as the [task description](lecture-task-description.md) states.

**Before this protocol:** the robot must be set up once with the [setup manual](manual-initial-setup.md) (network, packages, scripts in `~/exp3_4` on the Pi, motor mapping verified, sensor checked).
This file has only the commands of the experiment itself.

Course policy on AI use: as in the [task description](lecture-task-description.md).
Ask about one step at a time, and do each step yourself.

---

## 1. Why this experiment

A differential-drive robot goes straight only if both wheels turn at exactly the same speed.
Two "identical" motors never do: in Experiment 2 you measured that each wheel has its own dead zone and its own gain.
Experiment 3 shows what that mismatch does to the path, **without any feedback**:

- **Task 1** gives both wheels the same duty. The faster wheel wins and the robot curves. This is the problem.
- **Task 2** gives each wheel its own duty, chosen from your Experiment 2 models so that both wheels should turn equally fast. This is the best you can do with a model and no feedback (feedforward). The robot should drift much less, but **not zero**: the model is never exact, and the battery, the floor and the warm-up of the motors change the wheels during a run.

The side ultrasonic sensor does not steer anything here; it only **measures** the drift, as the distance to a wall beside the robot.
The remaining drift of Task 2 is the reason for Experiment 4, where the same sensor is used as feedback in a PID loop.

### The model you test

With wheel speeds ω_L and ω_R, mean ω̄ = (ω_L + ω_R)/2 and the relative mismatch m = Δω/ω̄ = (ω_R − ω_L)/ω̄, a robot with wheelbase b that travels a distance x moves sideways by

  y ≈ m · x² / (2b)

So the drift grows with the **square** of the distance: twice as far, four times the drift.
The sensor sits l ahead of the axle and also sees the heading, so the distance it measures is about d ≈ d_wall − y − l·ψ, with heading ψ ≈ m·x/b.
A positive m (right wheel faster) turns the robot to the left.

## 2. What each task does

| Task | What you do | What it shows | Runs |
|---|---|---|---|
| (Only if missing) Exp 2 wheel | Record clips E1 and E2 of every wheel you did not record in Experiment 2 | Gives you the dead zone and gain of **both** wheels, which Task 2 needs | 1 per missing wheel |
| Task 1 | Same duty (0.6) on both wheels, robot beside the wall | How fast the robot drifts, and toward which side; the measured mismatch m | ≥ 3 |
| Task 2 | One duty per wheel from your Exp 2 models; trim by hand if needed | How much feedforward reduces the drift; the remaining m; the trim the robot really needs | ≥ 3 |

## 3. Placeholders

| Placeholder | Meaning | Example |
|---|---|---|
| `<ROBOT>` | Robot name | `R6` |
| `<SIDE>` | Side of the robot where the sensor and the wall are, `L` or `R` | `L` |
| `<DATE>` | Date of the session, `YYYYMMDD` | `20261210` |
| `<NN>` | Run number, two digits | `01` |
| `<user>` | Login user on the Pi | `duck` |
| `<robot>`, `<robot-lowercase>` | Robot name in lower case, as in the data folder and the hostname `duckie-<robot-lowercase>` | `r6` |
| `<left motor>`, `<right motor>` | Numbers written on the left and right motors, as in Experiment 2 | `m11`, `m12` |
| `<robot-ip>` | IP address of the Pi, only if `duckie-<robot-lowercase>.local` does not connect ([setup manual](manual-initial-setup.md), step 1) | |
| `<REPO>` | Your clone of the repository on the laptop | |
| `<BASE>` | Task 2: duty of the wheel **away from** the wall | `0.60` |
| `<TRIM>` | Task 2: wall-side wheel duty minus `<BASE>` (may be negative) | `0.073` |
| `<MAXT>` | Longest run in seconds; match it to your track (usable track length ÷ speed) | `5` |
| `<SPEED_MPS>` | Forward speed of the robot in m/s, from the video | `0.38` |
| `<B_M>` | Wheelbase b in m, between the wheel contact points | `0.10` |
| `<L_M>` | Distance l of the sensor face ahead of the wheel axle, in m | `0.05` |

Name every run `<ROBOT>_<TASK>_run<NN>_<DATE>`, for example `R6_T1_run01_20261210`, and use that name as the output folder.
The same name is then used on the Pi, on the laptop and in the report.

## 4. Before the session (at home, on paper)

1. **Read your Experiment 2 results.** For each wheel, forward: the dead zone u_dz (start duty) and the gain K (rad/s per unit duty above the dead zone), for example K = ω(0.6) / (0.6 − u_dz).
   *Why:* Task 2 is computed from these numbers.
2. **Predict Task 1.** With both wheels at 0.6, ω = K(0.6 − u_dz) for each wheel. Compute m = (ω_R − ω_L)/ω̄ and the drift y after 1 m with y = m·x²/(2b).
   *Why:* you compare the measured drift with this prediction in the report. A prediction written down before the run is the test of your model.
3. **Compute the Task 2 duties.** Choose the duty u_far of the wheel away from the wall (for example 0.60) and solve K_wall(u_wall − u_dz,wall) = K_far(u_far − u_dz,far) for the wall-side duty u_wall:

   u_wall = u_dz,wall + (K_far / K_wall) · (u_far − u_dz,far)

   Then `<BASE>` = u_far and `<TRIM>` = u_wall − u_far.
   *Why:* the script takes the far wheel's duty and an offset for the wall-side wheel; with the wall on the left, the left wheel is the wall-side wheel.
4. If your group measured only one wheel in Experiment 2, plan to record the other wheel first (section 5.0).

## 5. In the lab

### 5.0 Only if a wheel is missing from Experiment 2

Follow the main [README](../../README.md#in-the-lab-run-the-experiment) of the repository for clips E1 and E2 of that wheel, with the robot on the stand and the phone camera.
**Unplug the sensor's Echo wire from GPIO21 first:** the green sync LED of the Experiment 2 recordings uses the same pin. Plug it back in afterwards and run `python3 hcsr04_test.py wiring` once to check it.

### 5.1 Start of the session (Pi)

```bash
ssh <user>@duckie-<robot-lowercase>.local
sudo systemctl stop cherry
cd ~/exp3_4
```
*Why:* `systemctl stop cherry` stops the robot's own driver, which otherwise holds the motors; all scripts are in `~/exp3_4`.

```bash
python3 hcsr04_test.py repeat --label motors_off_<DATE>
```
*Why:* an 18-second noise check of the sensor at 300 mm before driving. Expected spread about 3–4 mm. If it is much larger, fix the sensor mounting first: every distance you log later carries this noise.

### 5.2 Measure the robot once

With a ruler or caliper: wheel radius r, wheelbase b (between the contact points of the wheels), and the distance l of the sensor face ahead of the wheel axle.
Take a photo of the sensor mounting. Note the floor, the wall material and the battery charge.
*Why:* b and l enter the drift model, r converts wheel speed into robot speed, and the photo shows the angle of the sensor if a result looks strange later.

### 5.3 Task 1: one duty on both wheels (at least 3 runs)

```bash
python3 wall_experiment.py fixed --robot <ROBOT> --wall-side <SIDE> --duties 0.6 --max-time <MAXT> --out ~/exp3_4/wall/<ROBOT>_T1_run<NN>_<DATE>
```

What each option does, and why:

| Option | Meaning | Why |
|---|---|---|
| `fixed` | The same duty on both wheels | This is Task 1 |
| `--robot <ROBOT>` | Uses this robot's motor mapping | So that "left" and "forward" are right |
| `--wall-side <SIDE>` | Side of the sensor and the wall | Sets the sign of the drift |
| `--duties 0.6` | Duty of both wheels | 0.6 is the duty of Experiment 2's steps, so you can compare with your model |
| `--max-time <MAXT>` | Stop after this many seconds | The robot must stop before the end of the track |
| `--out …` | Run folder on the Pi | Your run name; it holds `exp1_duty0.60.csv` and `meta.json` |

How a run goes:

1. Hold the robot **parallel** to the wall, sensor face **300 mm** from it. The screen shows the distance and which way to move.
2. When the distance has stayed within 300 ± 10 mm for 3 s, the robot starts by itself: let go and keep your hands away.
3. It stops by itself when it gets closer than 150 mm or farther than 450 mm (`near`, `far`), after `<MAXT>` s (`timeout`), after several pings in a row without an echo (`sensor_lost`), or when you press `q` or space (`operator`).
4. Film one run from the side, with tape marks on the floor every 0.5 m.
   *Why:* the time between marks gives the robot's real speed `<SPEED_MPS>`, which the drift fit needs.

Repeat with `run02`, `run03`. *Why:* three runs show how repeatable the drift is; a single run can't tell a mismatch from a bad start angle.

If the robot hits the near limit within about a second, it turned straight into the wall. That is a valid result (m is large); keep the run and note it.

### 5.4 Task 2: one duty per wheel (at least 3 runs)

```bash
python3 wall_experiment.py manual --robot <ROBOT> --wall-side <SIDE> --base <BASE> --trim0 <TRIM> --max-time <MAXT> --out ~/exp3_4/wall/<ROBOT>_T2_run<NN>_<DATE>
```

| Option | Meaning | Why |
|---|---|---|
| `manual` | The far wheel at `--base`, the wall-side wheel at `--base` + trim | Two different duties, which is Task 2 |
| `--base <BASE>` | Duty of the wheel away from the wall | Your u_far from section 4 |
| `--trim0 <TRIM>` | Start value of the trim: wall-side duty minus base | Your u_wall − u_far from section 4 |

Placing and stopping work as in Task 1.

**First run: don't touch any key.** This tests your model's duties as they are.

**If it still drifts clearly:** run again and trim during the run with the keys below, then do 3 clean runs (no keys) with the best trim as `--trim0`.

| Key | Effect on the wall-side wheel duty |
|---|---|
| `+` or `=` | +0.01 |
| `-` | −0.01 |
| `]` | +0.05 |
| `[` | −0.05 |
| `q` or space | stop |

Which way to trim: if the robot drifts **away** from the wall, the wall-side wheel is too fast, so lower it (`-`); if it drifts **toward** the wall, raise it (`+`).
The `trim` column of the CSV records every change.
*Why:* the difference between your model's trim and the trim the robot really needs is a result in itself: it shows how exact the Experiment 2 model is.

Example (R6, wall on the left, model duties left 0.673, right 0.60):
```bash
python3 wall_experiment.py manual --robot R6 --wall-side L --base 0.60 --trim0 0.073 --max-time 5 --out ~/exp3_4/wall/R6_T2_run01_20261210
```

### 5.5 Copy the data to the laptop (laptop)

```bash
cd <REPO>
mkdir -p data/raw/db17-<robot>-both-<left motor>-<right motor>
scp -r '<user>@duckie-<robot-lowercase>.local:exp3_4/wall/<ROBOT>_T*_<DATE>' data/raw/db17-<robot>-both-<left motor>-<right motor>/
```
*Why:* the analysis runs on the laptop, and the data goes into the repository with your pull request.
The data folder is named as in Experiment 2, for a run that drives both wheels, and holds one folder per run, named by its run ID.
Also copy the video to the laptop and name it like the run.

## 6. Analysis (laptop)

Run every command from the repository folder `<REPO>`.
Python with `numpy` and `matplotlib` is needed.
The figures go to `results/figures/db17-<robot>-both-<left motor>-<right motor>/`, named after the runs, from which your report includes them, so commit them with the report.

### 6.1 Look at one run

```bash
python scripts/plot_wall_experiment.py data/raw/db17-<robot>-both-<left motor>-<right motor>/<ROBOT>_T1_run01_<DATE>
```
*Why:* a plot of distance against time shows at once whether the run is usable (a smooth curve) or broken (jumps, lost echoes, a start that was not parallel).

### 6.2 Fit the drift model to all runs

```bash
python scripts/drift_fit.py data/raw/db17-<robot>-both-<left motor>-<right motor>/<ROBOT>_T1_run01_<DATE> data/raw/db17-<robot>-both-<left motor>-<right motor>/<ROBOT>_T1_run02_<DATE> data/raw/db17-<robot>-both-<left motor>-<right motor>/<ROBOT>_T1_run03_<DATE> --speed-mps <SPEED_MPS> --wheelbase-m <B_M> --sensor-ahead-m <L_M>
```

Run it again with the three `T2` folders; the figure is named after the runs, so it does not overwrite the `T1` fit.
Every script prints `include in the report as: <path>`: give that path to `\includegraphics` in your report.
A script files each figure under the name of your data folder, such as `db17-r6-both-m11-m12`, found from the run folder you give or the folder above it;
if neither has such a name, it asks for the Duckiebot name, the wheel side, and the motor ids.
`db17` names the Duckiebot model the course uses now, DB17; if another model of robot is used, its identifier replaces `db17` in every folder name.
List every folder by name: PowerShell and Command Prompt don't expand `*` for Python.

*Why:* the fit turns each run's distance curve into one number, the wheel-speed mismatch m, so you can compare runs, tasks and your prediction.
It ignores readings outside the run's stop limits (lost echoes).

Example output (R6, 2026-12-10):
```
run                                            m = dw/w   wR/wL   y(1 m)  y(1.5 m)
R6_T1_run01_20261210/exp1_duty0.60              +0.0365   1.037   +18.3cm    +41.1cm
R6_T2_run01_20261210/exp2_manual                -0.0035   0.996    -1.8cm     -4.0cm
R6_T2_run02_20261210/exp2_manual                -0.0068   0.993    -3.4cm     -7.7cm
```

How to read it: `m` is Δω/ω̄ (positive: the right wheel is faster, the robot turns left); `wR/wL` is the wheel-speed ratio; `y(1 m)` and `y(1.5 m)` are the side drift the fit predicts after 1 m and 1.5 m.
Here Task 2 reduced |m| about 5–10 times, from 3.7 % to 0.4–0.7 %, but did not remove it.

### 6.3 What this session gives the shared report

The report is one for Experiments 3 and 4.
From this session it needs:
- **Section 1, Setup:** the measured r, b, l and speed, and the sensor photo.
- **Section 3, Task 1:** the drift plots, m of each run with its mean and spread, and your prediction from Experiment 2.
- **Section 4, Task 2:** your model duties, the trim you really needed, m of each run, and the reduction compared with Task 1.

Carry these into Experiment 4. The final Task 2 duties become row `F1` of your schedule file (the feedforward), and the remaining Task 2 drift is what the PID has to remove.
The discussion (section 6) is written once, at the end, comparing all three tasks.

## 7. If something goes wrong

| Symptom | Cause and fix |
|---|---|
| The run does not start | The distance is not within 300 ± 10 mm or not steady for 3 s. Hold the robot still and parallel |
| `far` or `near` after under 1 s | The robot was not parallel at the start, or the mismatch is large. Check the start, then keep the run |
| `sensor_lost` (no echo) | The robot turned too far away from square to the wall (the datasheet's beam angle is about 15°). Keep the run; shorten `<MAXT>` |
| `timeout` | The run reached `<MAXT>` seconds: normal for a good Task 2 run on a short track |
| Many readings of 69–85 mm | Ghost echoes from the floor or chassis. The script ignores readings below 100 mm; tilt the sensor up slightly if they are frequent |
| Warning "mapping not verified" | Do step 6 of the [setup manual](manual-initial-setup.md) before trusting left and right |
| The motors don't turn | `sudo systemctl stop cherry` |
