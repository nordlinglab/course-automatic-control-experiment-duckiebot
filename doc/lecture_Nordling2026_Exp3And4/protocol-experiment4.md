---
title: "Experiment 4: Driving Straight with PID Feedback (Task 3 and the Bonus)"
author: "Torbjörn E. M. Nordling"
date: "2026-12-24"
version: "0.1"
license: "CC-BY-4.0"
purpose: "Step-by-step protocol of Experiment 4, the second lab session of Experiments 3 and 4: the schedule file, the simulation, and the commands on the Pi and the laptop for Task 3 and the bonus, each with its reason."
---

# Experiment 4: driving straight with PID feedback (Task 3 and the bonus)

**One report for Experiments 3 and 4.**
This protocol covers the second lab session (Task 3 and the bonus).
It continues directly from Experiment 3, and its data goes into the same report, as the [task description](lecture-task-description.md) states.

**Before this protocol:** the robot must be set up once with the [setup manual](manual-initial-setup.md), and you need your results of [Experiment 3](protocol-experiment3.md): the measured r, b, l, the robot speed and the Task 2 duties.
This file has only the commands of the experiment itself.

Course policy on AI use: as in the [task description](lecture-task-description.md).
Ask about one step at a time, and do each step yourself.

---

## 1. Why this experiment

Experiment 3 showed that feedforward alone (one duty per wheel from a model) leaves a drift: the model is never exact, and the wheels change during a run.
The only way to remove a drift you can't predict is to **measure it and correct it continuously**: feedback.

In Experiment 4 the side ultrasonic sensor becomes the feedback signal.
Every 60 ms the controller compares the measured distance to the wall with the reference d_ref = 300 mm, and a PID turns the error into a steering correction c:
the right wheel duty changes by +c/2 and the left by −c/2 on top of the Task 2 feedforward duties, so a positive c turns the robot to the left. The code picks the sign of c from `wall_side` and the direction of travel: driving backward flips it.

- **Task 3** designs this PID with a course method and shows that the robot stays within ±2 cm of d_ref at one speed.
- **The bonus** makes it work at 3 speeds forward and 3 backward, and while switching between them. That needs two more ideas from the course: **dead-zone compensation** (so that small corrections are not lost in the motors' dead zone) and **gain scheduling** (different gains for different speeds, because the plant changes with speed).

### The plant you design for

From the steering correction c to the measured distance d:

  G(s) = k (l s + v) / (s² (τ s + 1)),  k = r K / b

with wheel radius r, local motor gain K (rad/s per unit duty, the slope of the wheel's static map at the operating point), wheelbase b, sensor distance l ahead of the axle, robot speed v, and motor time constant τ (all from Experiments 2 and 3).

What this means for the design:
- **Two integrators (s²):** a steering error turns into a heading error, which turns into a distance error. P control alone stabilises it only if l > v τ, whatever the gain. You need **D action** (or lead).
- **Integral action** is needed to remove the constant offset that the remaining wheel mismatch causes. Clamping antiwindup is built into the code.
- **The zero at s = −v/l moves with speed**, so gains that work at one speed may not work at another: hence gain scheduling (K_P ∝ ω/K, K_I ∝ ω²/K, K_D ∝ 1/K, where K is the local motor gain at that speed, as in the [task description](lecture-task-description.md)).
- **Backward, v < 0:** the zero moves into the right half-plane (non-minimum phase). Much lower gains are needed: in simulation about ¼ of the forward gains.
- The sample time of 60 ms adds a delay of about T_s/2 = 30 ms, and the median of the last 3 pings one more sample, 60 ms: 1.5 T_s = 90 ms in total; include it in the design.

## 2. What each task does

| Task | What you do | What it shows | Runs |
|---|---|---|---|
| Design (at home) | PID gains for G(s) with root locus or frequency response; simulate | That the design is stable and meets ±2 cm before you touch the robot | — |
| Task 3, start at d_ref | Drive at speed F1 with the PID, starting at 300 mm | The PID holds the robot straight | ≥ 3 |
| Task 3, start offset | Same, starting about 3 cm away from d_ref | The PID brings the robot back to the line | ≥ 3 |
| Bonus: speeds | Each of F1, F2, F3, B1, B2, B3 alone | The gain schedule works at every speed | ≥ 1 each |
| Bonus: switching | Standstill ↔ speed, speed ↔ speed, forward ↔ backward | The robot stays within 3 cm of the line during every change | ≥ 1 each |

**Pass criterion (straight):** within ±2 cm of d_ref over the last 1.5 m of a segment.
**Bonus criterion (switching):** never more than 3 cm from the line during a change.

## 3. Placeholders

| Placeholder | Meaning | Example |
|---|---|---|
| `<ROBOT>` | Robot name | `R6` |
| `<DATE>` | Date of the session, `YYYYMMDD` | `20261224` |
| `<NN>` | Run number, two digits | `01` |
| `<user>` | Login user on the Pi | `duck` |
| `<robot>`, `<robot-lowercase>` | Robot name in lower case, as in the data folder and the hostname `duckie-<robot-lowercase>` | `r6` |
| `<left motor>`, `<right motor>` | Numbers written on the left and right motors, as in Experiment 2 | `m11`, `m12` |
| `<robot-ip>` | IP address of the Pi, only if `duckie-<robot-lowercase>.local` does not connect ([setup manual](manual-initial-setup.md), step 1) | |
| `<REPO>` | Your clone of the repository on the laptop | |
| `<SEC>` | Seconds per segment: usable track length ÷ speed. Must be long enough for the last 1.5 m | `8` on a 3 m track, `3` on a 1.2 m track |
| `<R_M>` | Wheel radius r in m | `0.033` |
| `<LAST_M>` | Metres at the end of a segment that are checked; 1.5, or less on a short track | `1.5` |

## 4. Your schedule file

Everything robot-specific is in **one JSON file**, `schedule_<ROBOT>.json`. The program reads all numbers from it; you never edit the Python code.
Start from the example and replace every number with your own:

```bash
cd <REPO>
cp scripts/pi/schedule_R6_example.json scripts/pi/schedule_<ROBOT>.json
```

| Field | Meaning | Where it comes from |
|---|---|---|
| `robot`, `wall_side` | Robot name; `L` or `R`, side of the sensor and the wall | Your robot |
| `d_ref_m` | Reference distance, m | 0.30 |
| `dt` | Sample time, s | 0.06 (one ping) |
| `stop_time` | Seconds at duty 0 before reversing | 0.5 |
| `dead_zone` | Start duty of each wheel and direction (`left_forward`, …) | Experiment 2 |
| `rows[].name` | `F1`–`F3` forward, `B1`–`B3` backward | — |
| `rows[].speed` | Mean wheel speed ω̄ in rad/s, signed (negative backward) | Experiment 2 model at the row's duties |
| `rows[].duty_left`, `duty_right` | Feedforward duties, signed | Experiment 3 Task 2 (F1); your model for the other rows |
| `rows[].kp`, `ki`, `kd` | PID gains, duty per metre of error | Your design |
| `sim` | Robot model for `--simulate` only: `wheel_radius`, `wheelbase`, `sensor_ahead`, `tau`, `noise_mm`, gain and dead zone per wheel | Experiments 2 and 3 |

For **Task 3** only row `F1` is used. For the **bonus**: 6 speeds, each at least 1.25 × the one before; the slower wheel's duty at the fastest speed ≤ 0.85; both duties at the slowest speed ≥ dead zone + 0.1.

## 5. Before the session (at home, on the laptop)

### 5.1 Design the PID

With your r, b, l, K, τ and v, design K_P, K_I, K_D for G(s) with a course method (root locus, or Bode with a phase margin of at least 45°). Include the 90 ms delay.
Put the gains into row `F1` of your schedule.
*Why:* the design must be done and justified before the session; the hour in the lab is for testing it on the robot, not for guessing gains.

### 5.2 Simulate it

Run from `<REPO>`:

```bash
python scripts/pi/straight_line_pi.py --schedule scripts/pi/schedule_<ROBOT>.json --sequence F1:<SEC> --simulate --sim-offset-mm 30 --label T3_sim --out build/sim/<ROBOT>_T3_sim
```

| Option | Meaning | Why |
|---|---|---|
| `--schedule` | Your schedule file | Your robot's numbers and gains |
| `--sequence F1:<SEC>` | Drive row F1 for `<SEC>` seconds | One segment at one speed = Task 3 |
| `--simulate` | Simulated robot and wall with 3 mm sensor noise, no hardware | Test the design safely |
| `--sim-offset-mm 30` | Start 30 mm away from d_ref | Shows whether the PID brings the robot back |
| `--label`, `--out` | Name and folder of the run | The CSV and meta file go there |

Then check it against the pass criterion (use the CSV name that the run printed):

```bash
python scripts/check_run.py build/sim/<ROBOT>_T3_sim/<run_id>.csv --wheel-radius-m <R_M> --last-m <LAST_M>
```

Expected output of a good design:
```
straight: within +-20 mm of 300 mm over the last 1.5 m of each segment
  seg 0  F1: 2.98 m, worst   9.9 mm -> PASS
```
It also writes a PDF with distance and duties against time: for a robot run to `results/figures/db17-<robot>-both-<left motor>-<right motor>/<run_id>.pdf`, and for a simulated run to `build/figures/sim/<run_id>.pdf`, because only figures of the report go to `results/`.
If neither the CSV's folder nor the folder above it has such a name, the script asks for the Duckiebot name, the wheel side, and the motor ids.
`db17` names the Duckiebot model the course uses now, DB17; if another model of robot is used, its identifier replaces `db17` in every folder name.
It prints `include in the report as: <path>`: give that path to `\includegraphics` in your report.
If the simulation fails, change the design, not the criterion.
*Why:* the simulation uses the same controller code as the robot, so a design that fails here will fail on the robot.

**Bonus:** simulate each row alone (`--sequence B1:<SEC>`, …) and each switching sequence of section 6.4. Design the backward rows separately (much lower gains).

## 6. In the lab

### 6.1 Start of the session

On the laptop, copy your latest schedule file to the robot:
```bash
cd <REPO>
scp scripts/pi/schedule_<ROBOT>.json <user>@duckie-<robot-lowercase>.local:exp3_4/
```
*Why:* the robot runs with the file on the Pi; if you changed gains at home, the Pi must get the new file.

On the Pi:
```bash
ssh <user>@duckie-<robot-lowercase>.local
sudo systemctl stop cherry
cd ~/exp3_4
python3 straight_line_pi.py --schedule schedule_<ROBOT>.json --sequence F1:<SEC> --simulate
```
*Why:* `systemctl stop cherry` frees the motors. The simulated run on the Pi checks the schedule file and the software in 10 seconds, before the robot moves. It must end with `ended: done`.

### 6.2 Task 3 from d_ref (at least 3 runs)

```bash
python3 straight_line_pi.py --schedule schedule_<ROBOT>.json --sequence F1:<SEC> --label T3_run<NN> --out ~/exp3_4/straight/<ROBOT>_T3_run<NN>_<DATE>
```

How a run goes:
1. Hold the robot parallel to the wall, sensor face 300 mm from it.
2. After 3 s steady within 300 ± 10 mm, it starts by itself: let go.
3. It stops at the end of the sequence (`ended: done`), below 150 mm or above 450 mm (`near`, `far`), after 8 pings in a row without an echo (`sensor_lost`), or when you press `q` or space (`operator`).

The run writes `<run_id>.csv` and `<run_id>_meta.json` into the `--out` folder. The CSV holds per sample: time, segment, target, raw and filtered distance, both duties, both feedforward duties, the correction, and the LED state.

### 6.3 Task 3 from an offset (at least 3 runs)

```bash
python3 straight_line_pi.py --schedule schedule_<ROBOT>.json --sequence F1:<SEC> --manual-start --label T3off_run<NN> --out ~/exp3_4/straight/<ROBOT>_T3off_run<NN>_<DATE>
```
Place the robot about 330 mm from the wall and press **Enter**.
*Why `--manual-start`:* the automatic start only accepts d_ref ± 10 mm; with Enter you choose the start distance. This test shows the PID's response to an initial error, the closest thing to a step response you get on the robot.

### 6.4 Bonus

Same command as Task 3, with another `--sequence` and `--label`. Each item is `NAME:SECONDS`; `0` means standstill.

| Test | `--sequence` | What it shows |
|---|---|---|
| One speed (each of the 6) | `F2:<SEC>`, `F3:<SEC>`, `B1:<SEC>`, `B2:<SEC>`, `B3:<SEC>` | Gains and feedforward of that row |
| Standstill → speed → standstill | `0:1 F1:<SEC> 0:2` | Start and stop without a swerve |
| Two forward speeds, both ways | `F1:<SEC> F2:<SEC> F1:<SEC>` | Switching between rows of the schedule |
| Two backward speeds, both ways | `B1:<SEC> B2:<SEC> B1:<SEC>` | The same, backward (non-minimum phase) |
| Forward → backward → forward | `F1:<SEC> 0:1 B1:<SEC> 0:1 F1:<SEC>` | Reversing: the sign change of the plant |
| Full sequence | `0:1 F1:<SEC> F3:<SEC> F2:<SEC> B2:<SEC> B1:<SEC> B3:<SEC> F3:<SEC> 0:1` | Everything at once; needs a long track |

Example:
```bash
python3 straight_line_pi.py --schedule schedule_<ROBOT>.json --sequence F1:<SEC> 0:1 B1:<SEC> 0:1 F1:<SEC> --label SW4_run01 --out ~/exp3_4/straight/<ROBOT>_SW4_run01_<DATE>
```

**Track length:** at about 0.38 m/s, 8 s covers 3 m. On a short track, use shorter segments (`<SEC>`) and `--last-m` below 1.5 in the check, and say so in the report.

**Video sync LED (optional):** if the sensor Echo is moved to GPIO26, add `--echo 26 --led-pin 21`: the green LED then lights for 0.3 s at the start of every segment, so a video can be synchronised with the log.

### 6.5 Copy the data to the laptop

```bash
cd <REPO>
mkdir -p data/raw/db17-<robot>-both-<left motor>-<right motor>
scp -r '<user>@duckie-<robot-lowercase>.local:exp3_4/straight/<ROBOT>_*_<DATE>' data/raw/db17-<robot>-both-<left motor>-<right motor>/
```

This is the data folder of Experiment 3, which holds one folder per run, named by its run ID.

## 7. Analysis (laptop)

For each run, from `<REPO>`:

```bash
python scripts/check_run.py data/raw/db17-<robot>-both-<left motor>-<right motor>/<ROBOT>_T3_run01_<DATE>/<run_id>.csv --wheel-radius-m <R_M> --last-m <LAST_M>
```

| Option | Meaning |
|---|---|
| `--wheel-radius-m` | r, to turn the wheel speed of each row into distance travelled |
| `--speed-mps` | Instead of r: the speed measured from the video |
| `--last-m` | Length at the end of each segment that must be within the band (default 1.5) |
| `--tol-mm` | Half-width of the band (default 20) |
| `--settle-s` | Window after a switch in which the largest deviation is reported (default 2) |

It prints PASS or FAIL for every segment, and for every switch the largest deviation in the 2 s after the change, to compare with the 3 cm limit.
*Why:* the same check for every group makes the pass criterion objective; the PDF is the figure for the report.

**What this session gives the shared report:**
- **Section 2, Model:** G(s) with your numbers (from Experiments 2 and 3).
- **Section 5, Task 3:** the design (method, requirements, root locus or Bode, margins), the simulation against the robot, PASS/FAIL of every run, and every iteration.
- **Section 7, Bonus:** the schedule table, the dead-zone compensation, and the deviation at every switch.

The discussion (section 6) then compares Tasks 1, 2 and 3 in one place: open loop, feedforward and feedback on the same robot.

## 8. If something goes wrong

| Symptom | Cause and fix |
|---|---|
| The robot steers **into** the wall at once | The sign is wrong: check `wall_side` in the schedule and the motor mapping (setup step 6) |
| It oscillates with growing swings | Gains too high, or too little D. Lower K_P, raise K_D; check the design with the 90 ms delay |
| It stays parallel but at an offset | K_I too low, or zero. Raise K_I |
| Backward is unstable but forward is fine | Backward gains too high: start from ¼ of the forward gains |
| `ended: sensor_lost` | No echo for 8 pings in a row: the robot turned too far from square to the wall. Lower the gains |
| `ended: near` or `ended: far` | The robot left the 150–450 mm band. Check the start and the gains |
| `ended: operator` | You pressed `q` or space |
| `ended: spun_out` | Simulation only: the simulated robot turned away. Fix the design |
| `ModuleNotFoundError: numpy` | `source ~/duckie-venv/bin/activate` (setup step 3) |
| `FileNotFoundError: schedule_<ROBOT>.json` | Copy it to `~/exp3_4` (section 6.1) |
