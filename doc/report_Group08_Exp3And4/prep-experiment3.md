# Experiment 3: preparation of Group 08 (robot R1)

Worked out before the lab, following section 4 of `doc/lecture_Nordling2026_Exp3And4/protocol-experiment3.md`.

## Wheel models from Experiment 2

Source: branch `group08-report`, `doc/report_Lee2026_WheelDynamics_Group08/` (`results.tex` for the left wheel, `results-compare.tex` for the right wheel).
Measured on the stand with the wheels in the air, forward direction.

| Wheel | Motor | Start duty u_dz | ω(0.6) [rad/s] | K = ω(0.6)/(0.6 − u_dz) [rad/s per unit duty] |
|---|---|---|---|---|
| Left | m1 | 0.32 | 18.5 | 66.1 |
| Right | m2 | 0.28 | 17.1 | 53.4 |

## Task 1 prediction (both wheels at duty 0.6)

- ω̄ = (18.5 + 17.1)/2 = 17.8 rad/s
- m = (ω_R − ω_L)/ω̄ = −0.0787: the left wheel is faster, so the robot **curves right**
- y = m·x²/(2b) = −0.393·x² m with b = 0.10 m (placeholder, **redo with the measured b**), so y(1 m) ≈ −39 cm
- The robot leaves the ±150 mm stop band after about 0.6 m: expect short runs that end in `near`

## Task 2 duties

- Wall side: **R** (the Task 1 curve goes toward the wall, so the sensor keeps its echo)
- Far wheel: left (u_far = 0.60); wall-side wheel: right
- u_wall = u_dz,R + (K_L/K_R)(u_far − u_dz,L) = 0.32 + (66.07/53.44)(0.60 − 0.28) = 0.716
- `<BASE>` = 0.60, `<TRIM>` = 0.116; both wheels should turn at about 21.1 rad/s (faster than in Task 1, so measure the speed again)

```bash
python3 wall_experiment.py manual --robot R1 --wall-side R --base 0.60 --trim0 0.116 --max-time <MAXT> --out ~/exp3_4/wall/R1_T2_run01_<DATE>
```

## To do in the lab

- [ ] Measure r, b, l; photograph the sensor mounting; note the floor, wall material and power-bank charge
- [ ] Recompute y(1 m) with the measured b
- [ ] Set `<MAXT>` = track length ÷ speed + 1 s
- [ ] Data folder: `data/raw/db17-r1-both-m1-m2/`
