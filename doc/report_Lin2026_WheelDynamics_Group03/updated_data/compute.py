"""Exp 2 fallback (approved by the TA): average the wheel models of other groups' wheels.

Part 1, step responses (E2, C_b060p040: 0 -> 0.6 -> 1.0 -> 0.6 -> 0):
  for each trial and each duty step, the steady speed before and after the step
  (median of the last 1 s before the next step), the gain K = d(omega)/d(u), and the
  time constant tau = time to reach 63.2 % of the change (first-order model).
Part 2, dead zone (E1, A_sweep_forward / A_sweep_backward, |duty| 0.10 -> 0.36 -> 0.10):
  the start duty u_dz (first rising level at which the wheel turns) and the stop duty
  (first falling level at which it is at rest again), computed with the course's own
  functions (level_speeds, start_stop_duties, rest_threshold), as in plot_case_study_csme2026.py.
Part 3, the simplest linear model with dead zone of Exp 3/4: K_dz = omega(0.6) / (0.6 - u_dz).

Each quantity is averaged over trials per wheel, then over wheels per side.

Run from the repository folder, after scripts/process_raw.py on each folder:
    python doc/report_Lin2026_WheelDynamics_Group03/updated_data/compute.py
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "scripts")
from duckiebot_analysis.analysis.case_study import (  # noqa: E402
    LEVEL_LAST_S,
    load_traces,
    rest_speeds,
    rest_threshold,
)
from duckiebot_analysis.analysis.step_response import (  # noqa: E402
    level_speeds,
    start_stop_duties,
)

PROCESSED = Path("data/processed")
# Wheels whose runs have no warning in their quality.md:
# db17-r8-right-m16 is left out (E2 run: "imprecise LED timing"), and the backward sweep
# of db17-r5-left-m9 is left out of the dead zone (warning: angle scatter, k = 10.4).
FOLDERS = {
    "left": ["db17-r1-left-m1", "db17-r5-left-m9"],
    "right": ["db17-r1-right-m2", "db17-r5-right-m10"],
}
EXCLUDE_SWEEP = {("db17-r5-left-m9", "backward")}
STEPS = {"0->0.6": (0.0, 0.6), "0.6->1.0": (0.6, 1.0), "1.0->0.6": (1.0, 0.6), "0.6->0": (0.6, 0.0)}


def label(folder):
    """db17-r5-left-m9 -> R5-L-m9, as the Pi names the runs."""
    _, robot, side, motor = folder.split("-")
    return f"{robot.upper()}-{side[0].upper()}-{motor}"


def step_numbers(d):
    """Return {step name: (omega_before, omega_after, K, tau_s)} for one E2 trial."""
    d = d[d.usable & d.u.notna() & d.omega_rad_s.notna()].sort_values("t_trial_s")
    t, u, w = d.t_trial_s.to_numpy(), d.u.to_numpy(), d.omega_rad_s.to_numpy()
    change = np.flatnonzero(np.abs(np.diff(u)) > 1e-3) + 1
    edges = [t[i] for i in change]
    out = {}
    for k, i in enumerate(change):
        ua, ub = round(u[i - 1], 1), round(u[i], 1)
        name = next((n for n, s in STEPS.items() if s == (ua, ub)), None)
        if name is None:
            continue
        t0 = t[i]
        t_prev = edges[k - 1] if k > 0 else t[0]
        t_next = edges[k + 1] if k + 1 < len(edges) else t[-1]
        before = np.median(w[(t >= max(t_prev, t0 - 1.0)) & (t < t0)])
        after = np.median(w[(t >= t_next - 1.0) & (t < t_next)])
        dw = after - before
        K = dw / (ub - ua)
        # first time the speed passes 63.2 % of the change, on a 5-frame moving median
        win = (t >= t0) & (t < t_next)
        tw, ww = t[win], w[win]
        if len(ww) >= 5:
            ww = np.array([np.median(ww[max(0, j - 2): j + 3]) for j in range(len(ww))])
        target = before + 0.632 * dw
        hit = np.flatnonzero((ww - target) * np.sign(dw) >= 0)
        tau = tw[hit[0]] - t0 if len(hit) else np.nan
        out[name] = (before, after, K, tau)
    return out


def first_command(trace):
    """Time of the first nonzero duty of a trial."""
    i = np.flatnonzero(np.nan_to_num(trace.u_cmd) != 0)
    return trace.t[i[0]] if len(i) else np.nan


def dead_zone(folder):
    """Return {direction: (start duty, stop duty)} of one wheel, and the rest threshold."""
    traces = {}
    for path in sorted((PROCESSED / folder).glob("*.parquet")):
        if path.name != "trials.parquet":
            traces |= load_traces(path)
    lab = label(folder)
    sweeps = {
        d: [tr for n, tr in traces.items() if n.startswith(f"{lab}_A_sweep_{d}_010to036by020_rep01_")]
        for d in ("forward", "backward")
    }
    e2 = [tr for n, tr in traces.items() if n.startswith(f"{lab}_C_b060p040_rep")]
    noise = np.concatenate([rest_speeds(tr, first_command(tr)) for tr in e2 + sweeps["forward"]
                            + sweeps["backward"]])
    omega_min = rest_threshold(noise)
    out = {}
    for d, found in sweeps.items():
        if len(found) != 1 or (folder, d) in EXCLUDE_SWEEP:
            continue
        tr = found[0]
        lv = level_speeds(tr.t, tr.omega, tr.u_cmd, LEVEL_LAST_S, min_hold_s=1.5)
        out[d] = start_stop_duties(lv, omega_min)
    return out, omega_min


def main():
    rows = []
    for side, folders in FOLDERS.items():
        for folder in folders:
            runs = sorted((PROCESSED / folder).glob("*_C_b060p040_rep01-03_*.parquet"))
            if len(runs) != 1:
                sys.exit(f"{folder}: expected one processed C_b060p040 run, found {len(runs)}; "
                         f"run scripts/process_raw.py data/raw/{folder} first")
            p = pq.read_table(runs[0]).to_pandas()
            for trial in p.trial.dropna().unique():
                for step, (wb, wa, K, tau) in step_numbers(p[p.trial == trial]).items():
                    rows.append((side, folder, trial[-15:], step, wb, wa, K, tau))

    print("PART 1. Step responses (E2), per trial")
    print(f"{'side':5} {'folder':18} {'trial':16} {'step':9} {'w_before':>9} {'w_after':>8} "
          f"{'K':>7} {'tau_ms':>7}")
    for side, folder, trial, step, wb, wa, K, tau in rows:
        print(f"{side:5} {folder:18} {trial:16} {step:9} {wb:9.2f} {wa:8.2f} {K:7.2f} {tau*1e3:7.0f}")

    print("\nMean over trials, then over wheels (rad/s, rad/s per unit duty, ms):")
    print(f"{'side':5} {'step':9} {'w_after':>8} {'K':>7} {'tau_ms':>7}  wheels")
    w06 = {}
    for side in FOLDERS:
        for step in STEPS:
            per_wheel = []
            for folder in FOLDERS[side]:
                r = [x for x in rows if x[1] == folder and x[3] == step]
                if r:
                    per_wheel.append(np.nanmean([[x[5], x[6], x[7]] for x in r], axis=0))
            if per_wheel:
                wa, K, tau = np.nanmean(per_wheel, axis=0)
                print(f"{side:5} {step:9} {wa:8.2f} {K:7.2f} {tau*1e3:7.0f}  {len(per_wheel)}")
                if step == "0->0.6":
                    w06[side] = wa

    print("\nPART 2. Dead zone from the sweeps (E1), per wheel (|duty|; rest threshold in rad/s)")
    print(f"{'side':5} {'folder':18} {'omega_min':>9} {'fwd_start':>9} {'fwd_stop':>9} "
          f"{'bwd_start':>9} {'bwd_stop':>9}")
    dz = {}
    for side, folders in FOLDERS.items():
        for folder in folders:
            res, omega_min = dead_zone(folder)
            dz[folder] = res
            cells = [f"{res[d][i]:9.2f}" if d in res else f"{'excl.':>9}"
                     for d in ("forward", "backward") for i in (0, 1)]
            print(f"{side:5} {folder:18} {omega_min:9.2f} " + " ".join(cells))

    print("\nMean over wheels (|duty|):")
    print(f"{'side':5} {'fwd_start':>9} {'fwd_stop':>9} {'bwd_start':>9} {'bwd_stop':>9}  wheels(fwd/bwd)")
    udz = {}
    for side, folders in FOLDERS.items():
        means, counts = [], []
        for d in ("forward", "backward"):
            vals = [dz[f][d] for f in folders if d in dz[f]]
            means += list(np.nanmean(vals, axis=0)) if vals else [np.nan, np.nan]
            counts.append(len(vals))
        udz[side] = means[0]
        print(f"{side:5} " + " ".join(f"{m:9.2f}" for m in means) + f"  {counts[0]}/{counts[1]}")

    print("\nPART 3. Simplest linear model with dead zone (Exp 3/4, forward): "
          "K_dz = omega(0.6) / (0.6 - u_dz)")
    print(f"{'side':5} {'omega(0.6)':>10} {'u_dz':>6} {'K_dz':>7}")
    for side in FOLDERS:
        print(f"{side:5} {w06[side]:10.2f} {udz[side]:6.2f} {w06[side] / (0.6 - udz[side]):7.2f}")


if __name__ == "__main__":
    main()
