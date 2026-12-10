"""Exp 2 fallback (approved by the TA): average the step responses of other groups' wheels.

For each motor folder and each E2 trial (C_b060p040: 0 -> 0.6 -> 1.0 -> 0.6 -> 0),
it reads the processed frames, finds each duty step from the u column, and estimates
  - steady speed before and after the step (median of the last 1 s before the next step),
  - gain K = d(omega) / d(u),
  - time constant tau = time to reach 63.2 % of the change (first-order model).
Then it averages over trials per wheel, and over wheels per side.

Run from the repository folder, after scripts/process_raw.py on each folder:
    python ../average_other_groups.py
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PROCESSED = Path("data/processed")
# Wheels without warnings on their E2 (C_b060p040) run, from each folder's quality.md.
# db17-r8-right-m16 is left out: its E2 run has an "imprecise LED timing" warning.
FOLDERS = {
    "left": ["db17-r1-left-m1", "db17-r5-left-m9"],
    "right": ["db17-r1-right-m2", "db17-r5-right-m10"],
}
STEPS = {"0->0.6": (0.0, 0.6), "0.6->1.0": (0.6, 1.0), "1.0->0.6": (1.0, 0.6), "0.6->0": (0.6, 0.0)}


def step_numbers(d):
    """Return {step name: (omega_before, omega_after, K, tau_s)} for one trial."""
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

    print(f"{'side':5} {'folder':18} {'trial':16} {'step':9} {'w_before':>9} {'w_after':>8} "
          f"{'K':>7} {'tau_ms':>7}")
    for side, folder, trial, step, wb, wa, K, tau in rows:
        print(f"{side:5} {folder:18} {trial:16} {step:9} {wb:9.2f} {wa:8.2f} {K:7.2f} {tau*1e3:7.0f}")

    print("\nMean over trials, then over wheels (rad/s, rad/s per unit duty, ms):")
    print(f"{'side':5} {'step':9} {'w_after':>8} {'K':>7} {'tau_ms':>7}  wheels")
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


if __name__ == "__main__":
    main()
