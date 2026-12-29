"""Offset start of Task 3: three robot runs against the course simulator (Group 08, R1).

The simulator uses schedule_R1.json with the forward wheel gains scaled so that the
simulated robot drives at the measured 0.275 m/s. Grey: five runs with 3 mm sensor
noise. Dashed: one run without noise, the prediction of the model.

Run from the repository folder:
  .venv/Scripts/python.exe doc/report_Teh2026_StraightLine_Group08/plot_offset_comparison.py
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

V, R = 0.275, 0.034
DATA = Path("data/raw/db17-r1-both-m1-m2")
SIM = Path("build/sim/offset_comparison")


def load(path):
    with open(path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["t_s"]) >= 0 and r["d_mm"]]
    return [float(r["t_s"]) for r in rows], [float(r["d_mm"]) for r in rows]


def simulate(name, noise_mm, seed):
    cfg = json.loads(Path("scripts/pi/schedule_R1.json").read_text(encoding="utf-8"))
    for wheel in ("left_forward", "right_forward"):
        cfg["sim"][wheel]["gain"] *= V / (R * cfg["rows"][0]["speed"])
    cfg["sim"]["noise_mm"] = noise_mm
    out = SIM / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    schedule = out / "schedule.json"
    schedule.write_text(json.dumps(cfg))
    subprocess.run(
        [sys.executable, "scripts/pi/straight_line_pi.py", "--schedule", str(schedule),
         "--sequence", "F1:10", "--simulate", "--sim-offset-mm", "36", "--seed", str(seed),
         "--label", name, "--out", str(out)], check=True, capture_output=True)
    return load(next(out.glob("*.csv")))


fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.axhspan(280, 320, color="tab:green", alpha=0.13, label=r"300 $\pm$ 20 mm")
for seed in range(1, 6):
    ax.plot(*simulate(f"noise_{seed}", 3.0, seed), color="0.65", lw=0.8,
            label="simulated, with noise" if seed == 1 else None)
for run, color in (("01", "tab:blue"), ("02", "tab:orange"), ("03", "tab:red")):
    path = next((DATA / f"R1_T3off_run{run}_20261224").glob("*.csv"))
    ax.plot(*load(path), color=color, lw=1.2, label=f"robot, offset run {run}")
ax.plot(*simulate("no_noise", 0.0, 1), "k--", lw=1.4, label="simulated, no noise")
ax.set(xlim=(0, 10), ylim=(275, 345), xlabel="time (s)", ylabel="distance to the wall (mm)")
ax.legend(fontsize=6.5, ncol=2, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
out = Path("results/figures/db17-r1-both-m1-m2/offset_comparison.pdf")
fig.savefig(out)
print("wrote", out)
