"""Copy the Experiment 3 runs of Group 08 without their false short echoes.

In Task 1 (all runs) and Task 2 run 01 the sensor often read 159-239 mm while the
robot was about 290 mm or more from the wall. drift_fit.py keeps readings between
150 and 450 mm, so these false readings would spoil its fit. In these four runs the
robot never came closer than 280 mm, so every raw reading below 250 mm is false and
is dropped; d_mm, which the median filter had mixed with them, is replaced by the raw
reading. The raw data stay unchanged; the copies go to build/clean/.

Run from the repository folder: python doc/report_Group08_Exp3And4/clean_exp3_runs.py
"""
import csv
import shutil
from pathlib import Path

NAME = "db17-r1-both-m1-m2"
RUNS = ["R1_T1_run01", "R1_T1_run02", "R1_T1_run03", "R1_T2_run01"]
LIMIT_MM = 250.0

for run in RUNS:
    src = Path("data/raw") / NAME / f"{run}_20261216"
    dst = Path("build/clean") / NAME / src.name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "meta.json", dst)
    for path in src.glob("*.csv"):
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            fields, rows = reader.fieldnames, list(reader)
        kept, dropped = [], 0
        for r in rows:
            if r["d_raw_mm"]:
                if float(r["d_raw_mm"]) < LIMIT_MM:
                    dropped += 1
                    continue
                r["d_mm"] = r["d_raw_mm"]
            kept.append(r)
        with open(dst / path.name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fields, lineterminator="\n")
            w.writeheader()
            w.writerows(kept)
        print(f"{src.name}: dropped {dropped} of {len(rows)} rows -> {dst}")
