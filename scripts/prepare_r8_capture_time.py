"""Make working copies of Group 04's frame tables on capture time.

Use the submitted raw motor folder as input. Run the course processor on
the resulting motor folder. The submitted playback timestamps stay intact.
"""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def capture_frame_table(path, anchors):
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"duckiebot"])
    tick = float(Fraction(meta["time_base"]))
    pts = table["pts"].to_numpy()
    elapsed = (pts - pts[0]) * tick / 8
    if anchors is not None:
        measured, calibrated = anchors
        corrected = np.interp(elapsed, measured, calibrated)
        before = elapsed < measured[0]
        after = elapsed > measured[-1]
        corrected[before] = elapsed[before] + calibrated[0] - measured[0]
        corrected[after] = elapsed[after] + calibrated[-1] - measured[-1]
        elapsed = corrected
    timestamps = np.rint(elapsed / tick).astype(np.int64) + pts[0]
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"Capture timestamps must strictly increase: {path.name}")
    index = table.schema.get_field_index("pts")
    return table.set_column(index, table.schema.field(index), pa.array(timestamps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="submitted motor folder")
    parser.add_argument("output", type=Path, help="new working motor folder")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        parser.error("output must be a new folder outside the submitted motor folder")
    sweep, = (source / "frames").glob("R8-R-m16_A_sweep_dense_*.parquet")
    step, = (source / "frames").glob("R8-R-m16_C_*.parquet")
    calibration = Path(__file__).with_name("r8_e1_led_clock.csv")
    with calibration.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    measured, corrected = (np.array([float(row[key]) for row in rows])
                           for key in ("video_nominal_s", "calibrated_s"))
    if len(rows) != 108 or not all(np.all(np.diff(x) > 0) for x in (measured, corrected)):
        raise ValueError("Expected the 108 ordered E1 calibration anchors")
    tables = {
        sweep.name: capture_frame_table(sweep, (measured, corrected)),
        step.name: capture_frame_table(step, None),
    }
    shutil.copytree(source, output)
    for name, table in tables.items():
        pq.write_table(table, output / "frames" / name, compression="zstd")


if __name__ == "__main__":
    main()
