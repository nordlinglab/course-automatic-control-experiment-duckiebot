# SPDX-FileCopyrightText: 2026 Group 03 (R3), Automatic Control, NCKU
# SPDX-License-Identifier: Apache-2.0
"""Every number, table and extra figure of the report on Experiments 3 and 4.

The pass criteria and the drift fits come from the course scripts themselves:
this file imports scripts/check_run.py and scripts/drift_fit.py and calls their
functions, so its verdicts are the official ones. What it adds is marked
"group analysis" below: the margins of the two designs, the linear prediction,
the simulated runs, and the replay fit of the backward steering gain.

Run from the repository root:

    python doc/report_Lin2026_StraightLine_Group03/compute.py

Reads   data/raw/db17-r3-both-m5-m6/ (never writes there)
Writes  results/tables/straightline-r3-*.csv, straightline-r3-*.tex and
        results-straightline-r3.tex, and
        results/figures/db17-r3-both-m5-m6/fig-*.pdf
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import check_run  # noqa: E402
import drift_fit  # noqa: E402
from duckiebot_analysis.control.straight_line import (  # noqa: E402
    PID,
    OperatingPoint,
    StraightLineController,
    WheelMap,
    correction_limit,
)
from duckiebot_analysis.control.straight_line_sim import (  # noqa: E402
    RobotParameters,
    simulate,
)

DATA = ROOT / "data" / "raw" / "db17-r3-both-m5-m6"
FIGURES = ROOT / "results" / "figures" / DATA.name
TABLES = ROOT / "results" / "tables"
TAG = "r3"

# ------------------------------------------------ measured by hand in the lab
R_M, B_M, L_M, D_REF = 0.034, 0.10, 0.07, 300.0
SPEED_LOW, SPEED_HIGH = 0.72 / 2.9, 0.93 / 3.0  # F1 duties: T2L_run06, T2L_run07
SPEED_F2 = 0.97 / 2.5  # F2ol_run02
# ------------------------------------------------ Experiment 2, averaged R1/R5
# doc/report_Lin2026_WheelDynamics_Group03/updated_data/results.txt (PR 6)
W06 = {"L": 17.94, "R": 17.00}
UDZ = {"L": 0.31, "R": 0.27}
K_LOCAL = {"L": 21.24, "R": 20.69}
K_DZ = {s: W06[s] / (0.6 - UDZ[s]) for s in "LR"}
# ------------------------------------------------ the design model
K_DESIGN, TAU, DELAY = 3.6, 0.08, 0.09
DESIGNS = {"1": (3.1, 0.8, 1.5), "2": (5.6, 2.1, 2.1)}

macros: dict[str, str] = {}


def put(name: str, value: float | str, decimals: int = 1) -> None:
    if name in macros:
        raise ValueError(f"macro {name} written twice")
    if isinstance(value, str):
        macros[name] = value
        return
    if not np.isfinite(value):
        raise ValueError(f"macro {name} is not finite")
    text = f"{value:.{decimals}f}"
    macros[name] = text[1:] if float(text) == 0 and text[0] == "-" else text


def run_name(folder: Path) -> str:
    """R3_T3_run05_20261224 -> T3_run05."""
    return "_".join(folder.name.split("_")[1:-1])


# ==================================================================== Tasks 1, 2


def open_loop() -> list[dict]:
    """Official drift fit of every run of wall_experiment.py with data."""
    out = []
    for folder in sorted(DATA.iterdir()):
        meta_path = folder / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        l_m = -L_M if folder.name.endswith("20261217") else L_M
        row = {"run": run_name(folder), "date": folder.name[-8:], "l": l_m}
        files = [*folder.glob("exp1_duty*.csv"), *folder.glob("exp2_manual.csv")]
        if not files:
            out.append({**row, "reason": "no data"})
            continue
        t, d = drift_fit.load(files[0])
        first = next(r for r in csv.DictReader(open(files[0], newline="")) if r["event"] == "")
        rec = next(iter(meta["runs"].values()))
        row |= {
            "duty_left": float(first["duty_left"]),
            "duty_right": float(first["duty_right"]),
            "reason": rec["reason"],
            "duration": rec["duration_s"],
            "last": rec["last_distance_mm"],
            "n": len(t),
            "dmin": d.min(),
            "dmax": d.max(),
        }
        # The wall was on the left in every run; meta.json of T1_*, T2_* and
        # test01 says R, the wrong setting they were made to diagnose.
        for key, v in (("m", SPEED_HIGH), ("m_low", SPEED_LOW)):
            x = v * t
            keep = x <= 2.0
            d0, m = drift_fit.fit_drift(x[keep], d[keep] / 1000, 1, B_M, l_m)
            row[key] = m
            if key == "m":
                model = d0 - m * (x**2 / (2 * B_M) + l_m * x / B_M)
                row["rms"] = 1000 * np.sqrt(np.mean((d / 1000 - model)[keep] ** 2))
                row["psi_end"] = m * x[-1] / B_M
        # Group analysis: the same official fit without the ghost echoes below
        # 200 mm, the limit --min-valid-mm of the closed-loop runs. Only
        # T2L_run05 and T2L_run06 have any.
        t, d = drift_fit.load(files[0], near_mm=200.0)
        row["ghosts"] = row["n"] - len(t)
        for key, v in (("mc", SPEED_HIGH), ("mc_low", SPEED_LOW)):
            row[key] = drift_fit.fit_drift(v * t, d / 1000, 1, B_M, l_m)[1]
        out.append(row)
    return out


def task12(rows: list[dict]) -> None:
    by = {r["run"]: r for r in rows}
    t1 = [by[f"T1L_run0{i}"] for i in (1, 2, 3)]
    clean = [by[f"T2L_run0{i}"] for i in (3, 5, 6, 7)]
    for r in t1 + [by[f"T2L_run0{i}"] for i in (1, 2, 3, 5, 6, 7)]:
        n = r["run"].replace("_", "")
        put(f"{n}M", 100 * r["m"])
        put(f"{n}MLow", 100 * r["m_low"])
        put(f"{n}Time", r["duration"])
        put(f"{n}Last", r["last"], 0)
        put(f"{n}Clean", 100 * r["mc"])
        put(f"{n}Ghosts", str(r["ghosts"]))
    for key, tag in (("m", ""), ("m_low", "Low")):
        a, c = (np.array([r[key] for r in g]) for g in (t1, clean))
        put(f"TaskOneM{tag}", 100 * a.mean())
        put(f"TaskOneMSd{tag}", 100 * a.std(ddof=1))
        put(f"TaskTwoM{tag}", 100 * c.mean())
        put(f"TaskTwoMSd{tag}", 100 * c.std(ddof=1))
        put(f"Improve{tag}", np.abs(a).mean() / np.abs(c).mean())
        put(f"TaskOneY{tag}", 100 * drift_fit.lateral(a.mean(), 1.0, B_M), 0)
        put(f"TaskTwoY{tag}", 100 * drift_fit.lateral(c.mean(), 1.0, B_M), 0)
        # group analysis: slope of the mismatch against the left duty,
        # Experiment 3 session only (one sensor position, one battery state)
        s = [*t1, *(by[f"T2L_run0{i}"] for i in (1, 2, 3))]
        slope = np.polyfit([r["duty_left"] for r in s], [r[key] for r in s], 1)[0]
        v = SPEED_HIGH if key == "m" else SPEED_LOW
        put(f"KFloor{tag}", -slope * v / R_M, 0)
        put(f"kOpenLoop{tag}", -slope * v / B_M)
    for key, tag in (("mc", ""), ("mc_low", "Low")):
        a = np.array([r["m" + key[2:]] for r in t1])
        c = np.array([r[key] for r in clean])
        put(f"TaskTwoClean{tag}", 100 * c.mean())
        put(f"TaskTwoCleanSd{tag}", 100 * c.std(ddof=1))
        put(f"TaskTwoCleanY{tag}", 100 * drift_fit.lateral(c.mean(), 1.0, B_M), 0)
        put(f"ImproveClean{tag}", np.abs(a).mean() / np.abs(c).mean())
        put(f"SameDay{tag}", 100 * c[1:].mean())
    put("TaskOnePsiEnd", float(np.mean([abs(r["psi_end"]) for r in t1])), 2)
    put("TTwoDMin", by["T2L_run03"]["dmin"], 0)
    put("TTwoDMax", by["T2L_run03"]["dmax"], 0)
    # prediction from Experiment 2
    m_pred = (W06["R"] - W06["L"]) / ((W06["R"] + W06["L"]) / 2)
    put("PredM", 100 * m_pred)
    put("PredY", 100 * drift_fit.lateral(m_pred, 1.0, B_M), 0)
    put("PredFactor", np.mean([r["m"] for r in t1]) / m_pred)
    wall = UDZ["L"] + K_DZ["R"] / K_DZ["L"] * (0.6 - UDZ["R"])
    put("PredULeft", wall, 3)
    put("PredTrim", wall - 0.6, 3)
    put("TrimFactor", -0.09 / (wall - 0.6), 0)
    put("KdzL", K_DZ["L"])
    put("KdzR", K_DZ["R"])
    put("SpeedLow", SPEED_LOW, 3)
    put("SpeedHigh", SPEED_HIGH, 2)
    put("SpeedFTwo", SPEED_F2, 3)
    put("SpeedSpread", 100 * (SPEED_HIGH / SPEED_LOW - 1), 0)
    put("OmegaModelFOne", (K_DZ["L"] * 0.20 + K_DZ["R"] * 0.33) / 2)
    put("OmegaFloorLow", SPEED_LOW / R_M)
    put("OmegaFloorHigh", SPEED_HIGH / R_M)


# ==================================================================== Task 3, bonus


def closed_loop() -> list[dict]:
    """Official check of every run of straight_line_pi.py."""
    out = []
    for path in sorted(DATA.glob("*/*_meta.json")):
        meta = json.loads(path.read_text())
        file = path.with_name(path.name.replace("_meta.json", ".csv"))
        run = check_run.load(file)
        used = [i.split(":")[0] for i in meta["sequence"]]
        rows = [r for r in meta["schedule"]["rows"] if r["name"] in used]
        base = {
            "run": run_name(path.parent),
            "file": file.stem,
            "clock": file.stem[-6:],
            "sequence": " ".join(meta["sequence"]),
            "reason": meta["reason"],
            "min_valid": meta["limits_mm"]["min_valid"],
            "rows": rows,
            "data": run,
        }
        if not len(run["t"]):
            out.append({**base, "segments": [], "switches": []})
            continue
        d_ref = 1000 * meta["schedule"]["d_ref_m"]

        def v_of(speed: float) -> float:
            return abs(speed) * R_M

        checks = {
            last: check_run.segment_checks(run, d_ref, v_of, 20.0, last) for last in (1.5, 1.0, 0.5)
        }
        segments = [
            {**a, "max10": b["max_err_mm"], "pass10": b["pass"], "ok10": b["long_enough"],
             "max05": c["max_err_mm"], "pass05": c["pass"]}
            for a, b, c in zip(checks[1.5], checks[1.0], checks[0.5], strict=True)
        ]
        err = np.abs(run["d"] - d_ref)
        bad = np.flatnonzero(err > 20)
        settle = 0.0
        if len(bad):
            settle = run["t"][bad[-1] + 1] if bad[-1] + 1 < len(err) else np.nan
        out.append(
            {**base, "segments": segments, "d0": run["d"][0], "settle": settle,
             "switches": check_run.switch_checks(run, d_ref, 2.0)}
        )
    return out


def verdict(seg: dict, key: str) -> str:
    long_enough, ok = {"15": ("long_enough", "pass"), "10": ("ok10", "pass10")}[key]
    return "PASS" if seg[ok] else "FAIL" if seg[long_enough] else "short"


def logged(run: str, rows: list[dict]) -> dict:
    """The run with data; the last attempt when a folder holds several."""
    return [r for r in rows if r["run"] == run and r["segments"]][-1]


def raw_log(r: dict) -> list[dict]:
    file = next(DATA.glob(f"*/{r['file']}.csv"))
    return [x for x in csv.DictReader(open(file, newline="")) if x["event"] == ""]


def task3(rows: list[dict]) -> None:
    groups = {
        "One": [f"T3_run0{i}" for i in (5, 6, 7)],
        "OneOff": [f"T3off_run0{i}" for i in (2, 3, 4)],
        "Two": [f"T3v2_run0{i}" for i in (1, 2, 3)],
        "TwoOff": [f"T3v2off_run0{i}" for i in (1, 2, 3)],
    }
    for g, names in groups.items():
        rs = [logged(n, rows) for n in names]
        w15 = [r["segments"][0]["max_err_mm"] for r in rs]
        w10 = [r["segments"][0]["max10"] for r in rs]
        put(f"D{g}Min", min(w15))
        put(f"D{g}Max", max(w15))
        put(f"D{g}MinShort", min(w10))
        put(f"D{g}MaxShort", max(w10))
        put(f"D{g}Pass", str(sum(r["segments"][0]["pass"] for r in rs)))
        put(f"D{g}SettleMin", min(r["settle"] for r in rs), 2)
        put(f"D{g}SettleMax", max(r["settle"] for r in rs), 2)
        put(f"D{g}StartMin", min(r["d0"] for r in rs), 0)
        put(f"D{g}StartMax", max(r["d0"] for r in rs), 0)
    # the correction that the integral holds once the start is over
    late = []
    for n in groups["Two"] + groups["TwoOff"]:
        late.append(np.mean([float(x["correction"]) for x in raw_log(logged(n, rows)) if float(x["t_s"]) > 4]))
    put("HeldMean", float(np.mean(late)), 3)
    put("HeldMin", min(late), 3)
    put("HeldMax", max(late), 3)
    put("TThreeLength", logged("T3v2_run01", rows)["segments"][0]["length_m"], 2)
    put("TThreeRunFour", logged("T3_run04", rows)["segments"][0]["max_err_mm"], 0)
    for n in ("T3_run01", "T3_run04"):
        raw = [float(x["d_raw_mm"]) for x in raw_log(logged(n, rows)) if x["d_raw_mm"]]
        low = [d for d in raw if d < 200]
        put(f"Ghost{n[-2:]}", str(len(low)))
        put(f"GhostN{n[-2:]}", str(len(raw)))
    raw = np.array([float(x["d_raw_mm"]) for x in raw_log(logged("T3_run02", rows))])
    put("RecessJump", float(np.max(np.abs(np.diff(raw)))), 0)
    masked = total = 0
    for r in rows:
        if r["segments"] and r["min_valid"] == 200 and not r["run"].startswith("B"):
            log = raw_log(r)
            total += len(log)
            masked += sum(x["status"] == "masked_near" for x in log)
    put("MaskedForward", str(masked))
    put("MaskedForwardN", str(total))


def bonus(rows: list[dict]) -> None:
    for n in ("F2_run01", "F2_run02"):
        r = logged(n, rows)
        tag = n.replace("_run0", "run")
        put(f"{tag}Worst", r["segments"][0]["max_err_mm"])
        c = np.array([float(x["correction"]) for x in raw_log(r)])
        put(f"{tag}CorrMin", c.min(), 2)
        put(f"{tag}CorrMax", c.max(), 2)
        put(f"{tag}CorrStep", float(np.std(np.diff(c))), 2)
        put(f"{tag}Length", r["segments"][0]["length_m"], 2)
    sw1, sw2 = logged("SW1_run01", rows), logged("SW2_run01", rows)
    for tag, r in (("SWone", sw1), ("SWtwo", sw2)):
        for i, s in enumerate(r["switches"], 1):
            put(f"{tag}Dev{i}", s["max_dev_mm"])
    put("SWoneLength", sw1["segments"][0]["length_m"], 2)
    put("SWoneWorst", sw1["segments"][0]["max_err_mm"])
    put("SWoneShort", sw1["segments"][0]["max10"])
    for i, s in enumerate(sw2["segments"], 1):
        put(f"SWtwoLength{i}", s["length_m"], 2)
        put(f"SWtwoShort{i}", s["max05"])
    e = np.abs(sw2["data"]["d"] - D_REF)
    last = sw2["data"]["seg"] == 2
    late = np.flatnonzero(last & (e > 20))[-1]
    put("SWtwoLate", sw2["data"]["t"][late] - sw2["data"]["t"][last][0], 1)
    put("SWtwoAfter", e[late + 1 :].max())
    for tag, w in (("One", 9.1), ("Two", 11.4)):  # u = u_dz + omega / K
        for side in "LR":
            put(f"DzF{tag}{side}", UDZ[side] + w / K_DZ[side], 2)
    put("LimitFOne", correction_limit(0.51, 0.60, UDZ["L"], UDZ["R"]), 2)
    put("LimitFTwo", correction_limit(0.59, 0.74, UDZ["L"], UDZ["R"]), 2)
    put("FTwoRatio", 11.4 / 9.1, 2)
    put("FThreeRight", 0.74 + 0.25 * SPEED_F2 / R_M / K_LOCAL["R"], 2)
    b1 = [r for r in rows if r["run"].startswith("B1_run")]
    worst = [r["segments"][0]["max_err_mm"] for r in b1]
    put("BOneAttempts", str(len(b1)))
    put("BOneRuns", str(len({r["run"] for r in b1})))
    put("BOneBest", min(worst))
    put("BOneWorst", max(worst))
    put("BOneLastFive", max(r["segments"][0]["max_err_mm"] for r in b1 if r["run"] >= "B1_run11"))
    start = [r["data"]["d"][r["data"]["t"] <= 3] - D_REF for r in b1]
    put("BOneStartToward", min(s.min() for s in start), 0)
    put("BOneStartAway", max(s.max() for s in start), 0)
    put("BOneZero", SPEED_HIGH / L_M)


# ==================================================================== group analysis


def plant(s: np.ndarray, k: float, v: float) -> np.ndarray:
    return k * (L_M * s + v) / (s**2 * (TAU * s + 1))


def loop(w: np.ndarray, gains: tuple, k: float, v: float) -> np.ndarray:
    s = 1j * w
    kp, ki, kd = gains
    return (kp + ki / s + kd * s) * plant(s, k, v) * np.exp(-s * DELAY)


def margins(gains: tuple, k: float, v: float) -> tuple[float, float, float, float]:
    """Crossover (rad/s), phase margin (deg), upper and lower gain margin (dB)."""
    w = np.logspace(-1.5, 1.6, 100_000)
    h = loop(w, gains, k, v)
    ph = np.degrees(np.unwrap(np.angle(h)))
    ph -= 360 * round((ph[0] + 270) / 360)
    i = np.flatnonzero(np.diff(np.sign(np.abs(h) - 1)))[-1]
    j = np.flatnonzero(np.diff(np.sign(ph + 180)))
    db = -20 * np.log10(np.abs(h[j]))
    return w[i], 180 + ph[i], db[-1], db[0]


def design_numbers() -> None:
    put("kNominal", R_M * (K_LOCAL["L"] + K_LOCAL["R"]) / 2 / B_M)
    put("vTau", 1000 * SPEED_LOW * TAU, 0)
    for n, g in DESIGNS.items():
        tag = "One" if n == "1" else "Two"
        wc = {"1": 2.0, "2": 3.0}[n]
        put(f"Gmag{tag}", float(np.abs(plant(np.array([1j * wc]), K_DESIGN, SPEED_LOW))[0]), 3)
        kp, ki, kd = g
        put(f"Cmag{tag}", abs(kp + 1j * (wc * kd - ki / wc)), 2)
        put(f"Cphase{tag}", np.degrees(np.angle(kp + 1j * (wc * kd - ki / wc))), 0)
        w, pm, up, low = margins(g, K_DESIGN, SPEED_LOW)
        put(f"Wc{tag}", w)
        put(f"PM{tag}", pm, 0)
        put(f"GMup{tag}", up, 0)
        put(f"GMlow{tag}", -low, 0)
        pms = [margins(g, k, v)[1] for k in (2.5, 3.6, 5.0, 7.1) for v in (SPEED_LOW, SPEED_HIGH)]
        put(f"PMmin{tag}", min(pms), 0)
        put(f"PMmax{tag}", max(pms), 0)
    for kd, tag in ((2.1, "Before"), (1.4, "After")):
        put(f"FTwoPM{tag}", margins((7.0, 3.3, kd), K_DESIGN, SPEED_F2)[1], 0)
        put(f"FTwoPMhigh{tag}", margins((7.0, 3.3, kd), 7.1, SPEED_F2)[1], 0)
        put(f"NoiseGain{tag}", kd / 0.06 / 100, 2)  # duty per 10 mm step


def predict(
    gains: tuple, offset: float, delta: float = 0.0, k: float = K_DESIGN, v: float = SPEED_LOW, t_end: float = 8.0
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted response: the course PID and the design plant, no noise.

    delta is a constant duty difference at the plant input, the wheel mismatch
    that the feedforward leaves.

    The hold and the median of three pings are simulated, not approximated, so
    the 90 ms delay of the Bode design comes out of the loop itself.
    """
    pid = PID(*gains, 0.06, correction_limit(0.51, 0.60, UDZ["L"], UDZ["R"]))
    y, psi, rate, h = -offset, 0.0, 0.0, 0.003
    pings = deque([offset] * 3, 3)
    out = []
    for _ in range(round(t_end / 0.06)):
        pings.append(-y - L_M * psi)
        e = float(np.median(pings))
        out.append(e)
        c = pid.update(e)
        for _ in range(20):
            rate += h * (k * (c + delta) - rate) / TAU
            psi += h * rate
            y += h * v * psi
    return 0.06 * np.arange(len(out)), D_REF + 1000 * np.array(out)


def simulated(r: dict, sequence: list[tuple[str, float]], offset_mm: float = 0.0):
    """The run straight_line_pi.py --simulate makes, on the schedule of run r."""
    meta = json.loads(next(DATA.glob(f"*/{r['file']}_meta.json")).read_text())["schedule"]
    s, dz = meta["sim"], meta["dead_zone"]
    pts = {
        x["name"]: OperatingPoint(x["speed"], x["duty_left"], x["duty_right"], x["kp"], x["ki"], x["kd"])
        for x in meta["rows"]
    }
    ctrl = StraightLineController(
        list(pts.values()), 0.06, 0.30, dz["left_forward"], dz["right_forward"], 1, 0.5,
        dz["left_backward"], dz["right_backward"],
    )
    wheels = {
        k: WheelMap(**s[k])
        for k in ("left_forward", "left_backward", "right_forward", "right_backward")
    }
    p = RobotParameters(
        wheel_radius=s["wheel_radius"], wheelbase=s["wheelbase"], sensor_ahead=s["sensor_ahead"],
        tau=s["tau"], wall_side=1, wall_distance=0.30, **wheels,
    )
    rng, log = random.Random(0), []
    ends = np.cumsum([sec for _, sec in sequence])

    def controller(d: float, t: float) -> tuple[float, float]:
        i = int(np.searchsorted(ends, t, side="right"))
        if i >= len(sequence):
            return 0.0, 0.0
        name = sequence[i][0]
        speed = 0.0 if name == "0" else pts[name].speed
        dm = d + rng.gauss(0.0, s["noise_mm"] / 1000)
        log.append((t, i, name, speed, 1000 * dm))
        return ctrl.step(dm, speed)

    simulate(p, controller, float(ends[-1]), 0.06, offset_mm / 1000)
    t, seg, target, speed, d = zip(*log, strict=True)
    return {"t": np.array(t), "seg": np.array(seg), "target": np.array(target),
            "speed": np.array(speed), "d": np.array(d)}


def simulations(open_rows: list[dict], rows: list[dict]) -> dict[str, dict]:
    v1, v2 = logged("T3_run05", rows), logged("T3v2_run01", rows)
    f2, sw2 = logged("F2_run02", rows), logged("SW2_run01", rows)
    sims = {
        "One": simulated(v1, [("F1", 8)]),
        "OneOff": simulated(v1, [("F1", 8)], 30),
        "Two": simulated(v2, [("F1", 8)]),
        "TwoOff": simulated(v2, [("F1", 8)], 30),
        "FTwo": simulated(f2, [("F2", 5)]),
    }
    for tag, s in sims.items():
        seg = check_run.segment_checks(s, D_REF, lambda w: abs(w) * R_M, 20.0, 1.5)[0]
        put(f"Sim{tag}Worst", seg["max_err_mm"])
    sims["SWone"] = simulated(v2, [("0", 1), ("F1", 6), ("0", 2)])
    sims["SWtwo"] = simulated(sw2, [("F1", 2), ("F2", 2.5), ("F1", 2)])
    for tag in ("SWone", "SWtwo"):
        devs = [x["max_dev_mm"] for x in check_run.switch_checks(sims[tag], D_REF, 2.0)]
        put(f"Sim{tag}Worst", max(devs))
    put("kSimulator", R_M * (38.3 + 22.1) / 2 / B_M)
    for tag, g in (("One", DESIGNS["1"]), ("Two", DESIGNS["2"])):
        t, d = predict(g, 0.033)
        bad = np.flatnonzero(np.abs(d - D_REF) > 20)
        put(f"PredSettle{tag}", t[bad[-1] + 1], 2)
        put(f"PredUnder{tag}", D_REF - d.min())
    # The mismatch of the trimmed open-loop runs of the same day, as a duty
    # difference: delta = m omega_mean / K, with K = k b / r of the design.
    m = np.mean([r["mc_low"] for r in open_rows if r["run"] in ("T2L_run05", "T2L_run06", "T2L_run07")])
    delta = float(m * SPEED_LOW / R_M / (K_DESIGN * B_M / R_M))
    put("ResidualDuty", delta, 3)
    for tag, g, runs in (
        ("One", DESIGNS["1"], ("T3_run05", "T3_run06", "T3_run07")),
        ("Two", DESIGNS["2"], ("T3v2_run01", "T3v2_run02", "T3v2_run03")),
    ):
        put(f"PredPeak{tag}", predict(g, 0.0, delta)[1].max() - D_REF, 0)
        # the same with the mismatch that the integral of design 2 had to cancel
        put(f"PredPeakHeld{tag}", predict(g, 0.0, -float(macros["HeldMean"]))[1].max() - D_REF, 0)
        peaks = [logged(n, rows)["data"]["d"].max() - D_REF for n in runs]
        put(f"PeakMin{tag}", min(peaks), 0)
        put(f"PeakMax{tag}", max(peaks), 0)
    share = [
        np.mean([x["status"] == "masked_near" for x in raw_log(logged(n, rows))])
        for n in ("T3_run05", "T3_run06", "T3_run07")
    ]
    put("MaskedShareMin", 100 * min(share), 0)
    put("MaskedShareMax", 100 * max(share), 0)
    return sims


def replay_fit(rows: list[dict], names: list[str]) -> tuple[float, float, list[tuple]]:
    """Steering gain k of the backward plant, from the logged duties.

    psi'' = (k (u_R - u_L + delta) - psi') / tau,  y' = v psi,  d = d0 - y - l psi
    with one k for all runs, and per run the start distance, the start heading
    and the trim delta. Linear in all of them, so one least-squares solution.
    """
    h, v = 0.005, -SPEED_HIGH
    proj, sol = [], []
    for r in rows:
        if r["run"] not in names or not r["segments"]:
            continue
        log = raw_log(r)
        t = np.array([float(x["t_s"]) for x in log])
        u = np.array([float(x["duty_right"]) - float(x["duty_left"]) for x in log])
        d = np.array([float(x["d_mm"]) for x in log]) / 1000
        raw = np.array([float(x["d_raw_mm"] or "nan") for x in log]) / 1000
        ok = (np.abs(raw - d) < 0.04) & (raw > 0.2) & (raw < 0.44)
        grid = np.arange(int(round(t[-1] / h)) + 1) * h
        held = u[np.clip(np.searchsorted(t, grid, side="right") - 1, 0, None)]

        def states(x: np.ndarray) -> np.ndarray:
            rate = np.zeros(len(x))
            for i in range(1, len(x)):
                rate[i] = rate[i - 1] + h * (x[i - 1] - rate[i - 1]) / TAU
            psi = np.concatenate([[0], np.cumsum(rate[:-1]) * h])
            y = v * np.concatenate([[0], np.cumsum(psi[:-1]) * h])
            return np.interp(t[ok], grid, y + L_M * psi)

        nuis = np.column_stack([np.ones(ok.sum()), -(v * t[ok] + L_M), -states(np.ones(len(grid)))])
        g = -states(held)
        q, _ = np.linalg.qr(nuis)
        proj.append((g - q @ (q.T @ g), raw[ok] - q @ (q.T @ raw[ok])))
        sol.append((r, nuis, g, raw[ok]))
    a, b = (np.concatenate([p[i] for p in proj]) for i in (0, 1))
    k = float(a @ b / (a @ a))
    rms = 1000 * float(np.sqrt(np.mean((b - k * a) ** 2)))
    per_run = []
    for r, nuis, g, d in sol:
        x, *_ = np.linalg.lstsq(nuis, d - k * g, rcond=None)
        per_run.append((r, x[2] / k, np.degrees(x[1])))
    return k, rms, per_run


def backward_poles(gains: tuple, k: float, delay: float) -> list[complex]:
    """Closed-loop poles of the backward linear model, 2nd-order Pade delay."""
    kp, ki, kd = gains
    num = -k * np.poly1d([L_M, -SPEED_HIGH]) * np.poly1d([kd, kp, ki])
    den = np.poly1d([TAU, 1, 0, 0, 0])
    pade = [np.poly1d([delay**2 / 12, s * delay / 2, 1]) for s in (-1, 1)]
    poles = (den * pade[1] + num * pade[0]).roots
    return [p for p in poles if p.imag > 0.05 and abs(p) < 12]


def backward(rows: list[dict]) -> None:
    first = [f"B1_run0{i}" for i in range(1, 8)] + ["BOL00_run01", "BOL03_run01", "BOL09_run01", "BOL12_run01"]
    k11, rms11, _ = replay_fit(rows, first)
    every = sorted({r["run"] for r in rows if r["run"][:3] in ("B1_", "BOL")})
    k_all, rms_all, per_run = replay_fit(rows, every)
    put("kBackEleven", k11)
    put("kBackElevenRms", rms11)
    put("kBackAll", k_all)
    put("kBackAllRms", rms_all)
    # delta makes the robot straight at u_R - u_L = -delta; backward that is
    # |u_R| - |u_L| = delta
    trims = [d for _, d, _ in per_run]
    put("BackTrimMin", min(trims), 2)
    put("BackTrimMax", max(trims), 2)
    heads = [p for _, _, p in per_run]
    put("BackHeadMin", min(heads), 0)
    put("BackHeadMax", max(heads), 0)
    light = max(backward_poles((1.0, 0.3, 0.8), 3.0, 0.09), key=lambda p: p.real)
    put("PoleLightRe", light.real, 2)
    put("PoleLightIm", light.imag, 2)
    put("PoleLightPeriod", 2 * np.pi / light.imag)
    for d, tag in ((0.15, "A"), (0.20, "B")):
        p = max(backward_poles((1.0, 0.6, 2.0), 5.0, d), key=lambda p: p.real)
        put(f"PoleUnstable{tag}Re", p.real, 2)
        put(f"PoleUnstable{tag}Im", p.imag)


# ==================================================================== figures


def figures(rows: list[dict], sims: dict[str, dict]) -> None:
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    FIGURES.mkdir(parents=True, exist_ok=True)
    w = np.logspace(-0.7, 1.6, 2000)
    fig, ax = plt.subplots(2, 1, figsize=(5.6, 4.2), sharex=True)
    for (n, g), c in zip(DESIGNS.items(), ("tab:blue", "tab:orange"), strict=True):
        h = loop(w, g, K_DESIGN, SPEED_LOW)
        ph = np.degrees(np.unwrap(np.angle(h)))
        ph -= 360 * round((ph[-1] + 540) / 360) if ph[-1] > 0 else 0
        ph = ph - 360 * round((ph[0] + 210) / 360)
        wc, pm, _, _ = margins(g, K_DESIGN, SPEED_LOW)
        ax[0].semilogx(w, 20 * np.log10(np.abs(h)), color=c, label=f"design {n}")
        ax[1].semilogx(w, ph, color=c, label=f"design {n}: PM = {pm:.0f}° at {wc:.1f} rad/s")
        for a in ax:
            a.axvline(wc, color=c, ls=":", lw=0.8)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[1].axhline(-180, color="k", lw=0.6)
    ax[0].set_ylabel("|L| (dB)")
    ax[1].set_ylabel("phase of L (deg)")
    ax[1].set_xlabel("frequency (rad/s)")
    ax[0].legend()
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig-bode-designs.pdf")

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True, sharey=True)
    panels = (
        ("One", "design 1, from $d_{ref}$", [f"T3_run0{i}" for i in (5, 6, 7)], 0.0),
        ("OneOff", "design 1, offset start", [f"T3off_run0{i}" for i in (2, 3, 4)], 0.033),
        ("Two", "design 2, from $d_{ref}$", [f"T3v2_run0{i}" for i in (1, 2, 3)], 0.0),
        ("TwoOff", "design 2, offset start", [f"T3v2off_run0{i}" for i in (1, 2, 3)], 0.033),
    )
    for a, (tag, title, names, off) in zip(axes.flat, panels, strict=True):
        a.axhspan(280, 320, color="tab:green", alpha=0.12)
        for i, n in enumerate(names):
            r = logged(n, rows)
            a.plot(r["data"]["t"], r["data"]["d"], lw=0.9, label=f"robot, run {'ABC'[i]}", color=f"C{i}")
        a.plot(sims[tag]["t"], sims[tag]["d"], color="0.55", lw=0.7, label="simulator, with noise")
        if off:
            a.plot(*predict(DESIGNS["1" if tag == "OneOff" else "2"], off), "k--", lw=1, label="linear prediction")
        a.set_title(title, fontsize=8)
    axes[1, 1].legend(fontsize=6, loc="upper right")
    for a in axes[1]:
        a.set_xlabel("time (s)")
    for a in axes[:, 0]:
        a.set_ylabel("distance to the wall (mm)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig-task3-measured-simulated.pdf")

    b1 = [r for r in rows if r["run"].startswith("B1_run")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7), width_ratios=[1.1, 1])
    names = [r["run"][-2:] for r in b1]
    seen: dict[str, int] = {}
    labels = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        labels.append(n + ("abc"[seen[n] - 1] if names.count(n) > 1 else ""))
    a.bar(labels, [r["segments"][0]["max_err_mm"] for r in b1], color="0.55")
    a.axhline(20, color="tab:green", lw=1.2, label="criterion, 20 mm")
    a.set_xlabel("B1 run")
    a.set_ylabel("worst deviation, last 1.5 m (mm)")
    a.tick_params(axis="x", labelsize=6, rotation=60)
    a.set_ylim(0, 125)
    a.legend(fontsize=7, loc="upper right")
    b.axhspan(280, 320, color="tab:green", alpha=0.12)
    for lab in ("03", "06", "08c", "13", "15"):
        r = b1[labels.index(lab)]
        b.plot(r["data"]["t"], r["data"]["d"], lw=0.9, label=f"run {lab}")
    b.set_xlabel("time (s)")
    b.set_ylabel("distance to the wall (mm)")
    b.set_ylim(190, 430)
    b.legend(fontsize=6, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig-b1-attempts.pdf")
    plt.close("all")


# ==================================================================== tables


def tex(name: str) -> str:
    return name.replace("_", r"\_")


def write(path: Path, lines: list[str]) -> None:
    head = "% Generated by doc/report_Lin2026_StraightLine_Group03/compute.py; do not edit."
    path.write_text("\n".join([head, *lines]) + "\n", encoding="utf-8")


def gains(r: dict) -> str:
    return ", ".join(f"{x['kp']:g}/{x['ki']:g}/{x['kd']:g}" for x in r["rows"])


NOTES = {
    "T3_run01": "wall ended",
    "T3_run02": "recess in the wall",
    "T3_run03": "recess in the wall",
    "T3_run04": "ghost echoes",
    "T3off_run01": "started too close, 289 mm",
    "B1rear_run01": "invalid: gains for a rear sensor",
}


def write_tables(open_rows: list[dict], rows: list[dict]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / "straightline-r3-open-loop.csv", "w", newline="") as fh:
        c = csv.writer(fh, lineterminator="\n")
        c.writerow(["run", "date", "sensor_ahead_m", "duty_left", "duty_right", "ended", "duration_s",
                    "last_mm", "m_at_0.31_mps", "m_at_0.248_mps", "fit_rms_mm",
                    "samples_below_200mm", "m_at_0.31_mps_without_them"])
        for r in open_rows:
            if "m" not in r:
                c.writerow([r["run"], r["date"], r["l"], "", "", "no data", "", "", "", "", "", "", ""])
                continue
            c.writerow([r["run"], r["date"], r["l"], r["duty_left"], r["duty_right"], r["reason"],
                        f"{r['duration']:.2f}", f"{r['last']:.1f}", f"{r['m']:+.4f}",
                        f"{r['m_low']:+.4f}", f"{r['rms']:.1f}", r["ghosts"], f"{r['mc']:+.4f}"])
    body = []
    for r in open_rows:
        if r["run"][:3] not in ("T1L", "T2L"):
            continue
        if "m" not in r:
            body.append(rf"{tex(r['run'])} & 0.51/0.60 & \multicolumn{{6}}{{l}}{{sensor dropout, no data}} \\")
            continue
        body.append(
            f"{tex(r['run'])} & {r['duty_left']:.2f}/{r['duty_right']:.2f} & {r['reason']} & "
            f"{r['duration']:.1f} & {r['last']:.0f} & ${100 * r['m']:+.1f}$ & ${100 * r['m_low']:+.1f}$ & "
            f"{'$%+.1f$' % (100 * r['mc']) if r['ghosts'] else '--'} \\\\"
        )
        if r["run"] in ("T1L_run03", "T2L_run04"):
            body.append(r"\midrule")
    write(TABLES / "straightline-r3-open-loop.tex", [
        r"\begin{tabular}{llcrrrrr}", r"\toprule",
        r"Run & $u_L/u_R$ & Ended & Time & Last $d$ & \multicolumn{2}{c}{$\Delta\omega/\bar\omega$ (\%) at} & no ghosts \\",
        rf" & & & (s) & (mm) & \qty{{{SPEED_HIGH:.2f}}}{{\metre\per\second}} & \qty{{{SPEED_LOW:.3f}}}{{\metre\per\second}} & \qty{{{SPEED_HIGH:.2f}}}{{\metre\per\second}} \\",
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])

    with open(TABLES / "straightline-r3-closed-loop.csv", "w", newline="") as fh:
        c = csv.writer(fh, lineterminator="\n")
        c.writerow(["run", "log", "sequence", "gains_kp/ki/kd", "min_valid_mm", "ended", "segment",
                    "target", "length_m", "worst_last_1.5m_mm", "verdict_1.5m", "worst_last_1.0m_mm",
                    "verdict_1.0m", "worst_last_0.5m_mm", "max_dev_2s_after_switch_to_segment_mm", "note"])
        for r in rows:
            lead = [r["run"], r["file"], r["sequence"], gains(r), int(r["min_valid"]), r["reason"]]
            note = NOTES.get(r["run"], "")
            if not r["segments"]:
                c.writerow([*lead, "", "", "", "", "no data", "", "", "", "", "interrupted before the start"])
                continue
            seg_ids = list(dict.fromkeys(r["data"]["seg"].tolist()))
            dev = {s: r["switches"][i - 1]["max_dev_mm"] for i, s in enumerate(seg_ids) if i}
            moving = {s["segment"]: s for s in r["segments"]}
            for i in seg_ids:
                d = f"{dev[i]:.1f}" if i in dev else ""
                if i not in moving:
                    if d:
                        c.writerow([*lead, i, "0", "", "", "", "", "", "", d, note])
                    continue
                s = moving[i]
                c.writerow([*lead, i, s["target"], f"{s['length_m']:.2f}", f"{s['max_err_mm']:.1f}",
                            verdict(s, "15"), f"{s['max10']:.1f}", verdict(s, "10"),
                            f"{s['max05']:.1f}", d, note])
    body = []
    group = ""
    for r in rows:
        g = r["run"].split("_")[0]
        if g.startswith("BOL"):
            continue
        if group and g != group:
            body.append(r"\midrule")
        group = g
        name = tex(r["run"])
        if len([x for x in rows if x["run"] == r["run"]]) > 1:
            name += f" ({r['clock']})"
        if not r["segments"]:
            body.append(rf"{name} & {gains(r)} & \multicolumn{{6}}{{l}}{{interrupted before the start, no samples}} \\")
            continue
        devs = "/".join(f"{s['max_dev_mm']:.1f}" for s in r["switches"]) or "--"
        for j, s in enumerate(r["segments"]):
            body.append(
                f"{name if j == 0 else ''} & {gains(r) if j == 0 else ''} & {s['target']} & {s['length_m']:.2f} & "
                f"{s['max_err_mm']:.1f} & {verdict(s, '15')} & {s['max10']:.1f} & {verdict(s, '10')} & "
                f"{devs if j == 0 else ''} \\\\"
            )
    head = [
        r"\toprule", r"& $K_P/K_I/K_D$ & & Length & \multicolumn{2}{c}{last \qty{1.5}{\metre}} & "
        r"\multicolumn{2}{c}{last \qty{1.0}{\metre}} & Switch \\",
        r"Run & & Row & (m) & (mm) & & (mm) & & (mm) \\", r"\midrule"]
    write(TABLES / "straightline-r3-closed-loop.tex", [
        r"\begin{longtable}{@{}llcrrlrlr@{}}",
        r"\caption{Every closed-loop run of 2026-12-24, judged by \texttt{check\_run.py} with "
        r"\texttt{--wheel-radius-m 0.034}. Worst: largest deviation from \qty{300}{\milli\metre} over the last "
        r"\qty{1.5}{\metre} or \qty{1.0}{\metre} of the segment; \enquote{short}: the segment is shorter than that "
        r"length, so the script does not judge it. Switch: largest deviation in the \qty{2}{\second} after each "
        r"change of target.}\label{tab:all-runs}\\",
        *head, r"\endfirsthead", r"\caption[]{Every closed-loop run (continued).}\\", *head,
        r"\endhead", r"\bottomrule", r"\endfoot",
        *body, r"\end{longtable}"])

    body = []
    for names, label in (
        (("T3_run05", "T3_run06", "T3_run07"), "1, from $d_\\mathrm{ref}$"),
        (("T3off_run02", "T3off_run03", "T3off_run04"), "1, offset"),
        (("T3v2_run01", "T3v2_run02", "T3v2_run03"), "2, from $d_\\mathrm{ref}$"),
        (("T3v2off_run01", "T3v2off_run02", "T3v2off_run03"), "2, offset"),
    ):
        for i, n in enumerate(names):
            r = logged(n, rows)
            s = r["segments"][0]
            body.append(
                f"{label if i == 0 else ''} & {tex(n)} & {r['d0']:.0f} & {s['max_err_mm']:.1f} & {verdict(s, '15')} & "
                f"{s['max10']:.1f} & {verdict(s, '10')} & {r['settle']:.2f} \\\\")
        body.append(r"\midrule")
    write(TABLES / "straightline-r3-task3.tex", [
        r"\begin{tabular}{llrrlrlr}", r"\toprule",
        r"Design, start & Run & Start & \multicolumn{2}{c}{last \qty{1.5}{\metre}} & "
        r"\multicolumn{2}{c}{last \qty{1.0}{\metre}} & Settled \\",
        r" & & (mm) & (mm) & & (mm) & & (s) \\", r"\midrule", *body[:-1], r"\bottomrule", r"\end{tabular}"])

    body = []
    for r in rows:
        if r["run"].startswith("B1_run"):
            x = r["rows"][0]
            e = r["data"]["d"][r["data"]["t"] <= 3] - D_REF
            late = [float(q["correction"]) for q in raw_log(r) if float(q["t_s"]) > 3]
            n = r["run"][-2:]
            if n == "08":
                n += {"142147": "a", "142230": "b", "142309": "c"}[r["clock"]]
            body.append(
                f"{n} & {abs(x['duty_left']):.4g}/{abs(x['duty_right']):.4g} & {gains(r)} & "
                f"{r['sequence'].split(':')[1]} & ${e[np.argmax(np.abs(e))]:+.0f}$ & ${np.mean(late):+.3f}$ & "
                f"{r['segments'][0]['max_err_mm']:.1f} \\\\")
    write(TABLES / "straightline-r3-b1.tex", [
        r"\begin{tabular}{lllrrrr}", r"\toprule",
        r"Run & $|u_L|/|u_R|$ & $K_P/K_I/K_D$ & Time & Start & Mean $c$ & Worst \\",
        r" & & & (s) & (mm) & after \qty{3}{\second} & (mm) \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])

    sched = logged("B1_run15", rows)
    meta = json.loads(next(DATA.glob(f"*/{sched['file']}_meta.json")).read_text())["schedule"]
    body = []
    for x in meta["rows"]:
        if x["name"] in ("F1", "F2", "B1"):
            dz = ("left_backward", "right_backward") if x["speed"] < 0 else ("left_forward", "right_forward")
            lim = correction_limit(x["duty_left"], x["duty_right"], *(meta["dead_zone"][k] for k in dz))
            body.append(
                f"{x['name']} & ${x['speed']:g}$ & ${x['speed'] * R_M:.3f}$ & ${x['duty_left']:g}$ & "
                f"${x['duty_right']:g}$ & {x['kp']:g} & {x['ki']:g} & {x['kd']:g} & {lim:.2f} \\\\")
    write(TABLES / "straightline-r3-schedule.tex", [
        r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
        r"Row & $\bar\omega$ & $v = r\bar\omega$ & $u_L$ & $u_R$ & $K_P$ & $K_I$ & $K_D$ & $c_\mathrm{max}$ \\",
        r" & (rad/s) & (m/s) & & & (1/m) & (1/(m\,s)) & (s/m) & \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])

    lines = [
        rf"% Read each number as \result{{<quantity>}}{{{TAG}}}.",
        r"\providecommand{\result}[2]{\ifcsname result@#1@#2\endcsname\csname result@#1@#2\endcsname"
        r"\else\PackageError{results}{no number #1 for #2}{Run compute.py again.}\fi}",
        *(rf"\expandafter\newcommand\csname result@{k}@{TAG}\endcsname{{{v}}}" for k, v in macros.items()),
    ]
    write(TABLES / "results-straightline-r3.tex", lines)


def main() -> None:
    open_rows, rows = open_loop(), closed_loop()
    task12(open_rows)
    task3(rows)
    bonus(rows)
    design_numbers()
    sims = simulations(open_rows, rows)
    backward(rows)
    figures(rows, sims)
    write_tables(open_rows, rows)
    folders = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    print(f"{len(folders)} run folders, {len(rows)} closed-loop logs, {len(macros)} macros")
    for k, v in macros.items():
        print(f"  {k:18s} {v}")


if __name__ == "__main__":
    main()
