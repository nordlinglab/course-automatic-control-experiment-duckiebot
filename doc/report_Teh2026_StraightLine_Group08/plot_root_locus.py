"""Root locus of design 1 (Task 3) of Group 08, robot R1.

Plant G(s) = k (l s + v) / (s^2 (tau s + 1)) with 90 ms delay, PID with zeros -z1, -z2.
z1 follows from the angle condition and Kd from the magnitude condition at the desired
pole. The delay is exact there, and a third-order Pade approximation in the plot.

Run from the repository folder:
  .venv/Scripts/python.exe doc/report_Teh2026_StraightLine_Group08/plot_root_locus.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

r, b, l, tau, v, Td = 0.034, 0.105, 0.06, 0.22, 0.26, 0.09  # v and K as in design 1
k = r * (66.1 + 53.4) / 2 / b
zeta, Ts = 0.7, 4.0
wn = 4 / (zeta * Ts)
s0 = complex(-zeta * wn, wn * np.sqrt(1 - zeta**2))
z2 = 0.3  # chosen: slow zero for the integral action


def plant(s):
    return k * (l * s + v) / (s**2 * (tau * s + 1)) * np.exp(-Td * s)


# angle condition: the angles of (s0+z1), (s0+z2), 1/s0 and G(s0) add up to 180 deg
known = np.angle(s0 + z2) - np.angle(s0) + np.angle(plant(s0))
need = (np.pi - known) % (2 * np.pi)
z1 = s0.imag / np.tan(need) - s0.real
Kd = 1 / abs((s0 + z1) * (s0 + z2) / s0 * plant(s0))
Kp, Ki = Kd * (z1 + z2), Kd * z1 * z2
print(f"k = {k:.2f}, desired pole {s0:.2f}, angle needed from z1: {np.degrees(need):.1f} deg")
print(f"zeros: -{z1:.2f} and -{z2:.2f};  Kp = {Kp:.3f}, Ki = {Ki:.3f}, Kd = {Kd:.3f}")

x = Td  # third-order Pade approximation of exp(-s Td)
pn = np.array([-(x**3), 12 * x**2, -60 * x, 120])
pd = np.array([x**3, 12 * x**2, 60 * x, 120])
num = np.polymul(np.polymul([1, z1 + z2, z1 * z2], [k * l, k * v]), pn)
den = np.polymul([tau, 1, 0, 0, 0], pd)
cl = np.roots(np.polyadd(den, Kd * num))
print("closed-loop poles:", ", ".join(f"{p:.2f}" for p in sorted(cl, key=lambda p: -p.real)))

fig, ax = plt.subplots(figsize=(4.6, 3.6))
gains = np.concatenate([np.logspace(-4, 1.3, 6000)])
P = np.array([np.roots(np.polyadd(den, g * num)) for g in gains])
ax.plot(P.real.ravel(), P.imag.ravel(), ".", ms=1.2, color="tab:blue", label="root locus")
ax.plot([0, -1 / tau], [0, 0], "kx", ms=8, label="open-loop poles")
ax.plot([-z1, -z2, -v / l], [0, 0, 0], "ko", mfc="none", ms=7, label="zeros")
ax.plot(cl.real, cl.imag, "s", color="tab:red", ms=5, label=f"design 1, $K_D$ = {Kd:.2f}")
t = np.linspace(0, 6, 2)
ax.plot(-zeta * t, np.sqrt(1 - zeta**2) * t, "--", color="gray", lw=0.8, label=r"$\zeta$ = 0.7")
ax.plot(-zeta * t, -np.sqrt(1 - zeta**2) * t, "--", color="gray", lw=0.8)
ax.axvline(0, color="k", lw=0.6)
ax.set(xlim=(-6, 1.5), ylim=(-4, 4), xlabel="real part (1/s)", ylabel="imaginary part (1/s)")
ax.annotate("three poles\nat the origin", (0, 0), (0.25, 2.2), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
ax.legend(fontsize=6.5, loc="lower left")
ax.grid(alpha=0.3)
fig.tight_layout()
out = Path("results/figures/db17-r1-both-m1-m2/root_locus_design1.pdf")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print("wrote", out)
