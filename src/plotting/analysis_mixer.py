"""Analyze a mixer_sweep.py grid: conversion gain vs RF power / LO power / frequency, input P1dB.

    python analysis_mixer.py data/11062026/mixer/mixer_full_193158.npz

Conversion gain = IF peak (dBm, FieldFox SA) - RF generator setting (dBm); no cable de-embedding.
Small-signal gain G0 = mean gain over the lowest 4 RF powers. Input P1dB = RF power where the
gain first drops 1 dB below G0 (linear interpolation); NaN if not reached in the sweep.
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1]
d = np.load(path)
R, p_lo, p_rf, f_rf = d["rows"], d["p_lo"], d["p_rf"], d["f_rf"]
nL, nR, nF = len(p_lo), len(p_rf), len(f_rf)
G = R[:, 7].reshape(nL, nR, nF)          # conv gain [lo, rf, f]
IF = R[:, 4].reshape(nL, nR, nF)
G0 = G[:, :4, :].mean(axis=1)            # [lo, f]


def p1db(g, g0):
    drop = g0 - g
    k = np.flatnonzero(drop >= 1.0)
    if not len(k):
        return np.nan
    k = k[0]
    if k == 0:
        return p_rf[0]
    x0, x1, y0, y1 = p_rf[k - 1], p_rf[k], drop[k - 1], drop[k]
    return x0 + (1.0 - y0) * (x1 - x0) / (y1 - y0)


P1 = np.array([[p1db(G[i, :, j], G0[i, j]) for j in range(nF)] for i in range(nL)])  # [lo, f]

print(f"grid: LO {nL} x RF {nR} x f {nF}")
print(" LO dBm | G0 median (min..max over f) | IF slope dB/dB (low RF) | input P1dB median (min..max) | P1dB reached")
for i in range(nL):
    s = np.polyfit(p_rf[:6], IF[i, :6, :].mean(axis=1), 1)[0]
    p = P1[i]
    ok = np.isfinite(p)
    pr = f"{np.nanmedian(p):+6.2f} ({np.nanmin(p):+.1f}..{np.nanmax(p):+.1f})" if ok.any() else "   >+14"
    print(f" {p_lo[i]:+6.2f} | {np.median(G0[i]):+6.2f} ({G0[i].min():+.2f}..{G0[i].max():+.2f}) | {s:5.2f} | {pr} | {ok.sum()}/{nF}")

# frequency ripple consistency across LO: correlation of G0(f) shape
shape = G0 - G0.mean(axis=1, keepdims=True)
print("G0(f) ripple p-p per LO:", np.round(np.ptp(G0, axis=1), 2))
print("ripple shape corr vs LO=+10:", np.round([np.corrcoef(shape[i], shape[-1])[0, 1] for i in range(nL)], 3))
print("IF max overall: %.2f dBm" % IF.max())

base = path[:-4]
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
cm = plt.get_cmap("viridis")
a = ax[0, 0]
for i in range(nL):
    a.plot(p_rf, np.median(G[i], axis=1), "-", color=cm(i / (nL - 1)), label=f"LO {p_lo[i]:+.1f}")
a.set_xlabel("RF power (dBm, generator)"); a.set_ylabel("conversion gain (dB), median over f")
a.set_title("Gain compression vs RF power"); a.grid(alpha=.3); a.legend(fontsize=7, ncol=2)
a = ax[0, 1]
for i in range(nL):
    a.plot(p_rf, np.median(IF[i], axis=1), "-", color=cm(i / (nL - 1)))
a.plot(p_rf, p_rf + np.median(G0[-1]), "k--", lw=.8, label="1:1 from G0 (LO max)")
a.set_xlabel("RF power (dBm)"); a.set_ylabel("IF power (dBm), median over f"); a.set_title("Pout vs Pin")
a.grid(alpha=.3); a.legend(fontsize=8)
a = ax[1, 0]
for i in range(nL):
    a.plot(f_rf / 1e9, G0[i], "o-", ms=3, color=cm(i / (nL - 1)))
a.set_xlabel("f_RF (GHz)"); a.set_ylabel("small-signal gain G0 (dB)"); a.set_title("G0 vs frequency (each LO)")
a.grid(alpha=.3)
a = ax[1, 1]
im = a.pcolormesh(f_rf / 1e9, p_lo, P1, shading="nearest", cmap="magma")
fig.colorbar(im, ax=a, label="input P1dB (dBm, RF gen setting)")
a.set_xlabel("f_RF (GHz)"); a.set_ylabel("LO power (dBm)"); a.set_title("Input P1dB (blank = not reached by +14 dBm)")
fig.tight_layout(); fig.savefig(base + "_analysis.png", dpi=110)
print("plot", base + "_analysis.png")
