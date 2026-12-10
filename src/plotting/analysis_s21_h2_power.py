"""Harmonic-2 S21 of the DUT vs RF power, no thru reference (11/06/2026 run1).
Usage: analysis_s21_h2_power.py [run_dir] [label]   (default data/11062026/run1 s21_dut_h2)

Uncalibrated "raw" S21_2f, the same convention as 11/04 minus the pad/line offsets
(today's wiring is not characterised):

    S21_raw [dB] = lock-in R [dBm, 50 ohm: dBV + 13.01] - RF setting [dBm]

It still includes the receiver conversion, cables, line loss and splitter, but those
are the same at every power, so the differences between powers are real. Phase is
conj(X + jY) (LO+offset above RF) and shown relative to the highest power, wrapped
to +-180 deg, so no unwrap across the unlocked gaps is needed.

Panels: (1) raw S21_2f per power; (2) change vs the top power, in dB;
(3) phase change vs the top power. Unlocked points are gaps.
Writes <run_dir>/s21_h2_power_compare.png and .csv.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_s21_h2_power.py
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_run1_power import load_powers

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DBV_TO_DBM = 13.0103          # 50 ohm
# ordinal blue ramp (steps 250-650 of the reference palette): light = low power
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
INK, MUTED, GRID = "#1f1f1d", "#6b6a65", "#e4e2dc"


def main(run_dir=os.path.join(HERE, "data", "11062026", "run1"), label="s21_dut_h2"):
    data = load_powers(run_dir, label)
    if not data:
        sys.exit(f"no {label} sweeps in {run_dir}")
    powers = list(data)
    p_ref = powers[-1]
    f = np.array([r["freq_Hz"] for r in data[p_ref][1]])
    g = f / 1e9
    z, s21 = {}, {}
    for p, (_, rows) in data.items():
        zz = np.array([r["X_V"] - 1j * r["Y_V"] for r in rows], complex)   # conj
        zz[np.array(["ref_" in r["flags"] for r in rows])] = np.nan
        z[p] = zz
        s21[p] = 20 * np.log10(np.abs(zz)) + DBV_TO_DBM - p
    dmag = {p: s21[p] - s21[p_ref] for p in powers}
    dph = {p: np.degrees(np.angle(z[p] / z[p_ref])) for p in powers}

    cols = dict(zip(powers, RAMP[-len(powers):] if len(powers) <= len(RAMP) else plt.cm.Blues(np.linspace(.4, 1, len(powers)))))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 10.5),
                           gridspec_kw={"height_ratios": [1.4, 1, 1]})
    for p in powers:
        n_ok = int(np.isfinite(s21[p]).sum())
        kw = dict(color=cols[p], lw=1.6, marker="o", ms=2.5, label=f"RF {p:+g} dBm  ({n_ok}/{len(f)} locked)")
        ax[0].plot(g, s21[p], **kw)
        if p != p_ref:
            ax[1].plot(g, dmag[p], **kw)
            ax[2].plot(g, dph[p], **kw)
    ax[0].set_ylabel("Raw S21$_{2f}$ (dB)\nlock-in dBm − RF setting")
    ax[0].set_title(f"DUT 2nd-harmonic S21 vs RF power — {os.path.basename(run_dir)} {label}, "
                    "uncalibrated (no thru; includes receiver conversion and line loss)", loc="left")
    ax[1].axhline(0, color=MUTED, lw=1)
    ax[1].set_ylabel(f"Δ|S21$_{{2f}}$| vs RF {p_ref:+g} dBm (dB)")
    ax[2].axhline(0, color=MUTED, lw=1)
    ax[2].set_ylim(-180, 180); ax[2].set_yticks(range(-180, 181, 60))
    ax[2].set_ylabel(f"Δ phase vs RF {p_ref:+g} dBm (deg)")
    ax[2].set_xlabel("RF frequency (GHz)   [2nd harmonic at 2× this]")
    for a in ax:
        a.grid(True, color=GRID, lw=0.8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].legend(fontsize=8, ncol=3, frameon=False, loc="lower left")
    ax[1].legend(fontsize=8, ncol=4, frameon=False, loc="lower left")
    fig.tight_layout()
    png = os.path.join(run_dir, "s21_h2_power_compare.png")
    fig.savefig(png, dpi=130)
    plt.close(fig)

    out_csv = os.path.join(run_dir, "s21_h2_power_compare.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["freq_Hz"] + [f"s21raw_dB_rf{p:+g}" for p in powers]
                   + [f"phase_deg_rf{p:+g}" for p in powers]
                   + [f"dphase_vs_rf{p_ref:+g}_deg_rf{p:+g}" for p in powers if p != p_ref])
        for i in range(len(f)):
            w.writerow([f"{f[i]:.0f}"] + [f"{s21[p][i]:.3f}" for p in powers]
                       + [f"{np.degrees(np.angle(z[p][i])):.2f}" for p in powers]
                       + [f"{dph[p][i]:.2f}" for p in powers if p != p_ref])

    print(f"{'RF':>7} {'locked':>7} {'median S21raw':>14} {'median d vs top':>16} {'d per dB':>9} {'median dphase':>14} {'phase IQR':>10}")
    for p in powers:
        c = np.isfinite(s21[p]) & np.isfinite(s21[p_ref])
        dm, dp = np.median(dmag[p][c]), np.median(dph[p][c])
        iqr = np.subtract(*np.percentile(dph[p][c], [75, 25]))
        slope = dm / (p - p_ref) if p != p_ref else np.nan
        print(f"{p:+7g} {int(np.isfinite(s21[p]).sum()):>7} {np.nanmedian(s21[p]):>12.2f} dB "
              f"{dm:>+14.2f} dB {slope:>+9.2f} {dp:>+12.1f}d {iqr:>8.1f}d")
    print("saved", png, "\nsaved", out_csv)


if __name__ == "__main__":
    main(*sys.argv[1:])
