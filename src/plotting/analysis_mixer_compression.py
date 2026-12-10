"""Mixer compression from the two thru sets in run1 (11/04/2026):
    s21_base  thru, no attenuator      RF +5..+14 dBm
    s21_10dB  thru, 10 dB attenuator   RF +5..+14 dBm
The signal mixer's LO (LO+offset, ESG) is fixed at +15 dBm; only its RF-port drive
changes. With x = RF setting - attenuation the two sets cover -5..+14 dB of mixer
drive (relative: the fixed splitter/cable loss before the mixer is not included).

Left : IF level (dBV) vs relative mixer drive, median over frequency with the
       10-90 % band, and a 1:1 line through the lowest-drive point.
Right: gain compression = (IF - drive) relative to the lowest-drive point, per
       frequency; median and 10-90 % band; 1 dB compression marked.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_mixer_compression.py
"""
import os as _os, sys as _sys  # src/instruments and src/plotting import each other
_sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d)
                 for _d in ("instruments", "plotting")]
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_run1_power import load_powers

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETS = [("s21_10dB", 10.0, "10 dB attenuator", "tab:blue"),
        ("s21_base", 0.0, "no attenuator", "tab:red")]


def main(run_dir=os.path.join(HERE, "data", "11042026", "run1")):
    drive, level, labels = [], [], []
    f_ref = None
    for std, att, name, colr in SETS:
        d = load_powers(run_dir, std)
        if not d:
            sys.exit(f"no {std} sweeps in {run_dir}")
        for p, (path, rows) in d.items():
            f = np.array([r["freq_Hz"] for r in rows])
            if f_ref is None:
                f_ref = f
            elif not np.allclose(f, f_ref, atol=1):
                sys.exit("frequency grids differ")
            r_db = np.array([r["R_dBV"] if "ref_" not in r["flags"] else np.nan for r in rows], float)
            drive.append(p - att); level.append(r_db); labels.append((std, p, att, name, colr))
    order = np.argsort(drive)
    drive = np.array(drive)[order]
    level = np.array(level)[order]                       # (n_drive, n_freq)
    labels = [labels[i] for i in order]
    gain = level - drive[:, None]
    comp = gain - gain[0]                                # 0 dB at the lowest drive, per frequency

    med_l = np.nanmedian(level, axis=1)
    lo_l, hi_l = np.nanpercentile(level, [10, 90], axis=1)
    med_c = np.nanmedian(comp, axis=1)
    lo_c, hi_c = np.nanpercentile(comp, [10, 90], axis=1)

    print(f"{'set':>9} {'RF':>4} {'drive':>6} {'IF median':>10} {'IF max':>7} {'step slope':>10} {'compression':>12}")
    for k, (std, p, att, name, colr) in enumerate(labels):
        sl = "" if k == 0 else f"{np.nanmedian((level[k]-level[k-1])/(drive[k]-drive[k-1])):10.2f}"
        print(f"{std:>9} {p:+4g} {drive[k]:+6g} {med_l[k]:9.2f}  {np.nanmax(level[k]):6.2f} {sl:>10} "
              f"{med_c[k]:+7.2f} dB ({lo_c[k]:+.1f}..{hi_c[k]:+.1f})")
    # 1 dB compression point of the median curve (input-referred, relative drive)
    p1 = np.nan
    below = np.flatnonzero(med_c <= -1)
    if len(below):
        k = below[0]
        p1 = np.interp(-1, [med_c[k], med_c[k - 1]], [drive[k], drive[k - 1]])
        print(f"\nmedian 1 dB compression at relative drive {p1:+.1f} dB, "
              f"IF {np.interp(p1, drive, med_l):.1f} dBV (median over frequency)")
    k1 = [k for k in range(len(drive)) if hi_c[k] > -1 and lo_c[k] <= -1]

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.8))
    a = ax[0]
    a.fill_between(drive, lo_l, hi_l, color="0.85", label="10-90 % over 1-2 GHz")
    a.plot(drive, med_l, "-", color="k", lw=1.5, label="median over frequency")
    xs = np.linspace(drive[0], drive[-1], 10)
    a.plot(xs, med_l[0] + (xs - drive[0]), ":", color="0.4", label="1:1 (linear) from lowest drive")
    for k, (std, p, att, name, colr) in enumerate(labels):
        a.plot(drive[k], med_l[k], "o", color=colr, ms=8, label=name if k == [l[0] for l in labels].index(std) else None)
        a.annotate(f"{p:+g}", (drive[k], med_l[k]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=colr)
    a.axhspan(-18, max(a.get_ylim()[1], -12), color="tab:red", alpha=0.06, label="IF > -18 dBV: heavy compression (all standards)")
    a.set_xlabel("Relative mixer RF drive: RF setting - attenuation (dB)")
    a.set_ylabel("IF level at lock-in (dBV)")
    a.set_title("Thru: IF output vs mixer drive (labels = RF setting, dBm)")
    a.legend(fontsize=8, loc="upper left")
    a.grid(True, alpha=0.3)

    a = ax[1]
    a.fill_between(drive, lo_c, hi_c, color="0.85", label="10-90 % over 1-2 GHz")
    a.plot(drive, med_c, "-", color="k", lw=1.5, label="median over frequency")
    for k, (std, p, att, name, colr) in enumerate(labels):
        a.plot(drive[k], med_c[k], "o", color=colr, ms=8, label=name if k == [l[0] for l in labels].index(std) else None)
    a.axhline(0, color="0.4", lw=0.8)
    a.axhline(-1, color="tab:orange", ls="--", lw=1, label="1 dB compression")
    if np.isfinite(p1):
        a.axvline(p1, color="tab:orange", ls=":", lw=1)
        a.annotate(f"P1dB (median) at {p1:+.1f} dB", (p1, -1), textcoords="offset points", xytext=(6, 8),
                   fontsize=9, color="tab:orange")
    a.set_xlabel("Relative mixer RF drive: RF setting - attenuation (dB)")
    a.set_ylabel("Gain compression vs lowest drive (dB)")
    a.set_title("Mixer gain compression (LO+offset fixed at +15 dBm)")
    a.legend(fontsize=8, loc="lower left")
    a.grid(True, alpha=0.3)
    fig.suptitle("Signal-mixer compression from the thru: no attenuator vs 10 dB attenuator "
                 "(shared LO, 1-2 GHz, run1)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(run_dir, "mixer_compression_thru.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
