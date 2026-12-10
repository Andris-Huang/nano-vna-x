"""DUT second-harmonic output referred to the FUNDAMENTAL thru calibration (run1, 11/04/2026).

    S21_2f/1 (f) = dut_h2(f) / thru_h1(f, P)

dut_h2  : s21_dut_h2 sweeps (output of the DUT at 2f, read in the n=2 configuration)
thru_h1 : the fundamental thru (default s21_20dB, the reference of the fundamental S21),
          interpolated onto the n=2 frequency grid (magnitude and unwrapped phase) and
          scaled linearly to each n=2 RF power from its linear points (+5/+8/+11 dBm:
          IF 1 dB per dB there), because it was only measured up to +14 dBm.
The fundamental S21 (s21_dut / s21_20dB) is drawn for comparison.

Assumes the receiver conversion (mixer + IF chain) is the same in the n=1 and n=2
configurations, and the same attenuators are in place; otherwise the result is offset
by that difference. The phase of a 2f output against an f reference has no simple
physical meaning (the lock-in phase at n=2 also scales with 2x the path phase); it is
shown wrapped for completeness.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_s21_h2_vs_h1.py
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
from analysis_s21_h2 import cavg

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AVG_HZ = 25e6
REF_POWERS = (5.0, 8.0, 11.0)   # linear part of the fundamental thru


def load(run_dir, std):
    out = {}
    for p, (path, rows) in load_powers(run_dir, std).items():
        f = np.array([r["freq_Hz"] for r in rows])
        z = np.array([r["X_V"] - 1j * r["Y_V"] if "ref_" not in r["flags"] else np.nan for r in rows])
        out[p] = (f, z)
    return out


def interp_c(f_new, f, z):
    ok = np.isfinite(z)
    mag = np.interp(f_new, f[ok], np.abs(z[ok]))
    ph = np.interp(f_new, f[ok], np.unwrap(np.angle(z[ok])))
    return mag * np.exp(1j * ph)


def main(run_dir=os.path.join(HERE, "data", "11042026", "run1"), dut_h2="s21_dut_h2", thru_h1="s21_20dB",
         dut_h1="s21_dut"):
    D2, T1, D1 = load(run_dir, dut_h2), load(run_dir, thru_h1), load(run_dir, dut_h1)
    p2 = sorted(D2)
    refp = [p for p in REF_POWERS if p in T1]
    f2 = D2[p2[0]][0]
    # fundamental thru at 0 dBm-equivalent: average of the linear points scaled to a common power
    t0 = np.mean([interp_c(f2, *T1[p]) / 10 ** (p / 20) for p in refp], axis=0)
    lin = [20 * np.log10(np.nanmedian(np.abs(interp_c(f2, *T1[p]) / 10 ** (p / 20) / t0))) for p in refp]
    print(f"fundamental thru {thru_h1}: linear points {refp} dBm agree to {max(np.abs(lin)):.2f} dB after scaling; "
          f"+14 dBm is {20*np.log10(np.nanmedian(np.abs(interp_c(f2, *T1[14.0]) / 10**(14/20) / t0))):+.2f} dB off (compression)")
    avg = max(3, int(round(AVG_HZ / (f2[1] - f2[0]))) | 1)
    g = f2 / 1e9
    cmap = plt.get_cmap("viridis")
    col = {p: cmap(i / max(1, len(p2) - 1)) for i, p in enumerate(p2)}
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 11), gridspec_kw={"height_ratios": [0.9, 1.4, 1.0]})
    res = {}
    print(f"\n{'RF':>4} {'|S21 2f/1| median':>18} {'25 MHz avg range':>18}   fundamental |S21| (+5..+14) for comparison")
    for p in p2:
        _, zd = D2[p]
        ref = t0 * 10 ** (p / 20)
        s = zd / ref
        good = np.isfinite(s)
        sa = cavg(s, good, avg)
        res[p] = dict(s=s, sa=sa)
        db = 20 * np.log10(np.abs(s))
        print(f"{p:+4g} {np.nanmedian(db):+12.2f} dB     {np.nanmin(20*np.log10(np.abs(sa))):+6.1f}..{np.nanmax(20*np.log10(np.abs(sa))):+5.1f} dB")
        ax[0].plot(g, 20 * np.log10(np.abs(zd)), "-", color=col[p], lw=1.2, label=f"DUT 2f output, RF {p:+g} dBm")
        ax[0].plot(g, 20 * np.log10(np.abs(ref)), "--", color=col[p], lw=1, label=f"fundamental thru scaled to {p:+g} dBm")
        ax[1].plot(g[good], db[good], ".", color=col[p], ms=3, alpha=0.4)
        ax[1].plot(g, 20 * np.log10(np.abs(sa)), "-", color=col[p], lw=1.8, label=f"2f output / fundamental thru, RF {p:+g} dBm")
        ax[2].plot(g[good], np.degrees(np.angle(s[good])), ".", color=col[p], ms=3, alpha=0.4)
        ax[2].plot(g, np.degrees(np.angle(sa)), "-", color=col[p], lw=1.6, label=f"RF {p:+g} dBm")
    # fundamental S21 of the DUT over the same band, for comparison
    fund = {}
    for p in sorted(set(D1) & set(T1)):
        f1, z1 = D1[p]
        m = (f1 >= f2[0] - 1) & (f1 <= f2[-1] + 1)
        s1 = z1[m] / T1[p][1][m]
        fund[p] = s1
        ls = ":" if p != max(D1) else "-."
        ax[1].plot(f1[m] / 1e9, 20 * np.log10(np.abs(cavg(s1, np.isfinite(s1), 5))), ls, color="tab:red",
                   lw=1.2, alpha=0.4 + 0.6 * (p == max(D1)), label=f"fundamental S21, RF {p:+g} dBm" if p in (min(D1), max(D1)) else None)
    print("fundamental |S21| median over the same band: "
          + ", ".join(f"{p:+g} dBm {np.nanmedian(20*np.log10(np.abs(v))):+.1f} dB" for p, v in fund.items()))
    ax[0].set_ylabel("Raw IF level (dBV)")
    ax[0].set_title(f"{dut_h2} referred to the fundamental thru ({thru_h1}, scaled linearly to each RF power)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].set_ylabel("|S21| (dB)")
    ax[1].set_title("DUT 2f output relative to the fundamental calibration (solid) vs the fundamental S21 (red)")
    ax[1].legend(fontsize=7, ncol=2, loc="lower left")
    ax[2].set_ylabel("Phase (deg, wrapped)")
    ax[2].set_ylim(-180, 180); ax[2].set_yticks(range(-180, 181, 90))
    ax[2].set_xlabel("RF (fundamental) frequency f (GHz); DUT output at 2f")
    ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(run_dir, f"{dut_h2}_vs_fundamental_cal.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)
    return res, f2


if __name__ == "__main__":
    main(*sys.argv[1:])
