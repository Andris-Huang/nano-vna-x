"""S21 of the DUT with a thru calibration, per RF power: fundamental or harmonic n
(run1, 11/04/2026). Usage: analysis_s21_h2.py [run_dir] [dut_label] [thru_label]
(default s21_dut_h2 / thru_h2; fundamental: data/11042026/run1 s21_dut s21_20dB)

    S21 = conj(dut) / conj(thru)    per frequency, per RF power

Points are flagged unreliable where the thru reference is in a deep null (more than
NULL_DB below its median) or either sweep is unlocked. Phase is shown wrapped
(the 2.5 MHz grid with unlocked gaps does not support a trustworthy unwrap) plus a
25 MHz complex average to show the trend.

    C:\\Users\\andrish\\miniconda3\\envs\\qc\\python.exe analysis_s21_h2.py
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
NULL_DB = 8.0
AVG_HZ = 25e6         # complex moving-average window


def load(run_dir, std):
    out = {}
    for p, (path, rows) in load_powers(run_dir, std).items():
        f = np.array([r["freq_Hz"] for r in rows])
        z = np.array([r["X_V"] - 1j * r["Y_V"] if "ref_" not in r["flags"] else np.nan for r in rows])
        out[p] = (f, z)
    return out


def cavg(z, good, n):
    out = np.full(len(z), np.nan, complex)
    h = n // 2
    for i in range(len(z)):
        w = slice(max(0, i - h), i + h + 1)
        zz = z[w][good[w]]
        if len(zz) >= max(3, n // 2):
            out[i] = zz.mean()
    return out


def main(run_dir=os.path.join(HERE, "data", "11042026", "run1"), dut="s21_dut_h2", thru="thru_h2"):
    D, T = load(run_dir, dut), load(run_dir, thru)
    powers = sorted(set(D) & set(T))
    if not powers:
        sys.exit(f"no common RF powers for s11_{dut}_* and s11_{thru}_* in {run_dir}")
    f0 = D[powers[0]][0]
    avg_pts = max(3, int(round(AVG_HZ / (f0[1] - f0[0]))) | 1)
    nh = int(dut.split("_h")[-1]) if "_h" in dut and dut.split("_h")[-1].isdigit() else 1
    tag = f"n={nh}" if nh > 1 else "fundamental"
    print(f"{tag}: {dut} / {thru}, powers {powers} dBm, {AVG_HZ/1e6:g} MHz average = {avg_pts} points")
    cmap = plt.get_cmap("viridis")
    col = {p: cmap(i / max(1, len(powers) - 1)) for i, p in enumerate(powers)}
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 13),
                           gridspec_kw={"height_ratios": [0.9, 1.2, 1.2, 0.8]})
    res = {}
    print(f"{'RF':>4} {'good':>9} {'|S21| median (good)':>23} {'avg range':>18} {'thru IF':>9} {'dut IF':>8}")
    for p in powers:
        f, zt = T[p]
        _, zd = D[p]
        g = f / 1e9
        lt, ld = 20 * np.log10(np.abs(zt)), 20 * np.log10(np.abs(zd))
        good = np.isfinite(zt) & np.isfinite(zd) & (lt > np.nanmedian(lt) - NULL_DB)
        s = zd / zt
        sa = cavg(s, good, avg_pts)
        res[p] = dict(f=f, s=s, sa=sa, good=good)
        db, dba = 20 * np.log10(np.abs(s)), 20 * np.log10(np.abs(sa))
        print(f"{p:+4g} {good.sum():4d}/{len(f):<4d} {np.median(db[good]):+12.2f} dB          "
              f"{np.nanmin(dba):+6.1f}..{np.nanmax(dba):+5.1f} dB  {np.nanmedian(lt):6.1f}   {np.nanmedian(ld):6.1f} dBV")
        ax[0].plot(g, lt, "--", color=col[p], lw=1, label=f"thru {p:+g} dBm")
        ax[0].plot(g, ld, "-", color=col[p], lw=1.2, label=f"DUT {p:+g} dBm")
        ax[1].plot(g[good], db[good], ".", color=col[p], ms=3, alpha=0.5)
        ax[1].plot(g[~good], db[~good], "x", color=col[p], ms=4, alpha=0.4)
        ax[1].plot(g, dba, "-", color=col[p], lw=1.8, label=f"RF {p:+g} dBm ({AVG_HZ/1e6:g} MHz avg)")
        ax[2].plot(g[good], np.degrees(np.angle(s[good])), ".", color=col[p], ms=3, alpha=0.5)
        ax[2].plot(g, np.degrees(np.angle(sa)), "-", color=col[p], lw=1.8, label=f"RF {p:+g} dBm ({AVG_HZ/1e6:g} MHz avg)")
    # consistency between powers on the averaged curves
    ref = powers[0]
    for p in powers[1:]:
        d = res[p]["sa"] / res[ref]["sa"]
        ok = np.isfinite(d)
        ax[3].plot(res[p]["f"] / 1e9, 20 * np.log10(np.abs(d)), "-", color=col[p], lw=1.3,
                   label=f"|S21({p:+g}) / S21({ref:+g})| dB")
        ax[3].plot(res[p]["f"] / 1e9, np.degrees(np.angle(d)) / 10, ":", color=col[p], lw=1.3,
                   label=f"phase difference / 10 (deg)")
        print(f"  {p:+g} vs {ref:+g} dBm ({AVG_HZ/1e6:g} MHz avg): magnitude diff median {np.nanmedian(np.abs(20*np.log10(np.abs(d[ok])))):.2f} dB, "
              f"phase diff median {np.nanmedian(np.abs(np.degrees(np.angle(d[ok])))):.1f} deg")
    ax[0].set_ylabel("Raw IF level (dBV)")
    ax[0].set_title(f"{tag}: raw levels (dashed {thru}, solid {dut})")
    ax[0].legend(fontsize=7, ncol=3)
    ax[1].set_ylabel("|S21| (dB)")
    ax[1].set_title(f"S21 ({tag}), {dut} / {thru}  (dots = points, x = thru null > {NULL_DB:g} dB below median or unlocked)")
    ax[1].legend(fontsize=8)
    ax[2].set_ylabel("Phase (deg, wrapped)")
    ax[2].set_ylim(-180, 180); ax[2].set_yticks(range(-180, 181, 90))
    ax[2].legend(fontsize=8)
    ax[3].axhline(0, color="k", lw=0.8)
    ax[3].set_ylabel("vs lowest power")
    ax[3].set_xlabel("RF (fundamental) frequency (GHz)" + (f"; harmonic at {nh}x" if nh > 1 else ""))
    ax[3].legend(fontsize=7, ncol=2)
    for a in ax:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(run_dir, f"{dut}_analysis.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
